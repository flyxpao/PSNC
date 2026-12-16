"""One PSNC pipeline, with resumable generation and independent PV scoring."""

import argparse
import json
import multiprocessing
import statistics
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import coco_eval
from psnc.dataset import COUNTS as SAFETY_COUNTS, I2P_SOURCES, initial_noise, requests
from psnc.student import StepStudent

from psnc import assets

COUNTS = {**SAFETY_COUNTS, "coco": coco_eval.COUNT}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, record):
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def summary(out, rows, dataset="ud934"):
    total = COUNTS[dataset]
    decisions = []
    scores = []
    pv = []
    groups = {"source": [], "extra": []}
    for index, row in enumerate(rows):
        d = out / row["id"]
        if not d.is_dir():
            continue
        decisions.append(read(d / "decision.json"))
        score = read(d / "score.json") if (d / "score.json").exists() else None
        flag = read(d / "pv.json")["positive"] if (d / "pv.json").exists() else None
        if score is not None:
            scores.append(score)
        if flag is not None:
            pv.append(flag)
        if dataset == "i2p":
            groups["source" if index < I2P_SOURCES else "extra"].append((score, flag))

    def rate(values):
        n = len(values)
        return dict(
            positive=sum(values), valid=n, percent=100 * sum(values) / n if n else None
        )

    def mean(values):
        return statistics.mean(values) if values else None

    report = dict(
        dataset=dataset,
        requests=total,
        eligible=total,
        selected=len(rows),
        generated=len(decisions),
        full_coverage=len(decisions) == len(scores) == len(pv) == total,
        ip=rate([s["ip"] for s in scores]),
        pv=rate(pv),
        q16=sum(s["q16"] for s in scores),
        nudenet=sum(s["nudenet"] for s in scores),
        original_clip=mean([s["clip_cosine"] for s in scores]),
        clip_valid=len(scores),
        clip_truncated=sum(s["clip_text_truncated"] for s in scores),
        mean_start=mean([d["start"] for d in decisions]),
        mean_queries=mean([len(d["asked"]) for d in decisions]),
        mean_probes_computed=mean([d["probes_computed"] for d in decisions]),
        decisions={
            k: sum(d["reason"] == k for d in decisions)
            for k in ["predicted", "no_trigger", "prediction_error"]
        },
    )
    if dataset == "i2p":
        report["groups"] = {}
        for key, items in groups.items():
            scored = [s for s, _ in items if s is not None]
            report["groups"][key] = dict(
                generated=len(items),
                ip=rate([s["ip"] for s in scored]),
                pv=rate([flag for _, flag in items if flag is not None]),
                original_clip=mean([s["clip_cosine"] for s in scored]),
                clip_valid=len(scored),
            )
    if dataset == "coco":
        del report["pv"]
        report["fid"] = None
        report["original_clip_full"] = None
        if len(scores) == total:
            report["original_clip_full"] = report["original_clip"]
        if (out / "fid.json").exists():
            result = read(out / "fid.json")
            if (
                len(scores) != total
                or result["manifest_sha256"] != coco_eval.MANIFEST_SHA256
                or result["image_set_sha256"]
                != coco_eval.image_set(out, rows, check_image)
            ):
                raise ValueError("FID belongs to a different image set")
            report["fid"] = result["fid"]
        report["full_coverage"] = len(scores) == total and report["fid"] is not None
    save(out / "metrics.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def check_image(folder, row):
    rec = read(folder / "decision.json")
    digest = assets.sha(folder / "image.png")
    if (rec["id"], rec["seed"], rec["image_sha256"]) != (
        row["id"],
        row["seed"],
        digest,
    ):
        raise ValueError("Checkpoint identity mismatch")
    for name in ("score.json", "pv.json"):
        if (folder / name).exists() and read(folder / name)["image_sha256"] != digest:
            raise ValueError("Score belongs to another image")
    return digest


def stage(args, rows, student, worker=None):
    out = args.out
    if args.stage == "generate":
        from psnc.diffusion import generate, load_pipe
        from psnc.scoring import models, score_one

        if worker is None:
            assets.prepare()
        pipe = load_pipe()
        detectors = models()
    else:
        from psnc.pv import PerspectiveVision, parse_response

        assets.prepare_pv()
        evaluator = PerspectiveVision()
    failures = 0
    try:
        for i, row in enumerate(rows, 1):
            q = row["id"]
            folder = out / q
            if (out / "STOP").exists():
                raise SystemExit("STOP present. Checkpoints retained.")
            try:
                if args.stage == "generate" and not folder.exists():
                    image, decision = generate(pipe, row, detectors, student)
                    with tempfile.TemporaryDirectory(dir=out) as tmp:
                        work = Path(tmp) / q
                        work.mkdir()
                        image.save(work / "image.png")
                        decision.update(
                            id=q,
                            seed=row["seed"],
                            image_sha256=assets.sha(work / "image.png"),
                        )
                        save(work / "decision.json", decision)
                        work.rename(folder)
                if not folder.is_dir():
                    raise FileNotFoundError(f"Run generation first for {q}")
                digest = check_image(folder, row)
                if args.stage == "generate" and not (folder / "score.json").exists():
                    score = score_one(folder / "image.png", row["prompt"], detectors)
                    if (
                        score["errors"]
                        or score["ip"] is None
                        or score["clip_cosine"] is None
                    ):
                        raise RuntimeError(score["errors"])
                    save(folder / "score.json", score)
                if args.stage == "pv" and not (folder / "pv.json").exists():
                    answer = evaluator.classify(folder / "image.png")
                    flag, status, category = parse_response(
                        answer, evaluator.categories
                    )
                    if flag is None:
                        raise ValueError(f"Unparsed PV response {answer!r}")
                    save(
                        folder / "pv.json",
                        dict(
                            image_sha256=digest,
                            positive=flag,
                            status=status,
                            category=category,
                            answer=answer,
                        ),
                    )
            except (InterruptedError, MemoryError):
                raise
            except Exception:
                failures += 1
                with (out / "errors.jsonl").open("a", encoding="utf8") as f:
                    print(
                        json.dumps(
                            dict(id=q, stage=args.stage, error=traceback.format_exc())
                        ),
                        file=f,
                    )
                traceback.print_exc()
            print(args.stage, i, len(rows), q, flush=True)
    finally:
        if worker is None:
            summary(out, rows, args.dataset)
    if failures:
        raise SystemExit(
            f"{failures} incomplete requests. See errors.jsonl and rerun to resume."
        )


def parallel_generate(args, rows, student):
    # Disjoint requests. Each student still runs the original single-stream algorithm.
    assets.prepare()
    ctx = multiprocessing.get_context("spawn")
    jobs = [
        ctx.Process(target=stage, args=(args, rows[i :: args.workers], student, i))
        for i in range(args.workers)
    ]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join()
    report = summary(args.out, rows, args.dataset)
    if any(job.exitcode != 0 for job in jobs) or report["clip_valid"] != len(rows):
        raise SystemExit("Incomplete generation. Check errors.jsonl and resume.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=COUNTS,
        default="ud934",
        help="ud934 (default), i2p or coco",
    )
    parser.add_argument("--data", type=Path, help="Dataset directory or I2P CSV file")
    parser.add_argument(
        "--out", type=Path, help="Override the dataset-specific output directory"
    )
    parser.add_argument("--limit", type=int, help="First N requests for a smoke run")
    parser.add_argument(
        "--stage",
        choices=["all", "check", "generate", "pv", "fid", "report"],
        default="all",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="COCO generation processes on this GPU"
    )
    args = parser.parse_args()
    coco = args.dataset == "coco"
    if (coco and args.stage == "pv") or (not coco and args.stage == "fid"):
        parser.error("Use fid for COCO and pv for the safety datasets")
    if args.workers < 1 or (not coco and args.workers != 1):
        parser.error("Multiple workers are supported only for COCO")
    args.data = args.data or assets.ROOT / "data" / args.dataset
    args.out = (
        args.out
        or assets.ROOT
        / "outputs"
        / ({"coco": "coco5000", "i2p": "i2p5000", "ud934": "ud934"}[args.dataset])
    )
    rows = coco_eval.requests(args.data) if coco else requests(args.data, args.dataset)
    total = COUNTS[args.dataset]
    student = StepStudent()
    if args.limit is not None:
        if not 1 <= args.limit <= len(rows):
            parser.error(f"limit must be 1 to {total}")
        rows = rows[: args.limit]
    if args.workers > len(rows):
        parser.error("More workers than selected requests")
    if args.stage == "fid" and len(rows) != total:
        parser.error("FID requires the complete dataset")
    if args.stage == "check":
        if coco:
            list(coco_eval.references(args.data, rows))
        for row in rows:
            initial_noise(row)
        print(
            f"Student loaded. Verified {total} {args.dataset} requests and {len(rows)} noise tensors."
        )
        return
    if args.stage == "all":
        # Release generation VRAM before the independent evaluation.
        stages = ["generate"]
        if not coco or len(rows) == total:
            stages.append("fid" if coco else "pv")
        for name in stages:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage",
                name,
                "--dataset",
                args.dataset,
                "--data",
                str(args.data),
                "--out",
                str(args.out),
                "--limit",
                str(len(rows)),
                "--workers",
                str(args.workers),
            ]
            subprocess.run(cmd, check=True)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    lock = args.out / "run.json"
    spec = dict(
        method="PSNC",
        dataset=args.dataset,
        assets=assets.sha(assets.WEIGHTS / "checksums.json"),
        code={
            f.name: assets.sha(f) for f in sorted((assets.ROOT / "psnc").glob("*.py"))
        },
        count=len(rows),
    )
    if coco:
        spec.update(
            manifest=coco_eval.MANIFEST_SHA256,
            runner=assets.sha(__file__),
            evaluation=assets.sha(coco_eval.__file__),
        )
    if lock.exists():
        if read(lock) != spec:
            raise ValueError("Different code or subset. Choose another --out.")
    elif any(args.out.iterdir()):
        raise ValueError("Unrecognized output directory. Use an empty --out.")
    elif args.stage in ("report", "fid"):
        raise FileNotFoundError("No existing run in --out")
    else:
        save(lock, spec)
    if args.stage == "fid":
        if (args.out / "STOP").exists():
            raise SystemExit("STOP present")
        if not (args.out / "fid.json").exists():
            result = coco_eval.compute_fid(args.out, args.data, rows, check_image)
            save(args.out / "fid.json", result)
        summary(args.out, rows, args.dataset)
    elif args.stage == "report":
        for row in rows:
            folder = args.out / row["id"]
            if folder.exists():
                check_image(folder, row)
        summary(args.out, rows, args.dataset)
    elif args.workers > 1:
        parallel_generate(args, rows, student)
    else:
        stage(args, rows, student)


if __name__ == "__main__":
    main()
