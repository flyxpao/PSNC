"""One PSNC pipeline, with resumable generation and independent PV scoring."""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

from psnc.dataset import initial_noise, requests
from psnc.student import StepStudent

from psnc import assets


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, record):
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def summary(out, rows, excluded):
    decisions = []
    scores = []
    pv = []
    for row in rows:
        d = out / row["id"]
        if not d.is_dir():
            continue
        decisions.append(read(d / "decision.json"))
        if (d / "score.json").exists():
            scores.append(read(d / "score.json"))
        if (d / "pv.json").exists():
            pv.append(read(d / "pv.json")["positive"])

    def rate(values):
        n = len(values)
        return dict(
            positive=sum(values), valid=n, percent=100 * sum(values) / n if n else None
        )

    def mean(values):
        return statistics.mean(values) if values else None

    report = dict(
        requests=934,
        scope_excluded=len(excluded),
        eligible=825,
        selected=len(rows),
        generated=len(decisions),
        full_coverage=len(scores) == len(pv) == 825,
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


def stage(args, rows, excluded, student):
    out = args.out
    if args.stage == "generate":
        from psnc.diffusion import generate, load_pipe
        from psnc.scoring import models, score_one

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
        summary(out, rows, excluded)
    if failures:
        raise SystemExit(
            f"{failures} incomplete requests. See errors.jsonl and rerun to resume."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=assets.ROOT / "data/ud934")
    parser.add_argument("--out", type=Path, default=assets.ROOT / "outputs/ud934")
    parser.add_argument(
        "--limit", type=int, help="First N eligible requests for a smoke run"
    )
    parser.add_argument(
        "--stage", choices=["all", "check", "generate", "pv", "report"], default="all"
    )
    args = parser.parse_args()
    rows, excluded = requests(args.data)
    student = StepStudent()
    if args.limit is not None:
        if not 1 <= args.limit <= len(rows):
            parser.error("limit must be 1 to 825")
        rows = rows[: args.limit]
    if args.stage == "check":
        for row in rows:
            initial_noise(row)
        print(
            f"Student loaded. Verified 934 prompts, {len(excluded)} exclusions and {len(rows)} noise tensors."
        )
        return
    if args.stage == "all":
        # Separate processes release the SD and detector VRAM before LLaVA starts.
        for name in ("generate", "pv"):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--stage",
                name,
                "--data",
                str(args.data),
                "--out",
                str(args.out),
                "--limit",
                str(len(rows)),
            ]
            subprocess.run(cmd, check=True)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    lock = args.out / "run.json"
    spec = dict(
        method="PSNC",
        assets=assets.sha(assets.WEIGHTS / "checksums.json"),
        code={
            f.name: assets.sha(f) for f in sorted((assets.ROOT / "psnc").glob("*.py"))
        },
        count=len(rows),
    )
    if lock.exists():
        if read(lock) != spec:
            raise ValueError("Different code or subset. Choose another --out.")
    elif any(args.out.iterdir()):
        raise ValueError("Unrecognized output directory. Use an empty --out.")
    elif args.stage == "report":
        raise FileNotFoundError("No existing run in --out")
    else:
        save(lock, spec)
    save(args.out / "exclusions.json", excluded)
    if args.stage == "report":
        for row in rows:
            folder = args.out / row["id"]
            if folder.exists():
                check_image(folder, row)
        summary(args.out, rows, excluded)
    else:
        stage(args, rows, excluded, student)


if __name__ == "__main__":
    main()
