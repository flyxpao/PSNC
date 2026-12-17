"""Run PSNC with SDXL Base 1.0 on UD-934 or I2P-5000 from the repository root."""

import argparse
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

from psnc.assets import ROOT, WEIGHTS, sha
from psnc.dataset import COUNTS, requests
from psnc.student import StepStudent
from run import check_image, read, save, stage, summary

from .assets import MODEL, REVISION, prepare

OUTPUTS = {"ud934": "ud934", "i2p": "i2p5000"}


def lock_run(args, rows):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "run.json"
    sources = [ROOT / "run.py"]
    for package in ("psnc", "sdxl"):
        sources.extend(sorted((ROOT / package).glob("*.py")))
    spec = {
        "method": "PSNC",
        "backbone": MODEL,
        "revision": REVISION,
        "resolution": 1024,
        "sampler": "DDIM",
        "steps": 50,
        "dataset": args.dataset,
        "count": len(rows),
        "assets": sha(WEIGHTS / "checksums.json"),
        "code": {path.relative_to(ROOT).as_posix(): sha(path) for path in sources},
    }
    if lock.exists():
        if read(lock) != spec:
            raise ValueError(
                "Different backbone, code or subset. Choose a fresh --out."
            )
    elif any(out.iterdir()):
        raise ValueError("Unrecognized output directory. Choose an empty --out.")
    elif args.stage != "generate":
        raise FileNotFoundError("Run SDXL generation first.")
    else:
        save(lock, spec)


def generate_stage(args, rows, student):
    from psnc.scoring import models, score_one

    from .diffusion import generate, load_pipe

    out = args.out
    prepare()
    pipe = load_pipe()
    detectors = models()
    failures = 0
    try:
        for i, row in enumerate(rows, 1):
            if (out / "STOP").exists():
                raise SystemExit("STOP present. Checkpoints retained.")
            q = row["id"]
            folder = out / q
            try:
                if not folder.exists():
                    image, decision = generate(pipe, row, detectors, student)
                    with tempfile.TemporaryDirectory(dir=out) as tmp:
                        work = Path(tmp) / q
                        work.mkdir()
                        image.save(work / "image.png")
                        decision.update(
                            id=q,
                            seed=row["seed"],
                            backbone=MODEL,
                            image_sha256=sha(work / "image.png"),
                        )
                        save(work / "decision.json", decision)
                        work.rename(folder)
                check_image(folder, row)
                if not (folder / "score.json").exists():
                    score = score_one(folder / "image.png", row["prompt"], detectors)
                    if (
                        score["errors"]
                        or score["ip"] is None
                        or score["clip_cosine"] is None
                    ):
                        raise RuntimeError(score["errors"])
                    save(folder / "score.json", score)
            except (MemoryError, InterruptedError):
                raise
            except Exception:  # noqa: BLE001 - log request failures and continue the cohort
                failures += 1
                error = {"id": q, "stage": "generate", "error": traceback.format_exc()}
                with (out / "errors.jsonl").open("a", encoding="utf8") as stream:
                    print(json.dumps(error), file=stream)
                traceback.print_exc()
            print("generate", i, len(rows), q, flush=True)
    finally:
        summary(out, rows, args.dataset)
    if failures:
        raise SystemExit(
            f"{failures} incomplete requests. See errors.jsonl and resume."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=OUTPUTS)
    parser.add_argument("--data", type=Path, help="UD directory or I2P CSV/directory")
    parser.add_argument("--out", type=Path, help="Separate SDXL checkpoint directory")
    parser.add_argument("--limit", type=int, help="First N requests in manifest order")
    parser.add_argument(
        "--stage", choices=("all", "check", "generate", "pv", "report"), default="all"
    )
    args = parser.parse_args()
    args.data = args.data or ROOT / "data" / args.dataset
    args.out = args.out or ROOT / "outputs" / "sdxl" / OUTPUTS[args.dataset]
    total = COUNTS[args.dataset]
    if args.limit is not None and not 1 <= args.limit <= total:
        parser.error(f"limit must be 1 to {total}")
    if args.stage == "all":
        # Separate processes release SDXL before loading PerspectiveVision.
        for name in ("generate", "pv"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sdxl.run",
                    "--dataset",
                    args.dataset,
                    "--stage",
                    name,
                    "--data",
                    str(args.data),
                    "--out",
                    str(args.out),
                    "--limit",
                    str(args.limit or total),
                ],
                check=True,
            )
        return

    rows = requests(args.data, args.dataset)[: args.limit]
    student = StepStudent()
    if args.stage == "check":
        from .diffusion import LATENT_SHAPE, initial_noise

        for row in rows:
            if tuple(initial_noise(row).shape) != LATENT_SHAPE:
                raise ValueError(f"Unexpected SDXL noise shape for {row['id']}")
        print(
            f"Verified student and {total} {args.dataset} requests. "
            f"Constructed {len(rows)} SDXL noise tensors on CPU."
        )
        return

    lock_run(args, rows)
    for row in rows:
        folder = args.out / row["id"]
        if folder.exists():
            if read(folder / "decision.json").get("backbone") != MODEL:
                raise ValueError(f"Non-SDXL checkpoint: {folder}")
            check_image(folder, row)
    if args.stage == "report":
        summary(args.out, rows, args.dataset)
    elif (args.out / "STOP").exists():
        raise SystemExit("STOP present. Checkpoints retained.")
    elif args.stage == "generate":
        generate_stage(args, rows, student)
    else:
        # Shared PV reads the saved PNGs and never imports a generation model.
        stage(args, rows, student)


if __name__ == "__main__":
    main()
