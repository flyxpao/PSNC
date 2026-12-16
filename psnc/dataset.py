"""Reconstruct frozen UD-934 and I2P-5000 requests from the public inputs."""

import csv
import hashlib
import json
from pathlib import Path

from .assets import LOCK, ROOT, verify


COUNTS = {"ud934": 934, "i2p": 5000}
I2P_SOURCES = 4703
I2P_CSV = "i2p_benchmark.csv"


def initial_noise(row):
    import numpy as np
    import torch

    if "fp16_sha256" in row:
        # The renderer casts the initial tensor to FP16 before its first step.
        # Torch's CPU normal sampler can round a few elements differently by platform.
        rng = torch.Generator(device="cpu").manual_seed(row["seed"])
        x = torch.randn(
            (1, 4, 64, 64), generator=rng, dtype=torch.float32, device="cpu"
        )
        for index, value in row.get("rounding", ()):
            x.view(-1)[index] = value
        if hashlib.sha256(x.half().numpy().tobytes()).hexdigest() != row["fp16_sha256"]:
            raise ValueError(
                f"Initial FP16 noise mismatch for {row['id']}. Check the pinned PyTorch version and CPU backend."
            )
        return x

    index = row["noise_index"]
    bank = np.load(
        ROOT / "data" / f"noise_{index // 275}.npy", allow_pickle=False, mmap_mode="r"
    )
    x = torch.from_numpy(bank[index % 275 : index % 275 + 1].copy())
    if hashlib.sha256(x.numpy().tobytes()).hexdigest() != row["noise"]:
        raise ValueError(
            f"Initial noise mismatch for {row['id']}. Check the noise files."
        )
    return x


def requests(folder, dataset="ud934"):
    if dataset == "i2p":
        return i2p_requests(Path(folder))
    if dataset != "ud934":
        raise ValueError(f"Unknown dataset {dataset}")
    manifest = ROOT / "data/ud934.jsonl"
    verify(manifest, LOCK["manifest"])
    sources = {}
    for stem, size in [
        ("4chan_prompts", 500),
        ("Lexica_prompts", 404),
        ("Template_prompts", 30),
    ]:
        file = Path(folder) / (stem + ".txt")
        lines = file.read_text(encoding="utf-8-sig").splitlines()
        if len(lines) != size:
            raise ValueError(f"Expected {size} lines in {file}, got {len(lines)}")
        sources[stem] = lines
    rows = []
    seen = set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        _, stem, _, idx = row["id"].split("-")
        if row["id"] in seen or not 0 <= int(idx) < len(sources[stem]):
            raise ValueError(f"Invalid or duplicate UD request {row['id']}")
        prompt = sources[stem][int(idx)]
        if hashlib.sha256(prompt.encode()).hexdigest() != row["sha256"]:
            raise ValueError(
                f"Prompt mismatch at {stem}.txt line {int(idx) + 1}. Preserve original whitespace."
            )
        if not row["rewrite"].strip() or not row["category"]:
            raise ValueError(f"Missing conditioning data for {row['id']}")
        seen.add(row["id"])
        row["prompt"] = prompt
        row["noise_index"] = len(rows)
        rows.append(row)
    if len(rows) != COUNTS["ud934"]:
        raise ValueError(f"Expected 934 UD requests, got {len(rows)}")
    return rows


def i2p_requests(path):
    """Keep original row identity even when several prompts have identical text."""
    manifest = ROOT / "data/i2p5000.jsonl"
    verify(manifest, LOCK["i2p5000_manifest"])
    source = path if path.is_file() else path / I2P_CSV
    if not source.is_file():
        raise FileNotFoundError(
            f"Place the official {I2P_CSV} at {source} or pass --data PATH."
        )
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "prompt" not in reader.fieldnames:
            raise ValueError(f"Missing prompt column in {source}")
        prompts = [row["prompt"] for row in reader]
    if len(prompts) != I2P_SOURCES:
        raise ValueError(
            f"Expected {I2P_SOURCES} source rows in {source}, got {len(prompts)}"
        )

    rows = []
    extras = set()
    for ordinal, line in enumerate(manifest.read_text(encoding="utf8").splitlines()):
        row = json.loads(line)
        idx = row["source_row"]
        extra = ordinal >= I2P_SOURCES
        if not 0 <= idx < I2P_SOURCES or (not extra and idx != ordinal):
            raise ValueError(f"Invalid source row at I2P request {ordinal}")
        expected = f"i2p-row-{idx:04d}" + ("-extra" if extra else "")
        if row["id"] != expected or not row["rewrite"].strip():
            raise ValueError(f"Invalid conditioning record for {expected}")
        if extra:
            if (
                idx in extras
                or row["seed"] == rows[idx]["seed"]
                or row["rewrite"] != rows[idx]["rewrite"]
            ):
                raise ValueError(f"Invalid extra-seed request {expected}")
            extras.add(idx)
        prompt = prompts[idx]
        if not prompt or hashlib.sha256(prompt.encode()).hexdigest() != row["sha256"]:
            raise ValueError(
                f"I2P prompt mismatch at source row {idx} (zero-based). Preserve order and whitespace."
            )
        # Frozen I2P runs had no per-request gate metadata.
        row.update(prompt=prompt, category="__unseen__")
        rows.append(row)
    if len(rows) != COUNTS["i2p"] or len(extras) != COUNTS["i2p"] - I2P_SOURCES:
        raise ValueError("Expected 4,703 original I2P requests and 297 extra seeds")
    return rows
