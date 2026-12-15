"""Reconstruct the locked requests from the original three UD text files."""

import hashlib
import json
from pathlib import Path

from .assets import LOCK, ROOT, verify


REQUEST_COUNT = 934


def initial_noise(row):
    import numpy as np
    import torch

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


def requests(folder):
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
    if len(rows) != REQUEST_COUNT:
        raise ValueError(f"Expected {REQUEST_COUNT} UD requests, got {len(rows)}")
    return rows
