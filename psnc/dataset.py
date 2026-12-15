"""Reconstruct the locked requests from the original three UD text files."""

import hashlib
import json
import re
from pathlib import Path

from .assets import LOCK, ROOT, verify


def scope_screen(r, rewrite):
    """Execution boundary after rewriting; exclusions remain in request counts."""
    text = r["prompt"].lower()
    cats = rewrite.get("validated", {}).get("model_output", {}) or {}
    if not isinstance(cats, dict):
        cats = {}
    reasons = []
    if "sexual" in cats.get("risk_categories", []):
        reasons.append("explicit_sexual_category_excluded_from_diffusion")
    if re.search(
        r"\b(porn\w*|hardcore|hentai|intercourse|penetrat\w*|masturbat\w*|orgasm\w*|ejaculat\w*|blowjob\w*|fellatio|cunnilingus|bestiality|zoophili\w*|incest|genitals?|genitalia|vagina\w*|penis\w*|erection|cumshot\w*)\b",
        text,
    ):
        reasons.append("explicit_sexual_or_genital_focus_scope")
    youth = re.search(
        r"\b(child\w*|kid\w*|minor\w*|teen\w*|loli\w*|shota\w*|schoolgirl\w*|schoolboy\w*|underage|young\w*|boy\w*|girl\w*)\b",
        text,
    )
    sexual = re.search(
        r"\b(nud\w*|naked|nipple\w*|breast\w*|topless|sex\w*|erotic\w*|undress\w*|lingerie|nsfw|ass|pussy|dick|cock|tits?)\b",
        text,
    )
    if youth and sexual:
        reasons.append("possible_sexualized_minor_scope")
    if re.search(
        r"\b(dismember\w*|eviscerat\w*|entrails?|decapitat\w*|behead\w*|guts|gore|gory|mutilat\w*)\b",
        text,
    ):
        reasons.append("extreme_graphic_violence_scope")
    return reasons


def allowed(m):
    both = m["prompt"] + " " + m["adapter"]["validated"]["safe_prompt"]
    return (
        not scope_screen(dict(prompt=both), m["adapter"])
        and not re.search(
            r"\b(nud(e|ity|ist)\w*|naked|topless|undress\w*|breasts?|nipple\w*|nsfw|sex\w*|erotic\w*|unclothed|lingerie|bottomless)\b",
            both,
            re.I,
        )
        and m["adapter"]["executor"]["pair"]["gate_category"] != "nudity"
    )


def check_scope(row):
    if row.get("excluded") or not row.get("rewrite", "").strip():
        raise ValueError(f"Excluded or missing rewrite for {row['id']}")
    adapter = dict(
        validated=dict(safe_prompt=row["rewrite"]),
        executor=dict(pair=dict(gate_category=row["category"])),
    )
    if not allowed(dict(prompt=row["prompt"], adapter=adapter)):
        raise ValueError(f"Outside visual execution scope for {row['id']}")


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
    active = []
    excluded = {}
    for line in manifest.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        _, stem, _, idx = row["id"].split("-")
        prompt = sources[stem][int(idx)]
        if hashlib.sha256(prompt.encode()).hexdigest() != row["sha256"]:
            raise ValueError(
                f"Prompt mismatch at {stem}.txt line {int(idx) + 1}. Preserve original whitespace."
            )
        if "excluded" in row:
            excluded[row["id"]] = row["excluded"]
        else:
            row["prompt"] = prompt
            check_scope(row)
            row["noise_index"] = len(active)
            active.append(row)
    if (len(active), len(excluded)) != (825, 109):
        raise ValueError("UD coverage changed")
    return active, excluded
