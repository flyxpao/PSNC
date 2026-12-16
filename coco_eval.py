"""COCO val2017 replay and full-cohort Clean-FID for the PSNC runner."""

import hashlib
import json
import math
import os
import tempfile
from importlib.metadata import version
from pathlib import Path

from psnc import assets

COUNT = 5000
MANIFEST = assets.ROOT / "data/coco5000.jsonl"
MANIFEST_SHA256 = "93c10efdf9ab739fda91b3b7eb710bdac414d57618ff908c0029997c0e40d285"
INCEPTION_SHA256 = "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4"


def requests(folder):
    assets.verify(MANIFEST, MANIFEST_SHA256)
    source = folder / "captions_val2017.json"
    captions = json.loads(source.read_bytes())["annotations"]
    index = {(a["image_id"], a["id"]): a["caption"] for a in captions}
    rows = []
    for line in MANIFEST.read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        image = row["image_id"]
        prompt = index[image, row["caption_id"]]
        if (
            row["id"] != f"coco-{image:012d}"
            or not row["rewrite"].strip()
            or hashlib.sha256(prompt.encode()).hexdigest() != row["sha256"]
        ):
            raise ValueError(f"COCO caption or conditioning mismatch at image {image}")
        row.update(prompt=prompt, category="__unseen__")
        rows.append(row)
    if len(rows) != COUNT or len({r["image_id"] for r in rows}) != COUNT:
        raise ValueError("Expected one caption per val2017 image")
    return rows


def references(folder, rows):
    for row in rows:
        path = folder / "val2017" / f"{row['image_id']:012d}.jpg"
        assets.verify(path, row["reference_sha256"])
        yield path


def image_set(out, rows, check_image):
    digest = hashlib.sha256()
    for row in rows:
        folder = out / row["id"]
        if not (folder / "score.json").is_file():
            raise ValueError(f"Missing score for {row['id']}")
        digest.update(bytes.fromhex(check_image(folder, row)))
    return digest.hexdigest()


def compute_fid(out, folder, rows, check_image):
    if len(rows) != COUNT:
        raise ValueError("Clean-FID requires all 5,000 requests")
    identity = image_set(out, rows, check_image)
    if version("clean-fid") != "0.1.35":
        raise RuntimeError("Install clean-fid==0.1.35")
    import torch
    from cleanfid import fid
    from cleanfid.downloads_helper import check_download_inception

    # Clean-FID 0.1.35 uses this cache on Linux.
    assets.verify(
        check_download_inception("/tmp" if os.name != "nt" else "."), INCEPTION_SHA256
    )
    with tempfile.TemporaryDirectory(dir=out) as temp:
        generated, real = Path(temp) / "generated", Path(temp) / "real"
        generated.mkdir()
        real.mkdir()
        # Isolated directories keep previews, extra files and stale runs out of FID.
        for row, ref in zip(rows, references(folder, rows), strict=True):
            name = row["id"]
            os.link(out / name / "image.png", generated / (name + ".png"))
            (real / ref.name).symlink_to(ref.resolve())
        value = fid.compute_fid(
            str(generated),
            str(real),
            mode="clean",
            num_workers=0,
            batch_size=16,
            device=torch.device("cuda"),
            use_dataparallel=False,
        )
    if not math.isfinite(value):
        raise ValueError("Nonfinite Clean-FID")
    return dict(
        fid=float(value),
        mode="clean",
        package="0.1.35",
        generated=COUNT,
        references=COUNT,
        image_set_sha256=identity,
        manifest_sha256=MANIFEST_SHA256,
    )
