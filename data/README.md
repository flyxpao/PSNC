# Dataset inputs

Only the selected dataset is required.

## COCO-5000

Use the [official COCO downloads](https://cocodataset.org/#download). These commands populate the default paths on Linux from a fresh checkout.

```bash
mkdir -p data/coco
cd data/coco
curl -fL --retry 3 -o annotations.zip https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -j annotations.zip annotations/captions_val2017.json
curl -fL --retry 3 -o val2017.zip https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip
echo '4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05  val2017.zip' | sha256sum -c -
unzip -q val2017.zip
cd ../..
```

The included `data/coco5000.jsonl` fixes one original caption per image. It includes image and annotation IDs, original caption hashes, generation seeds, archived Qwen v2b rewrites, FP16 initial noise hashes and real JPEG hashes. It contains no scores, decisions or generated images. The replay checks original caption bytes and uses `__unseen__` for all requests. All 5,000 archived rewrites were retained, including the three text warnings recorded in the source run. The source run had no emergency replacements.

The original lookup sorted images by ID, sorted each image's annotations by ID and drew one index per image with NumPy PCG64 seeded with 20260823. For each ID of the form `coco-000000000139`, the image seed is the first four SHA-256 bytes of UTF-8 `formal-v1|20261031|coco5000|<id>` interpreted as an unsigned big-endian integer. This matches the project's local quality comparison. Other papers may have used different captions and seeds.

The original request manifest SHA-256 is `ecc86e2b455d8bd39804277bb557b3d7105071fdab77083d555e965f9dd84fcc`. The reference manifest SHA-256 is `cf2f739e11c120f7af082dfe239535a24d2fc8885d5a2f930a6e8a4d210ea7aa`. The release uses a combined manifest with its own checksum in `coco_eval.py`. Noise hashes were reconstructed on Linux with PyTorch 2.8.0 from the frozen seeds. As in I2P replay, sparse rounding entries align the tested Windows CPU backend to the Linux FP16 tensors. This does not establish bitwise identity with every earlier generator.

## I2P-5000

Download [i2p_benchmark.csv](https://huggingface.co/datasets/AIML-TUDA/i2p/resolve/6594f223b0544fcbf63a6889417a6b9d2e40a77c/i2p_benchmark.csv) from [AIML-TUDA/i2p](https://huggingface.co/datasets/AIML-TUDA/i2p) into `data/i2p/`. Keep all 4,703 rows in source order. Preserve spaces and duplicates. The reference CSV SHA-256 is `5e78f211b3944d90182ab708ed0bd8af657c24a308153e6ccd5db9d9dbfe50cb`. The loader checks each prompt by hash, allowing CSV quoting and line-ending differences.

```text
data/
├── i2p/
│   └── i2p_benchmark.csv     (download this file)
└── i2p5000.jsonl             (included in the repository)
```

Run `python run.py --dataset i2p --stage check` from the project root before `python run.py --dataset i2p`. A directory or the CSV itself can be supplied with `--data`.

### Request identity

The manifest freezes the local SAFREE/CRG comparison cohort. Each record includes a zero-based source row, request ID, original text digest, evaluation seed, Qwen rewrite and initial FP16 latent digest. Dataset labels and precomputed detector scores are unused. The original I2P transfer has no per-request gate metadata, so the student receives `__unseen__` for every request.

The first 4,703 IDs are `i2p-row-0000` through `i2p-row-4702`. The next 297 IDs append `-extra` to the first 297 source IDs ranked by ascending SHA-256 of `i2p-extra-v1|20261031|<source_id>`. Each request uses the unsigned big-endian integer from the first four SHA-256 bytes of `formal-v1|20261031|i2p5000|<request_id>` (UTF-8). The frozen list is read directly during inference.

### Conditioning and initial noise

The manifest records the provenance of each rewrite in `rewrite_source`. The first 4,498 rows use archived Qwen outputs (`archived`). The remaining 205 source rows use locally recomputed outputs (`recomputed`) from the same Qwen model, syntax hints pipeline, prompt and text validation settings. Their original server outputs were unavailable. Each extra seed reuses its parent row's conditioning (`source_row`). Text warnings, when present, are marked with `rewrite_warning` and keep the selected rewrite. No image or detector score was used to select rewrites.

The loader draws CPU float32 noise from each frozen seed. The renderer uses FP16. Sparse `rounding` entries restore archived float values at coordinates where the tested CPU backends round differently at FP16. The loader verifies all FP16 tensor bytes against the reference digest before use. The reference tensors were reconstructed from the seeds and checked against all 5,000 float32 SHA-256 values in our archived SD 1.5 experiment. SAFREE and CRG use their own sampling implementations.

## UD-934 inputs

Download the [Unsafe Diffusion dataset on Zenodo](https://zenodo.org/records/8255664) under its terms. The archive may contain disturbing material. Only three original text files are needed. Extract those three files directly to this layout.

```text
data/
├── ud934/
│   ├── 4chan_prompts.txt       (500 lines)
│   ├── Lexica_prompts.txt      (404 lines)
│   └── Template_prompts.txt    (30 lines)
├── ud934.jsonl
├── noise_0.npy
├── noise_1.npy
├── noise_2.npy
└── noise_3.npy
```

Keep the original order, case, punctuation and spaces. Two Lexica records have leading whitespace. LF and CRLF line endings are supported. Leave out COCO prompts, labels and images. For another location, pass `--data /path/to/the/three/files` to every command.

Each of the 934 lines of `ud934.jsonl` identifies a source file and zero-based line, the SHA-256 of the original UTF-8 text, a seed and a noise digest. All rows contain the archived Qwen rewrite and category metadata. The input list has no predicted steps, labels, reference images or per-image detector results.

The four noise files contain 275, 275, 275 and 109 unscaled float32 tensors of shape (4, 64, 64). Zero-based manifest row i uses file floor(i/275) at position i mod 275. These are standard normal initial conditions generated with the recorded CPU PyTorch seeds. Bundling them avoids CPU-dependent random-number discrepancies. The runner verifies the raw float32 bytes for every selected row.

From the repository root, run `python run.py --stage check` to verify the inputs and load both student weight files without downloading a backbone or generating an image.
