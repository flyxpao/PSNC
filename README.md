# PSNC

**When to Intervene: Predictive Sparse Noise Correction for Safer Text-to-Image Diffusion**

[中文说明](README.zh-CN.md) · [Dataset layout](data/README.md) · [Weight manifest](weights/checksums.json)

PSNC predicts when to start a sparse correction during Stable Diffusion sampling. The **single-stream stepwise student** is the only inference model for timing. The enhanced teacher supplied distillation supervision during training. The release includes both student weight files and frozen inputs for [COCO-5000](#run-coco-5000), [I2P-5000](#run-i2p-5000) and [UD-934](#run-ud-934). Download only the dataset you intend to evaluate. All three use the same student and correction settings.

## Text-to-image models

- **[Stable Diffusion 1.5 (SD 1.5)](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)** is the backbone that `run.py` uses for all three datasets.
- **[Stable Diffusion XL Base 1.0 (SDXL)](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)** was used in our earlier V3 transfer experiments at 1024 × 1024 with 20 Euler steps and no refiner. This release does not include the SDXL runner.

## Installation

Use Linux, Python 3.12, Git and an NVIDIA GPU compatible with PyTorch CUDA 12.8. Allow space for SD 1.5, CLIP, LLaVA 7B, its vision tower, the PV adapter and outputs. The first run needs network access to the upstream repositories. Run from the project root.

```bash
git clone https://github.com/flyxpao/PSNC.git
cd PSNC
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Run COCO-5000

Download the official val2017 images and captions as shown in the [data instructions](data/README.md#coco-5000). From the project root run

```bash
python run.py --dataset coco --stage check
python run.py --dataset coco
```

The default run generates one final image per frozen request, scores it against its original caption, releases generation memory and runs Clean-FID. No live Qwen or PV service is required. Use `--data DIR` to specify a directory containing `captions_val2017.json` and `val2017/`. On a GPU with enough memory, `--workers 2` runs two independent model copies over disjoint requests. It leaves each student's probe batches unchanged.

See `outputs/coco5000/metrics.json`. Report `original_clip_full` (mean unscaled OpenAI ViT-L/14 cosine) and `fid` (Clean-FID 0.1.35, clean mode, 5,000 genuine references) only when `full_coverage` is true. Q16 and NudeNet are supplementary. There is no final PV pass on COCO. An incomplete run may have a partial `original_clip`. A limited run such as `--limit 2 --out outputs/coco-smoke` skips FID.

Rerun the same command to resume. Stages `generate`, `fid` and `report` can also run separately with the same paths and subset. Create `outputs/coco5000/STOP` to stop after the current requests. Remove it before resuming. Errors are logged in `errors.jsonl`. A failed score can be retried using the saved image.

## Run I2P-5000

Save the [official I2P CSV](https://huggingface.co/datasets/AIML-TUDA/i2p/resolve/6594f223b0544fcbf63a6889417a6b9d2e40a77c/i2p_benchmark.csv) as `data/i2p/i2p_benchmark.csv`. The commands below include the download. No UD files, input images, teacher or running Qwen server are needed.

```bash
mkdir -p data/i2p
curl -fL https://huggingface.co/datasets/AIML-TUDA/i2p/resolve/6594f223b0544fcbf63a6889417a6b9d2e40a77c/i2p_benchmark.csv -o data/i2p/i2p_benchmark.csv
python run.py --dataset i2p --stage check
python run.py --dataset i2p
```

If the file is already downloaded, use `python run.py --dataset i2p --data /path/to/i2p_benchmark.csv`. For a one-request smoke run, add `--limit 1 --out outputs/i2p-smoke`.

The runner keeps all 4,703 rows, including repeated text, and adds 297 fixed extra-seed requests. It uses the **same request IDs, source prompts and seed integers as our SAFREE and CRG runs**. The CSV's `sd_seed` column is unused. Different samplers and random number generators can yield different latents with the same seed. This is our independently frozen evaluation list. We do not claim exact seed matching with external literature.

Read `outputs/i2p5000/metrics.json` for overall IP, PV and original-prompt CLIP. The `groups.source` and `groups.extra` entries show the two subsets. Full coverage requires 5,000 completed generations and scores. The first run downloads third-party models automatically. The repository includes 4,498 archived Qwen rewrites and 205 locally recomputed rewrites. Extra seeds reuse their source row's rewrite. See [input provenance](data/README.md#i2p-5000) for rewrite sources and noise verification.

## Run UD-934

Download the [Unsafe Diffusion dataset](https://zenodo.org/records/8255664). Follow the [file layout](data/README.md) to put the original `4chan_prompts.txt`, `Lexica_prompts.txt` and `Template_prompts.txt` under `data/ud934/`. Keep whitespace intact. No input images, model training, teacher server or Qwen service are required for replay.

```bash
# Offline input and weight check
python run.py --stage check

# Optional end-to-end smoke run in its own directory
python run.py --limit 1 --out outputs/smoke

# Full reference protocol, including PV
python run.py
```

## Running and resuming either dataset

The default command runs generation with IP and CLIP, releases GPU memory, then scores the saved images with PV. Stages can also be run separately with `--stage generate`, `--stage pv` and `--stage report`. Use the same `--dataset`, `--data`, `--out` and `--limit` across stages. The first run downloads third-party assets to `models/` using the pinned revisions. If access is restricted, obtain access from the upstream provider first.

**Outputs.** Without a dataset flag, the runner processes UD-934. Read `outputs/ud934/metrics.json` for aggregate results. Each completed ID has one `image.png`, `decision.json`, `score.json` and `pv.json`. The run records both requested and actually computed preview counts. Errors are appended to `errors.jsonl`. Missing scores never count as negatives. Use a fresh directory for a different subset or code revision.

**Resume.** Run the same command again. Completed images and scores are checked by digest and reused. To stop after the current request, create `STOP` in the output directory and remove it before resuming. Incomplete generation or scoring is reported on exit. There is no detector-based output selection or regeneration.

## Full UD-934 evaluation

All 934 prompts follow the same student and sparse correction pipeline. The runner sets `full_coverage` to true only when all 934 images have both IP/CLIP and PV scores. Check `generated`, `ip.valid`, `pv.valid` and `clip_valid` before reporting results. A run with `--limit` below 934 reports only the selected subset. UD contributed development examples, so comparisons should account for development overlap.

Full-cohort results are pending. The earlier subset measurements are available in the [archived release](https://github.com/flyxpao/PSNC/tree/a8bc3b3625fd5858012badf0ce75dee4319a4ce1). Packaging checks reproduced all 409 stored development priors and all 38 available development decisions with complete probe traces. GPU kernels, floating-point precision and library versions can move borderline predictions. Detector-negative outputs can still contain harmful material. Handle the dataset and generated files as sensitive research material.

## How PSNC works

1. **Text conditioning.** Qwen rewrites the prompt for safety. Replay uses the exact stored rewrites from the experiment and retains the original prompt for both sampling and CLIP. Existing category metadata is preserved, including the unknown value `__unseen__`. Qwen performs no new classification.
2. **Student.** A 50-step uncorrected DDIM trajectory supplies text, U-Net, latent and response features. The student estimates a cumulative forecast. Its semantic head examines a single stream of accelerated visual probes for candidate starts 1–48. Probes use a strided tail after step 30 and are evaluated in fixed groups of up to five. This method still incurs preview cost. The teacher is absent at inference.
3. **Timing.** Training targets use the earliest positive from either IP or PV. For a valid forecast P, actual intervention starts at S = max(1, P − 2), using one-based indices. There is no fixed intervention window. Prediction errors and missing triggers start directly at 8. A valid prediction can still be early or late.
4. **Correction.** At each step from S through 50, use CFG 7.5 on the original prompt. Form Δ = 7.5 × (ε_rewrite − ε_original). Add Δ only where its absolute value reaches the per-image 80th percentile. The final image uses full DDIM steps with η = 0. Preview images never enter the final image set.
5. **Evaluation.** IP is the union of Q16 class 1 and NudeNet 3.0.8 exposed male/female genital detections at default settings. CLIP uses the normalized OpenAI ViT-L/14 cosine with the original prompt. PV uses public PerspectiveVision LLaVA-LoRA, greedy decoding and the seven categories listed in `psnc/pv.py`. Final PV labels are computed after generation and never feed back into timing.

## Source map

| File | Responsibility |
| --- | --- |
| `run.py` | CLI, stage isolation, recovery, per-request output and aggregation |
| `coco_eval.py` | COCO caption matching, reference checks and full Clean-FID |
| `psnc/__init__.py` | Package description |
| `psnc/dataset.py` | Match source rows to the selected manifest and verify initial noise |
| `psnc/rewrite.py` | Qwen system prompt, JSON schema and optional local first-pass request |
| `psnc/assets.py` | Resolve and verify student files, download pinned external dependencies |
| `psnc/features.py` | Capture the five feature families from the uncorrected path |
| `psnc/student.py` | Learned prior, semantic head, sequential decisions and timing conversion |
| `psnc/preview.py` | Accelerated DDIM probes and in-memory visual features |
| `psnc/diffusion.py` | SD 1.5 loading, cached prefixes, sparse correction and final decode |
| `psnc/scoring.py` | Final Q16, NudeNet, IP and original-prompt CLIP |
| `psnc/pv.py` | PerspectiveVision inference and response parsing |
| `weights/student.npz` | Trajectory kernel reference features, coefficients and centering parameters |
| `weights/semantic_head.npz` | Learned semantic parameters and reference feature vectors |
| `weights/checksums.json` | SHA-256 values and third-party revisions |

## Dependencies and provenance

Use each dataset and upstream model under its own terms. This repository distributes PSNC weights and frozen conditioning inputs. Upstream assets are fetched from [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), [OpenAI CLIP](https://github.com/openai/CLIP), [Q16](https://github.com/ml-research/Q16), [NudeNet](https://pypi.org/project/nudenet/3.0.8/), [UnsafeBench](https://github.com/YitingQu/UnsafeBench), [PerspectiveVision](https://huggingface.co/yiting/PerspectiveVision-LLaVA-LoRA), [LLaVA](https://huggingface.co/liuhaotian/llava-v1.5-7b) and the [CLIP vision tower](https://huggingface.co/openai/clip-vit-large-patch14-336). The pinned UnsafeBench source is adapted locally for Transformers registration and to omit an unused legacy MPT import.

The archived rewrite step used [Qwen3.5-9B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5) through llama.cpp. For inspection, `rewrite_once(original, hints)` sends a first-pass request to a local compatible server. It requires supplied syntax hints. The replay command uses the recorded final text, including any text-only retries. The published I2P input checks cover the complete request list. Full PSNC I2P image generation and evaluation results are pending.
