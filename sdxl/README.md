# PSNC on SDXL Base 1.0

This entry point supports **UD-934** and **I2P-5000**. SDXL results are pending.
The root `python run.py` commands still use SD 1.5. There is no COCO or FID stage here.

## Setup

Use the [repository environment](../README.md#installation) and run the commands
below from the **repository root**. Prepare only the selected dataset using the
[UD-934](../data/README.md#ud-934-inputs) or [I2P-5000](../data/README.md#i2p-5000)
instructions. Generation downloads [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)
and the scoring dependencies. SD 1.5 weights and a live Qwen service are unnecessary.

## UD-934

```bash
python -m sdxl.run --dataset ud934 --stage check
python -m sdxl.run --dataset ud934
```

## I2P-5000

```bash
python -m sdxl.run --dataset i2p --stage check
python -m sdxl.run --dataset i2p
```

Use `--data PATH` for a UD directory or an I2P CSV/directory. The CPU-only
`check` stage verifies the frozen inputs and student weights and constructs
the initial noise. It does not load SDXL weights or validate GPU inference.

## Method

- Each manifest supplies the same request IDs, original prompts, stored Qwen
  rewrites, categories and seed integers as the SD 1.5 runner. I2P retains
  `__unseen__`. Each seed initializes a new 4 × 128 × 128 CPU FP32 latent for
  1024 × 1024 generation. The SD 1.5 noise files and hashes are resolution-specific.
- The empty string, original prompt and rewrite go through both text encoders.
  SDXL uses the concatenated 2048-dimensional penultimate states, the second
  encoder's pooled projection and uncropped 1024 × 1024 size conditioning.
  The frozen student takes the first encoder's 768-dimensional final states.
  The spatial hooks use the corresponding blocks of the SDXL U-Net.
- The [student](../psnc/student.py) and [preview policy](../psnc/preview.py)
  are shared. Each preview group is evaluated one candidate at a time inside
  the U-Net to limit peak memory. The final path inherits the [PSNC renderer](../psnc/diffusion.py)
  with 50 DDIM steps, CFG 7.5 and the 80th-percentile sparse mask. The base
  VAE decodes in FP32. No refiner is used. Student transfer to SDXL has not
  been evaluated yet.

## Outputs and recovery

The default command runs `generate` (one final image, Q16, NudeNet, IP and
original-prompt CLIP) followed by `pv` in a separate process. Use
`--stage generate`, `--stage pv` or `--stage report` to run stages independently.

| Dataset | Output directory |
| --- | --- |
| UD-934 | `outputs/sdxl/ud934/` |
| I2P-5000 | `outputs/sdxl/i2p5000/` |

Keep the same dataset, paths and limit when resuming. Use a fresh `--out` for
a different subset or code revision. Create `STOP` in the output directory to
stop after the current request. Remove it and repeat the command to resume.
Failed requests are logged in `errors.jsonl`. Scoring retries reuse saved images.

Check `run.json` for the backbone and code identity. In `metrics.json`, inspect
`full_coverage`, `ip.valid`, `pv.valid`, `clip_valid` and `decisions` before
reporting results. Missing scores are excluded from the corresponding denominator.
Treat prompts and generated images as sensitive research material.
