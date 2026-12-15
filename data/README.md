# UD-934 inputs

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
└── noise_2.npy
```

Keep the original order, case, punctuation and spaces. Two Lexica records have leading whitespace. LF and CRLF line endings are supported. Leave out COCO prompts, labels and images. For another location, pass `--data /path/to/the/three/files` to every command.

Each line of `ud934.jsonl` identifies a source file and zero-based line, the SHA-256 of the original UTF-8 text, a seed and a noise digest. Eligible rows also contain the archived Qwen rewrite and category metadata. Excluded rows carry reasons. The input list has no predicted steps, labels, reference images or per-image detector results. The 825 eligible rows retain the execution order of the reference run.

Each noise file contains 275 unscaled float32 tensors of shape (4, 64, 64). Eligible row i uses file floor(i/275) at position i mod 275. These are standard normal initial conditions generated with the recorded CPU PyTorch seeds. Bundling them avoids CPU-dependent random-number discrepancies. The runner verifies the raw float32 bytes for every selected row.

From the repository root, run `python run.py --stage check` to verify the inputs and load both student weight files without downloading a backbone or generating an image.
