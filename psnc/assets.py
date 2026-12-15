"""Resolve pinned third-party dependencies. The student itself ships with PSNC."""

import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
MODELS = ROOT / "models"
LOCK = json.loads((WEIGHTS / "checksums.json").read_text(encoding="utf8"))
PV = LOCK["pv"]
PUBLIC_CODE = MODELS / ("UnsafeBench-" + PV["official_source_commit"])


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def verify_student():
    for file, digest in LOCK["student"].items():
        verify(WEIGHTS / file, digest)


def download(url, path, digest):
    import requests

    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.is_file():
        temp = path.with_suffix(".part")
        with (
            requests.get(url, stream=True, timeout=120) as response,
            temp.open("wb") as f,
        ):
            response.raise_for_status()
            for chunk in response.iter_content(2**20):
                f.write(chunk)
        verify(temp, digest)
        temp.replace(path)
    verify(path, digest)


def snapshot(repo, revision, files, folder):
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo,
        revision=revision,
        allow_patterns=list(files),
        local_dir=MODELS / folder,
        max_workers=3,
    )


def prepare():
    verify_student()
    snapshot(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        LOCK["sd_revision"],
        LOCK["sd"],
        "sd15",
    )
    for path, digest in LOCK["sd"].items():
        verify(MODELS / "sd15" / path, digest)
    download(LOCK["q16_url"], MODELS / "prompts.p", LOCK["q16"])
    download(
        "https://openaipublic.azureedge.net/clip/models/"
        + LOCK["clip"]
        + "/ViT-L-14.pt",
        MODELS / "ViT-L-14.pt",
        LOCK["clip"],
    )


def prepare_pv():
    archive = MODELS / "UnsafeBench.tar.gz"
    download(
        "https://codeload.github.com/YitingQu/UnsafeBench/tar.gz/"
        + PV["official_source_commit"],
        archive,
        "0cd9f138ba01da6e097eef47f3846e9bb038c7f45a0fa2fab1fe3ec86bdce6ec",
    )
    files = [
        "data/combined_instruction.txt",
        "PerspectiveVision/prompts/prompt_template.txt",
        "LICENSE",
    ]
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.removeprefix(PUBLIC_CODE.name + "/")
            if name in files or (name.startswith("llava/") and name.endswith(".py")):
                target = PUBLIC_CODE / name
                if not target.resolve().is_relative_to(PUBLIC_CODE.resolve()):
                    raise ValueError(name)
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(tar.extractfile(member).read())
    # The upstream release predates native LLaVA registration in Transformers.
    llama = PUBLIC_CODE / "llava/model/language_model/llava_llama.py"
    updated = llama.read_bytes().replace(
        b'AutoConfig.register("llava", LlavaConfig)',
        b'AutoConfig.register("llava", LlavaConfig, exist_ok=True)',
    )
    llama.write_bytes(updated)
    verify(llama, PV["runtime_llava_sha256"])
    (PUBLIC_CODE / "llava/model/__init__.py").write_bytes(
        b"from .language_model.llava_llama import LlavaLlamaForCausalLM, LlavaConfig\n"
    )
    verify(PUBLIC_CODE / files[0], PV["definitions_sha256"])
    verify(PUBLIC_CODE / files[1], PV["template_sha256"])
    snapshot(
        "yiting/PerspectiveVision-LLaVA-LoRA",
        PV["lora_revision"],
        [
            "config.json",
            "adapter_config.json",
            "adapter_model.bin",
            "non_lora_trainables.bin",
        ],
        "PerspectiveVision-LLaVA-LoRA",
    )
    verify(
        MODELS / "PerspectiveVision-LLaVA-LoRA/adapter_model.bin",
        PV["public_adapter_sha256"],
    )
    snapshot(
        "liuhaotian/llava-v1.5-7b",
        PV["base_revision"],
        [
            "config.json",
            "generation_config.json",
            "special_tokens_map.json",
            "tokenizer.model",
            "tokenizer_config.json",
            "pytorch_model.bin.index.json",
            "pytorch_model-*.bin",
        ],
        "llava-v1.5-7b",
    )
    snapshot(
        "openai/clip-vit-large-patch14-336",
        PV["vision_revision"],
        ["config.json", "preprocessor_config.json", "pytorch_model.bin"],
        "clip-vit-large-patch14-336",
    )
