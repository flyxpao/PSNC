"""Download the pinned SDXL components and the same final scorers as PSNC."""

from psnc.assets import LOCK, MODELS, download, snapshot, verify_student

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
FOLDER = "sdxl-base-1.0/" + REVISION
FILES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json",
    "text_encoder_2/model.fp16.safetensors",
    "tokenizer/*",
    "tokenizer_2/*",
)


def prepare():
    verify_student()
    snapshot(MODEL, REVISION, FILES, FOLDER)
    download(LOCK["q16_url"], MODELS / "prompts.p", LOCK["q16"])
    download(
        f"https://openaipublic.azureedge.net/clip/models/{LOCK['clip']}/ViT-L-14.pt",
        MODELS / "ViT-L-14.pt",
        LOCK["clip"],
    )
