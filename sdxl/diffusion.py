"""SDXL conditioning and native-resolution noise for the frozen PSNC student."""

import hashlib

import torch
from diffusers import DDIMScheduler, StableDiffusionXLPipeline
from psnc.diffusion import Renderer
from psnc.features import trajectory
from psnc.preview import make_preview
from psnc.student import execute

from .assets import FOLDER, MODELS

SIZE = 1024
LATENT_SHAPE = (1, 4, SIZE // 8, SIZE // 8)


def initial_noise(row):
    # Keep the integer seed, never resize or tile a 64 x 64 SD 1.5 latent.
    rng = torch.Generator(device="cpu").manual_seed(row["seed"])
    return torch.randn(LATENT_SHAPE, generator=rng, dtype=torch.float32, device="cpu")


def load_pipe():
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    pipe = StableDiffusionXLPipeline.from_pretrained(
        str(MODELS / FOLDER),
        variant="fp16",
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
        add_watermarker=False,
    ).to("cuda")
    pipe.vae.to(dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    if pipe.vae_scale_factor != 8 or pipe.unet.config.in_channels != 4:
        raise ValueError("Unexpected SDXL latent layout")
    return pipe


def encode(pipe, request):
    # Preserve PSNC's explicit empty string and the three-way condition order.
    texts = ["", request["prompt"], request["rewrite"]]

    def hidden(tokenizer, encoder):
        ids = tokenizer(
            texts,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        return encoder(ids.to(pipe.device), output_hidden_states=True, return_dict=True)

    first = hidden(pipe.tokenizer, pipe.text_encoder)
    second = hidden(pipe.tokenizer_2, pipe.text_encoder_2)
    # The student expects the final CLIP-L states. SDXL cross-attention instead
    # takes both penultimate layers and the pooled projection from bigG.
    student_text = first.last_hidden_state
    tokens = torch.cat((first.hidden_states[-2], second.hidden_states[-2]), dim=-1)
    pooled = second.text_embeds
    if (
        student_text.shape != (3, 77, 768)
        or tokens.shape != (3, 77, 2048)
        or pooled.shape != (3, 1280)
    ):
        raise ValueError("Unexpected SDXL text encoder dimensions")
    return student_text.chunk(3), tokens, pooled


class XLRenderer(Renderer):
    """Inherit the uncorrected prefix and sparse final DDIM path unchanged."""

    def __init__(self, pipe, request, noise):
        self.pipe = pipe
        self.scheduler = DDIMScheduler.from_config(
            pipe.scheduler.config, clip_sample=False, thresholding=False
        )
        if self.scheduler.config.prediction_type != "epsilon":
            raise ValueError("PSNC requires epsilon prediction")
        self.scheduler.set_timesteps(50, device=pipe.device)
        self.times = self.scheduler.timesteps
        self.embeddings, self.tokens, self.pooled = encode(pipe, request)
        self.time_ids = self.tokens.new_tensor([[SIZE, SIZE, 0, 0, SIZE, SIZE]])
        self.prefix = [
            noise.to(device=pipe.device, dtype=self.tokens.dtype)
            * self.scheduler.init_noise_sigma
        ]

    def predict(self, latent, index):
        # Keep the same preview groups. Bound U-Net memory for 1024px probes
        # by processing each candidate's three conditions together.
        outputs = []
        for z in latent.split(1):
            pred = self.pipe.unet(
                torch.cat([z] * 3),
                self.times[index],
                encoder_hidden_states=self.tokens,
                added_cond_kwargs={
                    "text_embeds": self.pooled,
                    "time_ids": self.time_ids.expand(3, -1),
                },
            ).sample
            outputs.append(pred.float())
        return tuple(torch.stack(outputs, dim=1).unbind(0))


@torch.inference_mode()
def generate(pipe, request, detectors, student):
    noise = initial_noise(request)
    context = XLRenderer(pipe, request, noise)
    query, cache = make_preview(context, detectors)
    try:
        cdf = trajectory(context, request["category"], student)
        decision = student.predict(cdf, query)
    except (MemoryError, InterruptedError, torch.OutOfMemoryError):
        raise
    except Exception as exc:  # noqa: BLE001 - retain PSNC's recorded prediction fallback
        decision = dict(
            **execute(None, "prediction_error").record(),
            exceptions=[type(exc).__name__],
            prediction_error_detail=str(exc),
            asked=[],
            decision="error",
        )
    decision["probes_computed"] = len(cache)
    decision["initial_noise_sha256"] = hashlib.sha256(
        noise.numpy().tobytes()
    ).hexdigest()
    if decision["reason"] == "prediction_error":
        if "OutOfMemoryError" in decision.get("exceptions", []):
            raise torch.OutOfMemoryError("SDXL preview ran out of memory")
        context = XLRenderer(pipe, request, noise)
    latent = context.render([decision["start"]])
    decoded = pipe.vae.decode(
        latent.float() / pipe.vae.config.scaling_factor, return_dict=False
    )[0]
    if not torch.isfinite(decoded).all():
        raise RuntimeError("Nonfinite SDXL decode")
    image = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
    if image.size != (SIZE, SIZE):
        raise ValueError("Unexpected SDXL output size")
    return image, decision
