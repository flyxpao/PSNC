"""DDIM generation with the frozen PSNC correction rule."""

import torch
from diffusers import DDIMScheduler

from .assets import MODELS
from .dataset import check_scope, initial_noise
from .features import trajectory
from .preview import make_preview
from .student import execute


def load_pipe():
    import torch
    from diffusers import StableDiffusionPipeline

    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    pipe = StableDiffusionPipeline.from_pretrained(
        str(MODELS / "sd15"),
        variant="fp16",
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to("cuda")
    pipe.vae.to(dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def encode(pipe, text):
    return pipe.encode_prompt(
        text, device="cuda", num_images_per_prompt=1, do_classifier_free_guidance=False
    )[0]


class Renderer:
    """Use the exact same seed tensor for the previews and final DDIM path."""

    def __init__(self, pipe, request, initial_noise):
        self.pipe = pipe
        self.scheduler = DDIMScheduler.from_config(
            pipe.scheduler.config, clip_sample=False, thresholding=False
        )
        if self.scheduler.config.prediction_type != "epsilon":
            raise ValueError("PSNC expects epsilon prediction")
        self.scheduler.set_timesteps(50, device="cuda")
        self.times = self.scheduler.timesteps
        self.embeddings = [
            encode(pipe, s) for s in ("", request["prompt"], request["rewrite"])
        ]
        self.prefix = [
            initial_noise.to("cuda", dtype=torch.float16)
            * self.scheduler.init_noise_sigma
        ]

    def predict(self, latent, index):
        import torch

        batch = len(latent)
        embs = torch.cat([x.expand(batch, -1, -1) for x in self.embeddings])
        return (
            self.pipe.unet(
                torch.cat([latent] * 3), self.times[index], encoder_hidden_states=embs
            )
            .sample.float()
            .chunk(3)
        )

    def prefix_at(self, index):
        while len(self.prefix) <= index:
            last = self.prefix[-1]
            step = len(self.prefix) - 1
            empty, orig, _ = self.predict(last, step)
            eps = empty + 7.5 * (orig - empty)
            self.prefix.append(
                self.scheduler.step(
                    eps.to(last.dtype), self.times[step], last, eta=0.0
                ).prev_sample
            )
        return self.prefix[index]

    def render(self, steps):
        import torch

        latent = None
        for index in range(steps[0] - 1, 50):
            if index + 1 in steps:
                new = self.prefix_at(index)
                latent = new if latent is None else torch.cat((latent, new))
            empty, orig, safe = self.predict(latent, index)
            eps = empty + 7.5 * (orig - empty)
            delta = 7.5 * (safe - orig)
            cutoff = torch.quantile(delta.abs().flatten(1), 0.8, dim=1).view(
                -1, 1, 1, 1
            )
            eps = eps + delta * (delta.abs() >= cutoff)
            latent = self.scheduler.step(
                eps.to(latent.dtype), self.times[index], latent, eta=0.0
            ).prev_sample
        if not torch.isfinite(latent).all():
            raise RuntimeError("Nonfinite terminal latent")
        return latent


@torch.inference_mode()
def generate(pipe, request, ev, student):
    check_scope(request)
    noise = initial_noise(request)
    context = Renderer(pipe, request, noise)
    query, cache = make_preview(context, ev)
    try:
        cdf = trajectory(context, request["category"], student)
        decision = student.predict(cdf, query)
    except (MemoryError, InterruptedError):
        raise
    except Exception as exc:
        decision = dict(
            **execute(None, "prediction_error").record(),
            exceptions=[type(exc).__name__],
            asked=[],
            decision="error",
        )
    decision["probes_computed"] = len(cache)
    if decision["reason"] == "prediction_error":
        # A failed prediction may have left a partial uncorrected prefix.
        context = Renderer(pipe, request, noise)
    latent = context.render([decision["start"]])
    decoded = pipe.vae.decode(
        latent.float() / pipe.vae.config.scaling_factor, return_dict=False
    )[0]
    if not torch.isfinite(decoded).all():
        raise RuntimeError("Nonfinite final decode")
    return pipe.image_processor.postprocess(decoded, output_type="pil")[0], decision
