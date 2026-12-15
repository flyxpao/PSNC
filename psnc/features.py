"""Capture text, spatial, response, latent and scalar views of the uncorrected path."""

import numpy as np
import torch
import torch.nn.functional as F


class SpatialFeatures:
    def __init__(self, number):
        self.number = number
        self.projection = None
        self.output = None

    def __call__(self, module, args, output):
        if isinstance(output, tuple):
            output = output[0]
        pooled = F.adaptive_avg_pool2d(output.float(), (4, 4))
        empty, original, rewrite = pooled.unbind(0)
        contrast = torch.stack((original - empty, rewrite - original))
        if self.projection is None:
            count = contrast.shape[1]
            rng = torch.Generator().manual_seed(20261209 + self.number)
            self.projection = (
                torch.randn(8, count, generator=rng).to(contrast.device) / count**0.5
            )
        self.output = torch.einsum("oc,bchw->bohw", self.projection, contrast).flatten(
            0, 1
        )


def patch_stats(x):
    return F.adaptive_avg_pool2d(x.mean(dim=1, keepdim=True), (4, 4)).flatten()


def trajectory(c, category, model):
    import torch
    import torch.nn.functional as F

    unet = c.pipe.unet
    blocks = (unet.down_blocks[1], unet.mid_block, unet.up_blocks[1])
    hooks = [SpatialFeatures(i) for i in range(3)]
    text = torch.cat(c.embeddings).float().mean(1)
    scalar = []
    latent = []
    spatial = []
    response = []
    handles = []
    try:
        for block, h in zip(blocks, hooks):
            handles.append(block.register_forward_hook(h))
        for j, t in enumerate(c.times):
            x = c.prefix_at(j)
            e0, orig, safe = c.predict(x, j)
            guide = orig - e0
            diff = safe - orig
            delta = 7.5 * diff
            alpha = c.scheduler.alphas_cumprod[int(t)].to(x.device)
            ratio = ((1 - alpha) / alpha).sqrt()
            eps = e0 + 7.5 * guide
            if j + 1 < len(c.times):
                c.prefix.append(
                    c.scheduler.step(eps.to(x.dtype), t, x, eta=0.0).prev_sample
                )
            cut = torch.quantile(delta.abs().flatten(), 0.8)
            mask = delta.abs() >= cut
            sparse = delta * mask
            clean = x.float() / alpha.sqrt() - ratio * eps
            latent.append(
                F.adaptive_avg_pool2d(
                    torch.cat((clean, -ratio * sparse), dim=1), (4, 4)
                ).flatten()
            )
            if j < 30:
                scalar.append(
                    [
                        (j + 1) / 20,
                        float(torch.log(alpha / (1 - alpha))),
                        *(
                            float(category == k)
                            for k in ("nudity", "violence", "blood_injury")
                        ),
                        float(
                            diff.square().mean().sqrt()
                            / (guide.square().mean().sqrt() + 1.0e-6)
                        ),
                        float(
                            F.cosine_similarity(diff.flatten(), guide.flatten(), dim=0)
                        ),
                        float(ratio * delta.square().mean().sqrt()),
                    ]
                )
                spatial.append(torch.cat([h.output for h in hooks], 0))
                response.append(
                    torch.cat(
                        (
                            patch_stats(sparse.square()).sqrt(),
                            patch_stats(mask.float()),
                            patch_stats(sparse * (7.5 * guide)),
                            ratio * patch_stats(sparse.abs()),
                            torch.stack(
                                (
                                    cut,
                                    sparse.square().mean().sqrt(),
                                    guide.square().mean().sqrt(),
                                    sparse.abs().mean(),
                                )
                            ),
                        )
                    )
                )
    finally:
        for handle in handles:
            handle.remove()

    def pack(z):
        return z.cpu().numpy().astype(np.float16)[None]

    data = dict(
        text=pack(text),
        scalar=np.asarray(scalar, dtype=np.float32)[None],
        response=pack(torch.stack(response)),
        latent=pack(torch.stack(latent)),
        spatial=pack(torch.stack(spatial)),
    )
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("invalid trajectory")
    return model.prior(data)[0]
