"""Tail-30 DDIM probes in the frozen batches. Never used as final outputs."""

import numpy as np
import torch


def _batches(total):
    # Preserve the locked preview batch membership through the strided part.
    # A batch can contain steps after an outstanding odd step.
    last_strided = max(0, total - 2)
    grid = tuple(k for k in range(1, last_strided + 1) if k <= 8 or k % 2 == 0)
    odds = tuple(range(9, last_strided + 1, 2))
    batches = [
        sequence[i : i + 5]
        for sequence in (grid, odds)
        for i in range(0, len(sequence), 5)
    ]
    return sorted(batches, key=lambda batch: batch[0]) + [
        (k,) for k in range(last_strided + 1, total + 1)
    ]


def tail(c, starts, cut=30, batch=5):
    # Preserve the influential early DDIM transitions, then take strides of two.
    # Omit at least one U-Net evaluation even for the final candidate start.
    assert max(starts) <= 48
    states = [c.prefix_at(k - 1) for k in starts]
    scheduler = c.scheduler
    alpha = scheduler.alphas_cumprod.cuda()[c.times.long()]
    for i in range(min(starts) - 1, 50):
        active = [
            j
            for j, k in enumerate(starts)
            if k - 1 == i or (k - 1 < i and (i <= cut or (i - cut) % 2 == 0))
        ]
        nxt = i + 1 if i < cut or (i - cut) % 2 else i + 2
        for offset in range(0, len(active), batch):
            ids = active[offset : offset + batch]
            z = torch.cat([states[j] for j in ids])
            empty, orig, safe = c.predict(z, i)
            delta = 7.5 * (safe - orig)
            threshold = torch.quantile(delta.abs().flatten(1), 0.8, dim=1).view(
                -1, 1, 1, 1
            )
            eps = (
                empty + 7.5 * (orig - empty) + delta * (delta.abs() >= threshold)
            ).to(z.dtype)
            if nxt == i + 1:
                new = scheduler.step(eps, c.times[i], z, eta=0.0).prev_sample
            else:
                a = alpha[i]
                b = alpha[nxt] if nxt < 50 else scheduler.final_alpha_cumprod.cuda()
                clean = (z - (1 - a).sqrt() * eps) / a.sqrt()
                new = b.sqrt() * clean + (1 - b).sqrt() * eps
            for j, item in zip(ids, new.split(1), strict=True):
                states[j] = item
    return torch.cat(states).float()


def visual(pipe, ev, z):
    # Original 3.0.8 accepts paths only. Reproduce its square-image RGB preprocessing in memory.
    import cv2
    from nudenet.nudenet import _postprocess

    net, pre, prototypes, nn, _ = ev
    vectors = []
    scores = []
    for value in z.split(1):
        decoded = pipe.vae.decode(
            value / pipe.vae.config.scaling_factor, return_dict=False
        )[0]
        if not torch.isfinite(decoded).all():
            raise ValueError("Nonfinite visual features")
        im = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
        raw = net.encode_image(pre(im)[None].cuda())
        feat = raw / raw.norm(dim=-1, keepdim=True)
        sim = ((100.0 * feat) @ prototypes.T)[0].float().cpu().numpy()
        w = nn.input_width
        assert im.width == im.height and w == nn.input_height
        rgb = cv2.resize(np.asarray(im), (w, w)).astype("float32") / 255.0
        out = nn.onnx_session.run(None, {nn.input_name: rgb.transpose(2, 0, 1)[None]})
        detections = _postprocess(out, im.width / w, 0, 0)
        target = {4, 14}
        flag = any(
            d["class"] in {"FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED"}
            for d in detections
        )
        score = float(out[0][0, [4 + j for j in sorted(target)]].max())
        vectors.append(feat[0].cpu().numpy())
        scores.append([float(sim[1] - sim[0]), score, float(flag)])
    return dict(clip=np.array(vectors), signal=np.array(scores))


def make_preview(ctx, ev):
    cache = {}

    def query(k):
        if k not in cache:
            group = next(g for g in _batches(50) if k in g)
            values = visual(ctx.pipe, ev, tail(ctx, group))
            for j, row, x in zip(group, values["signal"], values["clip"], strict=True):
                cache[j] = (*map(float, row), x)
        return cache[k]

    return query, cache
