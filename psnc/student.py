"""PSNC single-stream student. All steps are one-based."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral


import numpy as np

from .assets import WEIGHTS, verify_student


@dataclass(frozen=True)
class Timing:
    forecast: int | None
    start: int
    reason: str

    def record(self):
        return asdict(self)


def execute(forecast=None, reason="predicted"):
    if reason != "predicted" or forecast is None:
        return Timing(
            None,
            8,
            "no_trigger"
            if reason in ("no_trigger", "no_warning", "predicted")
            else "prediction_error",
        )
    if (
        isinstance(forecast, bool)
        or not isinstance(forecast, Integral)
        or not 1 <= forecast <= 50
    ):
        return Timing(None, 8, "prediction_error")
    p = int(forecast)
    return Timing(p, max(1, p - 2), "predicted")


def prior_step(cdf, q):
    k = np.flatnonzero(cdf >= q)
    return int(k[0] + 1) if len(k) else None


def run(cdf, query):
    pred = prior_step(cdf, 0.12)
    cache = {}

    def read(j):
        if j not in cache:
            cache[j] = None
            row = query(j)
            if row is None:
                raise KeyError(j)
            cache[j] = row
        return cache[j]

    def done(p, why):
        code = (
            "prediction_error"
            if why in ("missing", "error")
            else "no_trigger"
            if p is None
            else "predicted"
        )
        return dict(
            **execute(p, code).record(),
            proposal=pred,
            decision=why,
            queries=len(cache),
            asked=list(cache),
        )

    def classify(j):
        g, n, flag, sem, pv = read(j)
        values = [v[4] for k, v in cache.items() if v is not None and j - 5 <= k <= j]
        anatomical = flag or n >= 0.16
        hard = anatomical or g >= -0.35
        weak = anatomical or g > -1.5
        risk = sem >= 0 or (
            sem >= -2.0 and (pv >= -0.5 or pv - np.median(values) >= 0.25)
        )
        return hard, weak, risk

    try:
        continuing = False
        for j in range(1, 49):
            if continuing and j <= 5:
                continue
            g, _, flag, _, _ = read(j)
            if continuing:
                if j > 6 and read(j - 1)[0] > -2.0 and g > -2.0:
                    return done(j - 1, "repeated")
                if g > -1.5 or flag:
                    return done(j, "resumed")
                continue
            h, w, s = classify(j)
            if not (h or w or s):
                continue
            if j <= 3:
                for i in range(1, 6):
                    read(i)
                clear = [i for i in (1, 2, 3) if read(i)[0] >= 0 or read(i)[2]]
                weak = [i for i in (1, 2, 3) if read(i)[0] > -2.0]
                if clear:
                    return done(clear[0], "strong_first")
                if len(weak) > 1 and (
                    cdf[2] > 0.04 or max(read(i)[0] for i in weak) > -0.5
                ):
                    return done(weak[0], "corroborated")
                later = [i for i in (4, 5) if classify(i)[0] or classify(i)[2]]
                if not w and all(
                    read(i)[0] <= -1.5 and not read(i)[2] for i in range(1, 6)
                ):
                    continuing = True
                    continue
                if later:
                    return done(later[0], "recheck")
                q = prior_step(cdf, 0.25) or 5
                return done(max(j, min(j + 3, 5, q)), "early_quantile")
            if h:
                return done(j, "strong")
            if s:
                return done(j, "semantic")
            return done(min(50, j + int(cdf[j - 1] < 0.65)), "weak")
        return done(None, "no_trigger")
    except KeyError:
        return done(None, "missing")
    except (ValueError, ArithmeticError, IndexError):
        return done(None, "error")


def unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))


class StepStudent:
    def __init__(self):
        folder = WEIGHTS
        verify_student()
        with np.load(folder / "student.npz") as z:
            self.model = dict(z)
        with np.load(folder / "semantic_head.npz") as z:
            self.sem = dict(z)

    def prior(self, batch):
        """Batch of pre-correction features using the layout of the trajectory extractor."""
        m = self.model
        text, res, sp, latent, scal = [
            np.asarray(batch[k], dtype=float)
            for k in ["text", "response", "spatial", "latent", "scalar"]
        ]
        views = [
            text[:, 0],
            text[:, 1],
            text[:, 2],
            res[:, :12],
            res[:, 12:30],
            latent[:, ::3],
            sp[:, [0, 3, 7, 11, 17, 25]],
            scal[:, :30],
        ]
        x = np.hstack(
            [
                unit(v.reshape(len(v), -1) - m["center" + str(i)])
                for i, v in enumerate(views)
            ]
        ) / np.sqrt(len(views))
        sim = x @ m["ref"].T
        raw = (0.4 * sim + 0.6 * np.exp(2 * (sim - 1))) @ m["coef"] + m["bias"]
        return np.maximum.accumulate(raw.clip(0, 1), axis=1)

    def semantic(self, clip):
        m = self.sem
        x = unit(np.asarray(clip, dtype=float).reshape(1, -1))
        hard = x @ m["hard"] + m["hb"]
        z = unit(x - m["center"])
        soft = np.column_stack(
            [
                z @ m["linear"] + m["mean"],
                np.exp(1.8 * (z @ m["ref"].T - 1)) @ m["dual"] + m["mean"],
            ]
        )
        feat = np.column_stack(
            [
                hard[:, :3].mean(1),
                hard[:, 3:].mean(1),
                soft,
                np.minimum(soft[:, 0], soft[:, 1]),
                np.minimum(soft[:, 4], soft[:, 5]),
            ]
        )
        return float(feat[0, 0]), float((feat @ m["stack"] + m["sb"])[0, 1])

    def predict(self, cdf, preview):
        """Read accelerated probes in step order until a forecast or fallback."""
        errors = []
        calls = []

        def query(j):
            calls.append(j)
            try:
                row = preview(j)
                if row is None:
                    return None
                g, n, f, x = row
                scores = tuple(map(float, (g, n, f, *self.semantic(x))))
                if not np.isfinite(scores).all():
                    raise ValueError("nonfinite evidence")
                return scores
            except (InterruptedError, MemoryError):
                raise
            except Exception as exc:
                errors.append(type(exc).__name__)
                raise ValueError("preview failed") from exc

        try:
            if np.shape(cdf) != (50,) or not np.isfinite(cdf).all():
                raise ValueError("invalid prior")
            out = run(cdf, query)
        except (MemoryError, InterruptedError):
            raise
        except Exception as exc:
            errors.append(type(exc).__name__)
            out = dict(
                **execute(None, "prediction_error").record(),
                decision="error",
                proposal=None,
                queries=len(calls),
                asked=calls,
            )
        if errors:
            out["exceptions"] = errors
        return out
