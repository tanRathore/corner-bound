import numpy as np
from scipy.optimize import least_squares
from scipy.special import log_ndtr

import model as M

LO, HI = (-2.0, -0.8, 0.3), (0.8, 0.8, 2.0)
SPREAD = 0.3


def lookup(w, s, weight, step=0.08):
    axes = [np.arange(a, b + 1e-9, step) for a, b in zip(LO, HI)]
    cand = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    tpl = (M.signal(cand, w, s) * weight).reshape(len(cand), -1).astype(np.float32)
    return {"cand": cand, "tpl": tpl, "norm": np.maximum((tpl ** 2).sum(1), 1e-30)}


def residual(q, y, w, s, keep, clip):
    mean = q[3] * M.signal(q[:3], w, s)
    sd = M.spread(mean, s)
    if clip:
        mean, sd = M.clipped(mean, sd)
    return np.concatenate([((y - mean) / sd)[keep], np.sqrt(2 * np.log(2 * sd[keep] / s["noise"]))])


def locate(y, look, w, s, weight, clip=False):
    flat = (y - (s["noise"] / np.sqrt(2 * np.pi) if clip else 0)) * weight
    dot = look["tpl"] @ flat.ravel().astype(np.float32)
    i = np.argmax(np.maximum(dot, 0) ** 2 / look["norm"])
    start = [*look["cand"][i], max(dot[i] / look["norm"][i], 1.0)]
    fit = least_squares(residual, start, args=(y, w, s, weight > 0, clip), bounds=([-np.inf] * 3 + [0], np.inf))
    return np.array([fit.x[0], fit.x[1], abs(fit.x[2]), fit.x[3]])


def mills(u):
    return np.exp(-0.5 * u * u - log_ndtr(-u)) / np.sqrt(2 * np.pi)


def likelihood(cand, y, w, mask, s, steps=4):
    t = M.signal(cand, w, s) * mask
    sd = M.spread(s["amp"] * t, s)
    pos, zero = (y > 0) & (mask > 0), (y <= 0) & (mask > 0)
    tp, sp, c = t[:, pos], sd[:, pos], (t / sd)[:, zero]
    a = (tp * y[pos] / sp ** 2).sum(1)
    b = (tp ** 2 / sp ** 2).sum(1)
    fixed = -np.log(sp).sum(1) - 0.5 * (y[pos] ** 2 / sp ** 2).sum(1)
    g0, v = s["amp"], (SPREAD * s["amp"]) ** 2
    g = np.full(len(cand), g0)
    for step in range(steps + 1):
        u = g[:, None] * c
        lam = mills(u)
        curve = b + (c * c * lam * (lam - u)).sum(1) + 1 / v
        if step < steps:
            g = np.maximum(g + (a - g * b - (c * lam).sum(1) - (g - g0) / v) / curve, 1.0)
    return fixed + g * a - 0.5 * g * g * b + log_ndtr(-u).sum(1) - (g - g0) ** 2 / (2 * v) - 0.5 * np.log(curve * v)
