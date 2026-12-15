import numpy as np
from scipy.special import ndtr

RHO = 299792458 * 250e-12 / 2


def wall(width=0.75, n=4, center=0.0):
    c = width * ((np.arange(n) + 0.5) / n - 0.5)
    x, y = np.meshgrid(center + c, c)
    return np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], 1)


def signal(p, w, s):
    r = np.linalg.norm(w - np.asarray(p, dtype=float)[..., None, :], axis=-1)[..., None]
    edges = np.arange(s["first"], s["last"] + 1)
    cdf = ndtr((edges - r / RHO - s["delay"]) * 2.3548 / s["fwhm"])
    return np.diff(cdf, axis=-1) / r ** s["falloff"] * np.reshape(s.get("gain", 1.0), (-1, 1))


def spread(mean, s):
    return np.sqrt(s["noise"] ** 2 + s["shot"] * mean)


def draw(mean, s, rng, mix=0.0):
    hits = s["shot"] * rng.poisson(mean / s["shot"]) if np.any(s["shot"]) else mean
    z = rng.standard_normal(np.shape(mean))
    z[..., 1:] = (z[..., 1:] + mix * z[..., :-1]) / np.sqrt(1 + mix ** 2)
    return hits + s["noise"] * z


def clipped(mean, sd):
    u = mean / sd
    pdf = np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)
    m1 = mean * ndtr(u) + sd * pdf
    m2 = (mean * mean + sd * sd) * ndtr(u) + mean * sd * pdf
    return m1, np.sqrt(np.maximum(m2 - m1 * m1, 1e-12))


def fisher(p, w, s, weight, merge=1, h=1e-4):
    p = np.asarray(p, dtype=float)
    cols = [s["amp"] * (signal(p + h * e, w, s) - signal(p - h * e, w, s)) / (2 * h) for e in np.eye(3)]
    j = np.stack(cols + [signal(p, w, s)], -1) * weight[..., None]
    j = j.reshape(*j.shape[:-2], -1, merge, 4).sum(-2)
    var = merge * s["noise"] ** 2 + s["shot"] * s["amp"] * j[..., 3]
    j = j / np.sqrt(var)[..., None]
    j = j.reshape(*j.shape[:-3], -1, 4)
    return np.swapaxes(j, -1, -2) @ j


def bound(p, walls, s, weight, frames=1, merge=1):
    info = frames * sum(fisher(p, w, s, weight, merge) for w in walls)
    return np.linalg.inv(info + 1e-9 * np.eye(4))[..., :3, :3]


def sigma(cov):
    return np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
