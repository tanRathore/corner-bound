import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import estimate as E
import learn as L
import model as M

sys.path.append("data/consumer-nlos")
from config import Config
from particle_filter import ParticleFilter

FRESH = 50
NAMES = {"theirs": "their dot product", "likelihood": "model likelihood", "learned": "learned score", "loose": "learned, loose simulator"}
COLORS = {"theirs": "#f59e0b", "likelihood": "#0ea5e9", "learned": "#d946ef", "loose": "#22c55e"}
PLAN = (("theirs", None), ("likelihood", None), ("learned", None), ("likelihood", 0.035), ("learned", 0.035), ("loose", None), ("loose", 0.035))


class Tracker(ParticleFilter):
    def __init__(self, s):
        super().__init__(Config(x_range=(-0.6, 0.6)), t_res=250e-12)
        self.span = slice(s["first"], s["last"])

    def wide(self, y):
        out = np.zeros((len(y), self.cfg.num_lct_bins))
        out[:, self.span] = y
        return out

    def follow(self, frames, w, mask, score=None, seed=0, step=None):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.radius = step or self.cfg.radius
        self.particles, self.velocity = self._init_particles(), self._init_velocity()
        live = mask.any(1)
        out = []
        for y in frames:
            if score is None:
                out.append(self.update(w[live], self.wide(y[live])))
                continue
            logw = score(self.particles.numpy().astype(float), y)
            weight = np.exp(logw - logw.max()) * (self.particles[:, 2].numpy() >= self.min_z)
            self._resample(torch.from_numpy(weight))
            out.append(self.particles.numpy().copy())
            self._propagate()
            self.particles[:FRESH] = self._init_particles()[:FRESH]
        return np.stack(out)

    def agreement(self, at, frames, w, mask):
        live = mask.any(1)
        spot = torch.from_numpy(at.astype(np.float32)).clone()
        spot[:, 2] = spot[:, 2] ** 2
        wall = torch.from_numpy(w[live].astype(np.float32))
        out = []
        for p, y in zip(spot, frames):
            seen = torch.from_numpy((self.mtx @ self.wide(y[live]).T).T.astype(np.float32))
            made = self.canon(pt_cloud=wall, deltas=p[None])[0]
            out.append(float((seen * made).sum() / (seen.norm() * made.norm() + 1e-9)))
        return np.array(out)


def scores(w, s, nets):
    return {"theirs": lambda mask: None,
            "likelihood": lambda mask: lambda cand, y: E.likelihood(cand, y, w, mask, s),
            **{name: lambda mask, net=net: lambda cand, y: L.score(net, cand, y, w, mask, s) for name, net in nets.items()}}


def halves(mask):
    odd = np.add.outer(np.arange(4), np.arange(4)).ravel() % 2
    return [mask * (odd == k)[:, None] for k in (0, 1)]


def simulate(path, w, mask, s, rng):
    bright = np.maximum(1 + E.SPREAD * rng.standard_normal((len(path), 1, 1)), 0.2)
    return np.maximum(M.draw(bright * s["amp"] * M.signal(path, w, s), s, rng), 0) * mask


def cm(x):
    return np.round(100 * np.asarray(x, dtype=float), 2).tolist()


def interval(x, rng, n=2000, block=15):
    cuts = np.array_split(x, max(len(x) // block, 1))
    means = [np.concatenate([cuts[i] for i in rng.integers(0, len(cuts), len(cuts))]).mean() for _ in range(n)]
    return [float(x.mean()), *np.percentile(means, [2.5, 97.5]).tolist()]


def draw(out):
    res = json.load(open(os.path.join(out, "tracking.json")))
    keep = np.load(os.path.join(out, "tracks.npz"))
    fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)
    span = slice(120, 260)
    ax[0].plot(keep["sim_path"][span, 0], keep["sim_path"][span, 2], "k-", lw=2.5, label="true path")
    for name in NAMES:
        ax[0].plot(keep["line_" + name][span, 0], keep["line_" + name][span, 2], color=COLORS[name], lw=1.2, label=NAMES[name])
    ax[0].set_xlabel("along the wall, m")
    ax[0].set_ylabel("distance from the wall, m")
    ax[0].set_title(f"simulated frames {span.start} to {span.stop}, seen from above", fontsize=10)
    ax[0].set_aspect("equal")
    ax[0].legend(fontsize=8)
    labels = [NAMES[r["score"]].replace(" ", "\n") + f"\n{100 * r['step_m']:g} cm" for r in res["simulated"]["rows"]]
    tint = [COLORS[r["score"]] for r in res["simulated"]["rows"]]
    x = np.arange(len(labels))
    total = [r["total_cm"] for r in res["simulated"]["rows"]]
    ax[1].bar(x, total, color=tint)
    for i, r in enumerate(res["simulated"]["rows"]):
        ax[1].plot([i] * len(r["per_run_total_cm"]), r["per_run_total_cm"], "k.", ms=5)
    ax[1].axhline(res["simulated"]["bound_total_cm"], color="k", ls="--", lw=1)
    ax[1].text(len(x) - 0.5, res["simulated"]["bound_total_cm"], "one frame alone, at best ", ha="right", va="bottom", fontsize=8)
    ax[1].set_ylabel("error on simulated frames, cm")
    for k, (key, name) in enumerate((("simulated", "simulated frames"), ("real", "their frames"))):
        ax[2].bar(x + 0.2 * (2 * k - 1), [r["halves_apart_cm"] for r in res[key]["rows"]], 0.4, color=tint, alpha=1 - 0.55 * (1 - k),
                  hatch=None if k else "//", edgecolor="w")
        ax[2].bar(0, 0, color="0.4", alpha=1 - 0.55 * (1 - k), hatch=None if k else "//", edgecolor="w", label=name)
    ax[2].set_ylabel("distance between the two half-sensor tracks, cm")
    ax[2].legend(fontsize=8)
    for one in ax[1:]:
        one.set_xticks(x, labels, fontsize=8)
    ax[1].set_xlabel("step is how far a particle moves per frame")
    fig.savefig(os.path.join(out, "tracking.png"), dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip", type=int, default=30)
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.draw:
        return draw(args.out)

    s = json.load(open(os.path.join(args.out, "calibration.json")))
    cap = np.load("capture/person_tracking.npz")
    w, mask = cap["wall"].astype(float), cap["mask"].astype(float)
    hists, saved = cap["hists"].astype(float), cap["track"].astype(float)
    nets = {"learned": L.Net(len(w)), "loose": L.Net(len(w))}
    for name, file in (("learned", "score.pt"), ("loose", "loose.pt")):
        nets[name].load_state_dict(torch.load(os.path.join(args.weights, file)))
        nets[name].eval()
    kinds = scores(w, s, nets)
    tracker = Tracker(s)
    rng = np.random.default_rng(0)
    late = slice(args.skip, None)
    a, b = halves(mask)
    res = {"skip_frames": args.skip, "particles": tracker.cfg.num_particles, "step_m": tracker.cfg.radius, "eta": tracker.cfg.eta,
           "fresh_particles": FRESH, "brightness_spread": E.SPREAD}
    keep = {}

    def apart(frames, name, step):
        one, two = [tracker.follow(frames, w, m, kinds[name](m), seed=0, step=step).mean(1) for m in (a, b)]
        diff = (one - two)[late]
        return one, two, {"halves_median_cm": cm(np.median(np.abs(diff), 0)), "halves_apart_cm": cm(np.median(np.linalg.norm(diff, axis=1))),
                          "halves_rms_cm": cm(np.sqrt((diff ** 2).mean(0) / 2))}

    print("their code on their frames")
    runs = [tracker.follow(hists, w, mask, seed=k) for k in (0, 1)]
    res["reproduce"] = {"gap_to_saved_cm": cm(np.median(np.abs(runs[0].mean(1) - saved)[late], 0)),
                        "gap_between_runs_cm": cm(np.median(np.abs(runs[0].mean(1) - runs[1].mean(1))[late], 0)),
                        "cloud_cm": cm(runs[0].std(1)[late].mean(0))}
    print("gap to their saved track", res["reproduce"]["gap_to_saved_cm"], "between two runs", res["reproduce"]["gap_between_runs_cm"])

    path = gaussian_filter1d(saved, 5, axis=0, mode="nearest")
    floor = M.sigma(M.bound(path, [w], s, mask))[late]
    res["simulated"] = {"frames": len(path), "repeats": args.repeats, "bound_rms_cm": cm(np.sqrt((floor ** 2).mean(0))),
                        "bound_total_cm": cm(np.sqrt((floor ** 2).sum(1).mean())), "rows": []}
    res["real"] = {"frames": len(hists), "rows": []}
    base = None
    for name, step in PLAN:
        err, cloud = [], []
        for k in range(args.repeats):
            frames = simulate(path, w, mask, s, np.random.default_rng(100 + k))
            got = tracker.follow(frames, w, mask, kinds[name](mask), seed=k, step=step)
            err.append((got.mean(1) - path)[late])
            cloud.append(got.std(1)[late].mean(0))
            if k == 0 and step is None:
                keep["sim_frames"], keep["sim_" + name], keep["line_" + name] = frames, got, got.mean(1)
        err = np.stack(err)
        row = {"score": name, "step_m": step or tracker.cfg.radius, "rmse_cm": cm(np.sqrt((err ** 2).mean((0, 1)))),
               "total_cm": cm(np.sqrt((err ** 2).sum(2).mean())), "bias_cm": cm(err.mean((0, 1))), "cloud_cm": cm(np.mean(cloud, 0)),
               "per_run_total_cm": cm(np.sqrt((err ** 2).sum(2).mean(1))),
               **apart(simulate(path, w, mask, s, np.random.default_rng(100)), name, step)[2]}
        res["simulated"]["rows"].append(row)
        print("simulated", name, "step", row["step_m"], "error", row["rmse_cm"], "total", row["total_cm"], "halves", row["halves_apart_cm"], flush=True)

        got = tracker.follow(hists, w, mask, kinds[name](mask), seed=0, step=step)
        if step is None:
            keep["real_" + name] = got
        one, two, row = apart(hists, name, step)
        seen = np.concatenate([tracker.agreement(one, hists, w, b)[late], tracker.agreement(two, hists, w, a)[late]])
        fit = np.concatenate([[E.likelihood(p[None], y, w, m, s)[0] for p, y in zip(est[late], hists[late])]
                              for est, m in ((one, b), (two, a))])
        base = base or (seen, fit)
        row = {"score": name, "step_m": step or tracker.cfg.radius, **row,
               "gap_to_saved_cm": cm(np.median(np.abs(got.mean(1) - saved)[late], 0)), "cloud_cm": cm(got.std(1)[late].mean(0)),
               "their_measure_on_unseen_zones": interval(seen, rng), "their_measure_gain": interval(seen - base[0], rng),
               "my_likelihood_gain": interval(fit - base[1], rng)}
        res["real"]["rows"].append(row)
        print("real", name, "step", row["step_m"], "halves", row["halves_apart_cm"], "their measure on unseen zones",
              round(row["their_measure_on_unseen_zones"][0], 4), flush=True)
    keep["sim_path"] = path

    json.dump(res, open(os.path.join(args.out, "tracking.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(args.out, "tracks.npz"),
                        **{k: np.rint(1000 * v[:, ::8]).astype(np.int16) if v.ndim == 3 and v.shape[1] == tracker.cfg.num_particles
                           else v.astype(np.float32) for k, v in keep.items()})

    draw(args.out)
    print("wrote", os.path.join(args.out, "tracking.json"))


if __name__ == "__main__":
    main()
