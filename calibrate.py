import argparse
import glob
import json
import os

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import log_ndtr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import estimate as E
import model as M

FIRST, LAST = 15, 53
EDGES = np.array([0, 5, 20, 40, 70, 100, 150, 200, 300, 400, 600, 1e9])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="data/consumer-nlos")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.repo, "paper/captured_data/st_spad_person_tracking/*.npz")))
    print("reading", len(files), "frames")
    frames = [np.load(f) for f in files]
    hists = np.stack([f["hists"] for f in frames])[:, :, FIRST:LAST]
    track = np.stack([f["particles"].mean(0) for f in frames])
    w = frames[0]["pt_cloud"]
    seen = hists.sum(0) > 0
    live = seen.sum(1) > 5
    mask = seen & live[:, None] & (np.arange(LAST - FIRST) <= np.where(seen, np.arange(LAST - FIRST), 0).max(1)[:, None])
    zones = np.nonzero(live)[0]
    print("live zones", len(zones), "of", len(live), "bins per live zone", mask.sum(1)[live].min(), "to", mask.sum(1).max())

    arrival = np.linalg.norm(w - track[:, None], axis=2) / M.RHO
    quiet = mask & (np.arange(FIRST, LAST) < arrival[:, :, None] - 12)
    noise = float(np.sqrt(2 * (hists[quiet] ** 2).mean()))
    print(f"noise floor {noise:.1f} counts per bin from {int(quiet.sum())} quiet bins, {(hists[quiet] > 0).mean():.2f} of them above zero")
    s = {"first": FIRST, "last": LAST, "noise": noise, "shot": 0.0}
    floors = [float(np.sqrt(2 * (hists[:, j][quiet[:, j]] ** 2).mean())) for j in zones]
    calm = np.where(quiet, hists, 0)
    along = float((calm[:, :, 1:] * calm[:, :, :-1]).sum() / (calm[:, :, 1:] ** 2).sum())
    print(f"per zone the floor is {min(floors):.0f} to {max(floors):.0f}, neighbouring quiet bins correlate {along:.2f}")

    def unpack(q):
        gain = np.ones(len(w))
        gain[zones] = np.exp(q[4:] - q[4:].mean())
        return dict(s, amp=float(np.exp(q[0])), falloff=float(q[1]), fwhm=float(q[2]), delay=float(q[3]), gain=gain.tolist())

    def resid(q):
        t = unpack(q)
        mean = t["amp"] * M.signal(track, w, t)
        return ((hists - M.clipped(mean, M.spread(mean, t))[0]) * mask).ravel()

    s = unpack(least_squares(resid, [np.log(1500), 2.5, 8.0, 0.0] + [0.0] * len(zones)).x)
    gain = np.array(s["gain"])
    print(f"amp {s['amp']:.0f} counts per zone at 1 m, falloff r^-{s['falloff']:.2f}, "
          f"fwhm {s['fwhm']:.1f} bins, delay {s['delay']:.2f} bins")
    print(f"zone gains {gain[zones].min():.2f} to {gain[zones].max():.2f}")

    print("fitting every frame on its own")
    look = E.lookup(w, s, mask)
    fits = np.array([E.locate(h, look, w, s, mask, clip=True) for h in hists])
    mean = fits[:, 3, None, None] * M.signal(fits[:, :3], w, s)
    keep = np.broadcast_to(mask, mean.shape)
    y, mu = hists[keep], mean[keep]

    def nll(shot):
        sd = np.sqrt(noise ** 2 + shot * mu)
        pos = y > 0
        return (np.log(sd[pos]) + 0.5 * ((y[pos] - mu[pos]) / sd[pos]) ** 2).sum() - log_ndtr(-mu[~pos] / sd[~pos]).sum()

    best = minimize_scalar(nll, bounds=(0, 200), method="bounded")
    s["shot"] = float(best.x)
    print(f"shot noise: variance grows by {s['shot']:.1f} counts per count of signal, "
          f"log likelihood up {nll(0.0) - best.fun:.0f} over a flat floor")

    which = np.digitize(mu, EDGES) - 1
    law = []
    for g in range(len(EDGES) - 1):
        m = which == g
        (m1, sd), (_, flat) = [M.clipped(mu[m], np.sqrt(noise ** 2 + a * mu[m])) for a in (s["shot"], 0.0)]
        law.append([mu[m].mean(), ((y[m] - m1) ** 2).mean(), (sd ** 2).mean(), (flat ** 2).mean()])
    law = np.array(law)

    np.savez_compressed("capture/person_tracking.npz", hists=np.rint(hists * mask).astype(np.int16), wall=w.astype(np.float32),
                        track=track.astype(np.float32), mask=mask)
    json.dump({**s, "frames": len(files), "live_zones": len(zones), "zone_floor": [round(v, 1) for v in floors],
               "quiet_bin_correlation": along, "share_of_bins_above_400": float((mu > 400).mean()),
               "peak_over_noise_at_1m": s["amp"] * 2.3548 / (s["fwhm"] * np.sqrt(2 * np.pi)) / noise,
               "variance_law": {"mean": law[:, 0].round(1).tolist(), "data": law[:, 1].round(0).tolist(),
                                "model": law[:, 2].round(0).tolist(), "floor_only": law[:, 3].round(0).tolist()}},
              open(os.path.join(args.out, "calibration.json"), "w"), indent=1)

    model = M.clipped(s["amp"] * M.signal(track, w, s), M.spread(s["amp"] * M.signal(track, w, s), s))[0]
    floor = noise / np.sqrt(2 * np.pi)
    off = np.arange(-12, 22)
    dist = np.linalg.norm(w - track[:, None], axis=2)
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.8), constrained_layout=True)
    mids, peaks, wants = [], [], []
    for lo, hi in zip((0.55, 0.75, 0.95, 1.15, 1.4), (0.75, 0.95, 1.15, 1.4, 1.8)):
        rows = [[np.interp(arrival[t, j] + off, np.arange(FIRST, LAST), np.where(mask[j], v[t, j] / gain[j], np.nan), np.nan, np.nan)
                 for v in (hists, model)] for t, j in zip(*np.nonzero((dist >= lo) & (dist < hi) & live))]
        rows = np.array(rows)
        n = np.isfinite(rows).sum(0)
        got, want = np.where(n > 20, np.nansum(rows, 0) / np.maximum(n, 1), np.nan)
        line, = ax[0, 0].plot(off, got, label=f"{lo:.2f} to {hi:.2f} m")
        ax[0, 0].plot(off, want, color=line.get_color(), ls="--", lw=1)
        mids.append((lo + hi) / 2)
        peaks.append(np.nanmax(got) - floor)
        wants.append(np.nanmax(want) - floor)
    ax[0, 0].set_xlabel("bins after the arrival predicted from their track")
    ax[0, 0].set_ylabel("mean counts, divided by the zone's gain")
    ax[0, 0].set_title("solid: their frames, dashed: my model", fontsize=10)
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].loglog(mids, peaks, "o-", label="their frames")
    ax[0, 1].loglog(mids, wants, "s--", label="my model")
    ax[0, 1].set_xlabel("distance from wall point to person, m")
    ax[0, 1].set_ylabel("peak counts above the noise floor")
    ax[0, 1].legend()
    grid = np.where(live, gain, np.nan).reshape(4, 4)
    im = ax[1, 0].imshow(grid, cmap="viridis", vmin=0.4, vmax=1.5)
    for (r, c), v in np.ndenumerate(grid):
        ax[1, 0].text(c, r, "dead" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", color="w" if np.isnan(v) or v < 1.1 else "k")
    ax[1, 0].set_facecolor("0.35")
    ax[1, 0].set_xticks(range(4), [f"{v:.2f}" for v in w[:4, 0]])
    ax[1, 0].set_yticks(range(4), [f"{v:.2f}" for v in w[::4, 1]])
    ax[1, 0].set_xlabel("zone position along the wall, m")
    ax[1, 0].set_ylabel("height, m")
    ax[1, 0].set_title("brightness of each zone against the model", fontsize=10)
    fig.colorbar(im, ax=ax[1, 0], shrink=0.8)
    ax[1, 1].plot(law[:, 0], law[:, 1], "o", label="their frames")
    ax[1, 1].plot(law[:, 0], law[:, 2], "-", label=f"floor plus {s['shot']:.0f} counts per count of signal")
    ax[1, 1].plot(law[:, 0], law[:, 3], "--", label="floor only")
    ax[1, 1].set_xlabel("signal the model expects in a bin, counts")
    ax[1, 1].set_ylabel("variance of the bin around the fit")
    ax[1, 1].legend(fontsize=8)
    fig.savefig(os.path.join(args.out, "calibration.png"), dpi=130, bbox_inches="tight")
    print("wrote", os.path.join(args.out, "calibration.json"))


if __name__ == "__main__":
    main()
