import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Ellipse

import estimate as E
import model as M

AXES = ("along the wall", "height", "depth")


def cm(x):
    return np.round(100 * np.asarray(x), 2).tolist()


def scatter(est, half=3):
    out = np.full(est.shape, np.nan)
    for i in range(half, len(est) - half):
        j = np.r_[i - half:i, i + 1:i + half + 1]
        for a in range(est.shape[1]):
            out[i, a] = est[i, a] - np.polyval(np.polyfit(j - i, est[j, a], 2), 0)
    return out


def spread(x):
    return 1.4826 * np.nanmedian(np.abs(x), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    s = json.load(open(os.path.join(args.out, "calibration.json")))
    cap = np.load("capture/person_tracking.npz")
    w, mask = cap["wall"].astype(float), cap["mask"].astype(float)
    hists, track = cap["hists"].astype(float), cap["track"].astype(float)
    mid = w[mask.any(1)].mean(0)
    rng = np.random.default_rng(0)
    look = E.lookup(w, s, mask)
    res = {"patch_centre_m": mid.round(3).tolist(), "patch_size_m": np.ptp(w[mask.any(1)], 0)[:2].round(3).tolist()}

    depth = np.round(np.arange(0.5, 1.61, 0.1), 2)
    line = np.stack([np.full(len(depth), mid[0]), np.full(len(depth), mid[1]), depth], 1)
    floor = M.sigma(M.bound(line, [w], s, mask))
    rmse, bias = [], []
    for p in line:
        mean = s["amp"] * M.signal(p, w, s)
        err = np.array([E.locate(M.draw(mean, s, rng), look, w, s, mask)[:3] - p for _ in range(args.trials)])
        rmse.append(np.sqrt((err ** 2).mean(0)))
        bias.append(err.mean(0))
        print(f"depth {p[2]:.1f} m bound {cm(M.sigma(M.bound(p, [w], s, mask)))} cm, estimator rmse {cm(rmse[-1])} cm", flush=True)
    res["straight_out"] = {"depth_m": depth.tolist(), "bound_cm": cm(floor), "estimator_rmse_cm": cm(rmse),
                           "estimator_bias_cm": cm(bias), "trials": args.trials}

    print("locating the person in", len(hists), "released frames")
    real = np.array([E.locate(h, look, w, s, mask, clip=True) for h in hists])
    wobble = scatter(real[:, :3])
    floor_t = M.sigma(M.bound(track, [w], s, mask))
    worlds = {"full": s, "no_shot_noise": dict(s, shot=0.0), "equal_zones": dict(s, gain=1.0),
              "neither": dict(s, shot=0.0, gain=1.0)}
    sims = {}
    for name, t in worlds.items():
        grid = look if name == "full" else E.lookup(w, t, mask)
        mean = t["amp"] * M.signal(track, w, t)
        est = [np.array([E.locate(np.maximum(M.draw(m, t, rng), 0), grid, w, t, mask, clip=True) for m in mean])
               for _ in range(args.repeats)]
        sims[name] = (np.concatenate([scatter(e[:, :3]) for e in est]), np.concatenate([e[:, :3] - track for e in est]))
        print("simulated", name, flush=True)
    bands = []
    for lo, hi in ((0.5, 0.7), (0.7, 0.9), (0.9, 1.1), (1.1, 1.3)):
        m = (track[:, 2] >= lo) & (track[:, 2] < hi)
        many = np.tile(m, args.repeats)
        bands.append({"depth_m": [lo, hi], "frames": int(m.sum()), "bound_cm": cm(np.median(floor_t[m], 0)),
                      "simulated_error_cm": cm(spread(sims["full"][1][many])),
                      "simulated_scatter_cm": {k: cm(spread(v[0][many])) for k, v in sims.items()},
                      "real_scatter_cm": cm(spread(wobble[m])), "their_track_scatter_cm": cm(spread(scatter(track)[m]))})
        print(f"depth {lo} to {hi} m: bound {bands[-1]['bound_cm']}, simulated scatter {bands[-1]['simulated_scatter_cm']['full']}, "
              f"real scatter {bands[-1]['real_scatter_cm']} cm", flush=True)
    res["released_frames"] = {"frames": len(hists), "bands": bands,
                              "median_gap_to_their_track_cm": cm(np.median(np.abs(real[:, :3] - track), 0)),
                              "median_fitted_amp": float(np.median(real[:, 3]))}

    p0 = np.array([mid[0], mid[1], 1.0])
    full = dict(s, last=s["first"] + 40, gain=1.0)
    ones = np.ones((16, 40))
    square = M.wall(0.75, 4, mid[0]) + [0, mid[1], 0]
    base = M.sigma(M.bound(p0, [square], full, ones))
    res["reference"] = {"position_m": p0.round(3).tolist(), "their_wall_bound_cm": cm(M.sigma(M.bound(p0, [w], s, mask))),
                        "one_gain_flat_noise_cm": cm(M.sigma(M.bound(p0, [w], dict(s, shot=0.0, gain=1.0), mask))),
                        "square_patch_bound_cm": cm(base)}
    widths = [2, 3, 4, 6, 8, s["fwhm"], 14]
    res["pulse_width"] = {"fwhm_bins": widths, "bound_cm": cm([M.sigma(M.bound(p0, [square], dict(full, fwhm=f), ones)) for f in widths])}
    res["bin_width"] = {"merge": [1, 2, 4, 8], "fwhm_bins": [s["fwhm"], 3.0],
                        "bound_cm": cm([[M.sigma(M.bound(p0, [square], dict(full, fwhm=f), ones, merge=k)) for k in (1, 2, 4, 8)]
                                        for f in (s["fwhm"], 3.0)])}
    sizes = [0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0]
    res["patch_width"] = {"width_m": sizes, "bound_cm": cm([M.sigma(M.bound(p0, [M.wall(v, 4, mid[0]) + [0, mid[1], 0]], full, ones))
                                                            for v in sizes])}
    res["zones"] = {"per_side": [2, 4, 8, 16],
                    "bound_cm": cm([M.sigma(M.bound(p0, [M.wall(0.75, n, mid[0]) + [0, mid[1], 0]],
                                                     dict(full, amp=s["amp"] * 16 / n ** 2, noise=s["noise"] * 4 / n),
                                                     np.ones((n * n, 40)))) for n in (2, 4, 8, 16)])}
    levels = [0.25, 0.5, 1, 2, 4, 8, 16]
    res["signal"] = {"times": levels, "bound_cm": cm([M.sigma(M.bound(p0, [square], dict(full, amp=s["amp"] * v), ones)) for v in levels]),
                     "no_shot_noise_cm": cm([M.sigma(M.bound(p0, [square], dict(full, amp=s["amp"] * v, shot=0.0), ones)) for v in levels])}
    sweeps = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    res["motion"] = {"frames": 8, "sweep_m": sweeps,
                     "bound_cm": cm([M.sigma(M.bound(p0, [square + [d, 0, 0] for d in np.linspace(-v / 2, v / 2, 8)], full, ones))
                                     for v in sweeps])}

    fig, ax = plt.subplots(2, 3, figsize=(12.5, 6.8), constrained_layout=True)
    ax = ax.ravel()
    for a, key, x, label in ((ax[0], "pulse_width", widths, "width of the return, bins (FWHM)"),
                             (ax[3], "patch_width", sizes, "width of the wall patch, m"),
                             (ax[5], "motion", sweeps, "sensor sweep over 8 frames, m")):
        for k, name in enumerate(AXES):
            a.plot(x, np.array(res[key]["bound_cm"])[:, k], "o-", label=name)
        a.set_xlabel(label)
        a.set_ylim(0)
    for row, f in zip(res["bin_width"]["bound_cm"], res["bin_width"]["fwhm_bins"]):
        ax[2].plot(range(4), np.array(row)[:, 0], "o-", label=f"return {f:.0f} bins wide, along the wall")
    ax[2].set_xticks(range(4), ["250", "500", "1000", "2000"])
    ax[2].set_xlabel("bin width, ps")
    ax[2].set_ylim(0)
    ax[2].legend(fontsize=8)
    ax[1].loglog(levels, np.array(res["signal"]["bound_cm"])[:, 0], "o-", label="along the wall")
    ax[1].loglog(levels, np.array(res["signal"]["no_shot_noise_cm"])[:, 0], "k--", lw=1, label="without shot noise")
    ax[1].set_xlabel("signal, times the fitted level")
    ax[1].legend(fontsize=8)
    ax[4].plot(range(4), np.array(res["zones"]["bound_cm"])[:, 0], "o-", label="along the wall")
    ax[4].set_xticks(range(4), ["2 x 2", "4 x 4", "8 x 8", "16 x 16"])
    ax[4].set_xlabel("zones on the same patch, same total light")
    ax[4].set_ylim(0)
    ax[4].legend(fontsize=8)
    ax[0].set_ylabel("best possible error, cm")
    ax[3].set_ylabel("best possible error, cm")
    ax[0].legend()
    fig.savefig(os.path.join(args.out, "levers.png"), dpi=130)
    plt.close(fig)

    xs, zs = np.linspace(-2.0, 0.8, 113), np.linspace(0.4, 2.0, 65)
    grid = np.stack(np.meshgrid(xs, [mid[1]], zs, indexing="ij"), -1).reshape(-1, 3)
    total = np.sqrt(np.trace(M.bound(grid, [w], s, mask), axis1=1, axis2=2)).reshape(len(xs), len(zs)).T
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    im = ax.pcolormesh(xs, zs, 100 * total, norm=LogNorm(1, 100), cmap="viridis_r", shading="auto")
    cs = ax.contour(xs, zs, 100 * total, [2, 5, 10, 20, 50], colors="k", linewidths=0.7)
    ax.clabel(cs, fmt="%g cm", fontsize=8)
    ax.plot(track[:, 0], track[:, 2], color="w", lw=0.8)
    for z in (0.6, 1.0, 1.4):
        c = M.bound([mid[0], mid[1], z], [w], s, mask)[[0, 2]][:, [0, 2]]
        val, vec = np.linalg.eigh(c)
        ax.add_patch(Ellipse((mid[0], z), *(2 * np.sqrt(5.991 * val)), angle=np.degrees(np.arctan2(vec[1, 0], vec[0, 0])),
                             fill=False, color="r", lw=1.4))
    ax.plot(w[mask.any(1), 0], np.full(int(mask.any(1).sum()), 0.41), "k|", ms=10)
    ax.set_xlabel("along the wall, m")
    ax.set_ylabel("distance from the wall, m")
    ax.set_aspect("equal")
    fig.colorbar(im, label="best possible 3D error from one frame, cm", shrink=0.8)
    fig.savefig(os.path.join(args.out, "map.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
    for k, name in enumerate(AXES):
        line, = ax[0].plot(depth, 100 * floor[:, k], label=name + ", bound")
        ax[0].plot(depth, 100 * np.array(rmse)[:, k], "o", color=line.get_color(), label=name + ", estimator")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("distance from the wall, m")
    ax[0].set_ylabel("error from one simulated frame, cm")
    ax[0].legend(fontsize=8)
    x = np.arange(len(bands))
    for k, (name, get) in enumerate((("simulated, one gain and flat noise", lambda b: b["simulated_scatter_cm"]["neither"]),
                                     ("simulated, zone gains and shot noise", lambda b: b["simulated_scatter_cm"]["full"]),
                                     ("their frames", lambda b: b["real_scatter_cm"]))):
        ax[1].bar(x + 0.27 * (k - 1), [get(b)[0] for b in bands], 0.27, label=name)
    ax[1].set_xticks(x, [f"{b['depth_m'][0]} to {b['depth_m'][1]} m" for b in bands])
    ax[1].set_xlabel("distance from the wall")
    ax[1].set_ylabel("frame to frame scatter along the wall, cm")
    ax[1].legend()
    fig.savefig(os.path.join(args.out, "estimator.png"), dpi=130)
    plt.close(fig)

    json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1)
    print("wrote", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()
