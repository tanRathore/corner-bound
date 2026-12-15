import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import estimate as E
import model as M

OFFSETS = torch.arange(-10, 18)
LO, HI = np.array([-2.0, -0.8, 0.2]), np.array([0.8, 0.8, 3.0])
NEAR_LO, NEAR_HI = np.array([-1.8, -0.4, 0.35]), np.array([0.3, 0.5, 1.6])


class Net(nn.Module):
    def __init__(self, zones=16, width=96, code=48):
        super().__init__()
        self.zone = nn.Embedding(zones, 8)
        self.look = nn.Sequential(nn.Linear(2 * len(OFFSETS) + 9, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                  nn.Linear(width, code))
        self.judge = nn.Sequential(nn.Linear(code, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, y, valid, r, first):
        at = (r / M.RHO - first).unsqueeze(-1) + OFFSETS
        low = at.floor()
        part = at - low
        low = low.long()
        bins = y.shape[-1]

        def pick(v, i):
            inside = (i >= 0) & (i < bins)
            v = v.unsqueeze(-3).expand(*i.shape[:-1], bins)
            return torch.gather(v, -1, i.clamp(0, bins - 1)) * inside

        seen = (1 - part) * pick(valid, low) + part * pick(valid, low + 1)
        cut = (1 - part) * pick(y * valid, low) + part * pick(y * valid, low + 1)
        zone = self.zone.weight.expand(*r.shape, 8)
        code = self.look(torch.cat([cut, seen, r.log().unsqueeze(-1), zone], -1))
        live = (valid.sum(-1) > 0).float().unsqueeze(-2).unsqueeze(-1)
        return self.judge((code * live).sum(-2)).squeeze(-1)


def score(net, cand, y, w, mask, s):
    with torch.no_grad():
        r = torch.from_numpy(np.linalg.norm(w - cand[:, None], axis=2)).float()
        out = net(torch.from_numpy(y / s["noise"]).float(), torch.from_numpy(mask).float(), r, s["first"])
    return out.numpy().astype(float)


def world(rng, s, size, zones, loose):
    j = lambda *shape: np.exp(loose * rng.standard_normal(shape))
    sensor = {**s, "gain": 1.0, "fwhm": s["fwhm"] * j(size, 1, 1), "delay": s["delay"] + 4 * loose * rng.standard_normal((size, 1, 1)),
              "falloff": s["falloff"] + loose * rng.standard_normal((size, 1, 1)), "noise": s["noise"] * j(size, zones, 1) ** 0.5,
              "shot": s["shot"] * j(size, 1, 1)}
    return sensor, np.asarray(s["gain"]) * j(size, zones), 3 * loose * rng.random((size, 1, 1))


def batch(rng, w, mask, s, size, cands, loose=0.0):
    near = rng.random((size, 1)) < 0.7
    centre = np.where(near, rng.uniform(NEAR_LO, NEAR_HI, (size, 3)), rng.uniform(LO, HI, (size, 3)))
    scale = np.exp(rng.uniform(np.log(0.01), np.log(0.5), (size, 1, 1)))
    cand = centre[:, None] + scale * rng.standard_normal((size, cands, 3))
    wide = rng.random(size) < 0.25
    cand[wide] = rng.uniform(LO, HI, (int(wide.sum()), cands, 3))
    cand = np.clip(cand, LO, HI)
    bright = np.maximum(1 + E.SPREAD * rng.standard_normal((size, 1, 1)), 0.2)
    sensor, gain, mix = world(rng, s, size, len(w), loose) if loose else (s, 1.0, 0.0)
    mean = bright * s["amp"] * M.signal(cand[:, 0], w, sensor) * np.reshape(gain, (-1, len(w), 1) if loose else (1, 1, 1))
    keep = np.where(rng.random((size, 1)) < 0.5, 1.0, rng.random((size, len(w))) < 0.5)
    valid = mask[None] * keep[:, :, None]
    y = np.maximum(M.draw(mean, sensor, rng, mix), 0) * valid
    r = np.linalg.norm(w[None, None] - cand[:, :, None], axis=3)
    return [torch.from_numpy(v).float() for v in (y / s["noise"], valid, r)], cand, y, valid


def check(net, rng, w, mask, s, args, loose):
    target = torch.zeros(args.size, dtype=torch.long)
    mine, exact = [], []
    for _ in range(args.check):
        (y, valid, r), cand, raw, kept = batch(rng, w, mask, s, args.size, args.cands, loose)
        with torch.no_grad():
            mine.append(F.cross_entropy(net(y, valid, r, s["first"]), target, reduction="none").numpy())
        logp = torch.tensor(np.stack([E.likelihood(c, v, w, m, s) for c, v, m in zip(cand, raw, kept)]))
        exact.append(F.cross_entropy(logp, target, reduction="none").numpy())
    mine, exact = np.concatenate(mine), np.concatenate(exact)
    gap = mine - exact
    return {"frames": len(gap), "network": float(mine.mean()), "likelihood": float(exact.mean()), "chance": float(np.log(args.cands)),
            "gap": float(gap.mean()), "gap_se": float(gap.std() / np.sqrt(len(gap)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--size", type=int, default=48)
    ap.add_argument("--cands", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--check", type=int, default=20)
    ap.add_argument("--loose", type=float, default=0.0)
    ap.add_argument("--out", default="weights/score.pt")
    args = ap.parse_args()

    s = json.load(open("results/calibration.json"))
    cap = np.load("capture/person_tracking.npz")
    w, mask = cap["wall"].astype(float), cap["mask"].astype(float)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    net = Net(len(w))
    print("parameters", sum(p.numel() for p in net.parameters()))
    if not args.steps:
        res = {}
        for path in sorted(glob.glob("weights/*.pt")):
            net.load_state_dict(torch.load(path))
            net.eval()
            name = os.path.basename(path)[:-3]
            res[name] = {kind: check(net, np.random.default_rng(1), w, mask, s, args, loose)
                         for kind, loose in (("calibrated", 0.0), ("loose", args.loose))}
            for kind, v in res[name].items():
                print(f"{name} on the {kind} sensor: network {v['network']:.3f}, likelihood {v['likelihood']:.3f}", flush=True)
        json.dump({"loose": args.loose, "scores": res}, open("results/worlds.json", "w"), indent=1)
        return

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    target = torch.zeros(args.size, dtype=torch.long)
    seen, start = [], time.time()
    for step in range(1, args.steps + 1):
        (y, valid, r), _, _, _ = batch(rng, w, mask, s, args.size, args.cands, args.loose)
        loss = F.cross_entropy(net(y, valid, r, s["first"]), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        seen.append(loss.item())
        if step % 250 == 0:
            print(f"step {step} loss {np.mean(seen[-250:]):.3f} {time.time() - start:.0f}s", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(net.state_dict(), args.out)
    print("saved", args.out)

    net.eval()
    out = {"parameters": sum(p.numel() for p in net.parameters()), "steps": args.steps, "candidates": args.cands, "loose": args.loose,
           **check(net, rng, w, mask, s, args, args.loose), "seconds": time.time() - start}
    print(f"cross entropy on {out['frames']} fresh frames: network {out['network']:.3f}, likelihood {out['likelihood']:.3f}, chance {out['chance']:.3f}")
    json.dump(out, open(os.path.join("results", os.path.basename(args.out)[:-3] + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()
