import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

import estimate as E
import model as M

TYPES = {".html": "text/html", ".json": "application/json", ".png": "image/png"}
XS, ZS = np.linspace(-2.0, 0.8, 71), np.linspace(0.4, 2.0, 41)
C = {"cache": {}, "replay": {}}


def scene(q):
    n = float(q["frames"])
    s = dict(C["s"], amp=C["s"]["amp"] * float(q["gain"]), fwhm=float(q["fwhm"]), noise=C["s"]["noise"] / np.sqrt(n),
             shot=C["s"]["shot"] / n)
    return s, C["mid"] + float(q["scale"]) * (C["wall"] - C["mid"])


def ellipse(cov):
    val, vec = np.linalg.eigh(cov[[0, 2]][:, [0, 2]])
    return {"a": float(np.sqrt(5.991 * val[1])), "b": float(np.sqrt(5.991 * val[0])),
            "angle": float(np.arctan2(vec[1, 1], vec[0, 1]))}


def area(q):
    s, w = scene(q)
    grid = np.stack(np.meshgrid(XS, [C["mid"][1]], ZS, indexing="ij"), -1).reshape(-1, 3)
    total = np.sqrt(np.trace(M.bound(grid, [w], s, C["mask"]), axis1=1, axis2=2)).reshape(len(XS), len(ZS)).T
    return {"cm": np.round(np.minimum(100 * total, 999), 1).tolist(), "x": [XS[0], XS[-1]], "z": [ZS[0], ZS[-1]],
            "wall": w[C["mask"].any(1), 0].round(3).tolist()}


def look(q):
    s, w = scene(q)
    p = np.array([float(q["x"]), C["mid"][1], float(q["z"])])
    cov = M.bound(p, [w], s, C["mask"])
    mean = s["amp"] * M.signal(p, w, s) * C["mask"]
    rng = np.random.default_rng(int(q["seed"]))
    shots = M.draw(np.broadcast_to(mean, (max(int(q["shots"]), 1),) + mean.shape), s, rng) * C["mask"]
    key = (q["scale"], q["fwhm"])
    if key not in C["cache"]:
        C["cache"] = {key: E.lookup(w, s, C["mask"], 0.1)}
    est = [E.locate(y, C["cache"][key], w, s, C["mask"]) for y in shots[:int(q["shots"])]]
    return {"bound_cm": (100 * M.sigma(cov)).round(2).tolist(), "ellipse": ellipse(cov), "hist": shots[0].round(0).tolist(),
            "mean": mean.round(1).tolist(), "estimates": [[round(e[0], 3), round(e[2], 3)] for e in est]}


def replay(kind):
    s, w, mask = C["s"], C["wall"], C["mask"]
    z = np.load("results/tracks.npz")
    hist = z["sim_frames"] if kind == "sim" else C["hists"]
    cloud = {k: z[f"{kind}_{k}"] for k in ("theirs", "likelihood", "learned")}
    best = cloud["likelihood"].mean(1) / 1000
    mean = s["amp"] * M.signal(best, w, s)
    val, vec = np.linalg.eigh(M.bound(best, [w], s, mask))
    axes = np.swapaxes(vec * np.sqrt(7.815 * val)[:, None, :], 1, 2)
    return {"hist": np.rint(hist).astype(int).tolist(), "mean": np.rint(M.clipped(mean, M.spread(mean, s))[0] * mask).astype(int).tolist(),
            "cloud": {k: v.reshape(len(v), -1).tolist() for k, v in cloud.items()},
            "truth": z["sim_path"].round(3).tolist() if kind == "sim" else None,
            "bound": np.rint(1000 * np.clip(axes, -2, 2)).astype(int).tolist(), "wall": w.round(3).tolist(), "live": mask.any(1).tolist(),
            "sensor": [0, 0, 0.82], "occluder": {"x": -0.3, "z": [0.65, 1.6]}}


ROUTES = {"/map": area, "/look": look}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/setup":
            self.reply(json.dumps(C["setup"]).encode(), "application/json")
            return
        if self.path in ("/replay/real", "/replay/sim"):
            kind = self.path.rsplit("/", 1)[1]
            if kind not in C["replay"]:
                C["replay"][kind] = json.dumps(replay(kind)).encode()
            self.reply(C["replay"][kind], "application/json")
            return
        rel = "static/index.html" if self.path == "/" else self.path.lstrip("/").split("?")[0]
        path = os.path.realpath(rel)
        inside = any(path.startswith(os.path.realpath(d) + os.sep) for d in ("static", "results"))
        if not inside or not os.path.isfile(path):
            self.send_error(404)
            return
        self.reply(open(path, "rb").read(), TYPES.get(os.path.splitext(path)[1], "application/octet-stream"))

    def do_POST(self):
        if self.path not in ROUTES:
            self.send_error(404)
            return
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply(json.dumps(ROUTES[self.path](q)).encode(), "application/json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    cap = np.load("capture/person_tracking.npz")
    C["s"] = json.load(open("results/calibration.json"))
    C["wall"], C["mask"] = cap["wall"].astype(float), cap["mask"].astype(float)
    C["hists"] = cap["hists"].astype(float)
    C["mid"] = C["wall"][C["mask"].any(1)].mean(0)
    C["setup"] = {"fwhm": round(C["s"]["fwhm"], 1), "live": C["mask"].any(1).tolist()}
    print(f"open http://localhost:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
