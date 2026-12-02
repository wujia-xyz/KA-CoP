"""Sender-side tracker on cached M1 detections (dets_{split}.pkl). Per agent, world frame (own pose), causal.

State [x, y, vx, vy] (cv) or [x, y, vx, vy, ax, ay] (ca); process noise = white acceleration (cv) / jerk (ca), intensity q.
Association: cost = min(|det - pred|, |det - v_det*DT - last|), gate = 1.0 + g * max(|v_track|, |v_det|), Hungarian.
Second pass on leftovers: |det - last| <= 5 m and displacement within 20 deg of the box axis (or < 1 m); a match resets
the track velocity to the two-point displacement. Measurements: position (var = 2 b^2 from the Laplace scales) and the
velocity-head output (var = 2 b^2 * r); velocity measurement rejected (position-only update) when its Mahalanobis
innovation > 3 and the track has >= 3 hits. New track: v = head output, var (2 m/s)^2, or (10 m/s)^2 when has_prev=False.
Tracks coast 2 frames. Every detection gets the state of the track it updated (tokens = updated tracks only).

python tools/tracker.py --run RUN [--split val] [--grid] [--calib] [--no_vrej] [--q 4 --r 1 --g 0.1] [--save | --save_only]
"""
import argparse, json, os, sys, pickle, re, itertools, time
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kacop import paths
paths.setup()
import numpy as np
from scipy.optimize import linear_sum_assignment
from kacop.m1 import build_tracks, DT

COS20 = np.cos(np.deg2rad(20.0))
BIG = 1e6
CALIB = None
_TID = itertools.count()
CAP = 5.0  # second-pass displacement cap per frame (m): 25 m/s x 0.2 s
VREJ = True  # 3-sigma velocity-measurement rejection; --no_vrej disables it
from calib import calibrated_vars


def model_mats(q, model):
    if model == "cv":
        F = np.eye(4); F[0, 2] = F[1, 3] = DT
        Gm = np.array([[0.5 * DT ** 2, 0], [0, 0.5 * DT ** 2], [DT, 0], [0, DT]])
    else:
        F = np.eye(6); F[0, 2] = F[1, 3] = DT; F[2, 4] = F[3, 5] = DT; F[0, 4] = F[1, 5] = 0.5 * DT ** 2
        Gm = np.array([[DT ** 3 / 6, 0], [0, DT ** 3 / 6], [0.5 * DT ** 2, 0], [0, 0.5 * DT ** 2], [DT, 0], [0, DT]])
    return F, Gm @ Gm.T * q


def track_sequence(seq, q, r, g, model="cv"):
    """seq: [(key, det)] for one (scene, agent) ordered by ts. Returns {key: dict(vel (N,2), pos (N,2), vstd (N,), hits (N,))}
    in the agent frame at that key."""
    F, Q = model_mats(q, model)
    n_s = F.shape[0]
    tracks = []
    out = {}
    prev_ts = None
    for key, d in seq:
        ts = key[1]
        steps = 1 if prev_ts is None else max(1, ts - prev_ts)
        prev_ts = ts
        pose = d["pose"]; R = pose[:2, :2]; t = pose[:2, 3]
        n = len(d["boxes"])
        pw = d["boxes"][:, :2].astype(np.float64) @ R.T + t if n else np.zeros((0, 2))
        vw = d["vel"].astype(np.float64) @ R.T if n else np.zeros((0, 2))
        yaw_w = d["boxes"][:, 6] + np.arctan2(R[1, 0], R[0, 0]) if n else np.zeros(0)
        u = d["unc"].astype(np.float64) if n else np.zeros((0, 5))
        if CALIB and n:
            vp_, vv_ = calibrated_vars(d, CALIB)
            rp = np.maximum(vp_, 0.01); rv = np.maximum(vv_, 0.04) * r
        else:
            rp = np.maximum(0.5 * (2 * u[:, 0] ** 2 + 2 * u[:, 1] ** 2), 0.01)
            rv = np.maximum(0.5 * (2 * u[:, 3] ** 2 + 2 * u[:, 4] ** 2), 0.04) * r
        for tr in tracks:
            tr["last"] = tr["x"][:2].copy()
            for _ in range(steps):
                tr["x"] = F @ tr["x"]; tr["P"] = F @ tr["P"] @ F.T + Q
        m = len(tracks)
        assign = -np.ones(n, int)
        if n and m:
            pred = np.array([tr["x"][:2] for tr in tracks]); last = np.array([tr["last"] for tr in tracks])
            tsp = np.array([np.linalg.norm(tr["x"][2:4]) for tr in tracks])
            c1 = np.linalg.norm(pw[:, None] - pred[None], axis=2)
            c2 = np.linalg.norm((pw - vw * DT * steps)[:, None] - last[None], axis=2)
            C = np.minimum(c1, c2)
            gate = 1.0 + g * np.maximum(tsp[None, :], np.linalg.norm(vw, axis=1)[:, None])
            Cg = np.where(C <= gate, C, BIG)
            ri, ci = linear_sum_assignment(Cg)
            for i, j in zip(ri, ci):
                if Cg[i, j] < BIG:
                    assign[i] = j
            # second pass: leftovers, position-only gate along the box axis
            used = set(assign[assign >= 0].tolist())
            ld = [i for i in range(n) if assign[i] < 0]; lt = [j for j in range(m) if j not in used]
            if ld and lt:
                C2 = np.full((len(ld), len(lt)), BIG)
                for a_, i in enumerate(ld):
                    ax = np.array([np.cos(yaw_w[i]), np.sin(yaw_w[i])])
                    for b_, j in enumerate(lt):
                        dsp = pw[i] - last[j]; dn = np.linalg.norm(dsp)
                        if dn <= CAP * steps and (dn < 1.0 or abs(dsp @ ax) / dn >= COS20):
                            C2[a_, b_] = dn
                r2, c2_ = linear_sum_assignment(C2)
                for a_, b_ in zip(r2, c2_):
                    if C2[a_, b_] < BIG:
                        i, j = ld[a_], lt[b_]
                        assign[i] = j
                        tr = tracks[j]
                        tr["x"][2:4] = (pw[i] - last[j]) / (DT * steps)
                        if n_s == 6:
                            tr["x"][4:] = 0.0
                        tr["P"][2:, :] = 0; tr["P"][:, 2:] = 0
                        tr["P"][2, 2] = tr["P"][3, 3] = 2 * rp[i] / (DT * steps) ** 2 + 0.25
                        if n_s == 6:
                            tr["P"][4, 4] = tr["P"][5, 5] = 4.0
                        tr["P"][:2, :2] = np.diag([rp[i], rp[i]])
                        tr["reset"] = True
        res_v = np.zeros((n, 2)); res_p = np.zeros((n, 2)); res_s = np.zeros(n); res_h = np.zeros(n, int); res_id = np.zeros(n, int)
        new_tracks = []
        touched = set()
        for i in range(n):
            j = assign[i]
            if j < 0:
                x0 = np.zeros(n_s); x0[:2] = pw[i]; x0[2:4] = vw[i]
                v0 = 4.0 if d["has_prev"] else 100.0
                P0 = np.diag([rp[i], rp[i], v0, v0] + ([4.0, 4.0] if n_s == 6 else []))
                tr = {"x": x0, "P": P0, "hits": 1, "miss": 0, "tid": next(_TID)}
            else:
                tr = tracks[j]; touched.add(j)
                Hp = np.eye(n_s)[:2]; Hv = np.eye(n_s)[2:4]
                use_v = True
                if VREJ and tr["hits"] >= 3 and not tr.get("reset"):
                    Sv = Hv @ tr["P"] @ Hv.T + np.eye(2) * rv[i]
                    iv = vw[i] - Hv @ tr["x"]
                    if float(iv @ np.linalg.solve(Sv, iv)) > 9.0:
                        use_v = False
                if use_v:
                    H = np.vstack([Hp, Hv]); Rm = np.diag([rp[i], rp[i], rv[i], rv[i]]); z = np.r_[pw[i], vw[i]]
                else:
                    H = Hp; Rm = np.diag([rp[i], rp[i]]); z = pw[i]
                S = H @ tr["P"] @ H.T + Rm
                K = tr["P"] @ H.T @ np.linalg.inv(S)
                tr["x"] = tr["x"] + K @ (z - H @ tr["x"]); tr["P"] = (np.eye(n_s) - K @ H) @ tr["P"]
                tr["hits"] += 1; tr["miss"] = 0; tr.pop("reset", None)
            new_tracks.append(tr)
            res_v[i] = tr["x"][2:4] @ R; res_p[i] = (tr["x"][:2] - t) @ R
            res_s[i] = np.sqrt(0.5 * (tr["P"][2, 2] + tr["P"][3, 3])); res_h[i] = tr["hits"]; res_id[i] = tr["tid"]
            if n_s == 6:
                tr.setdefault("acc_out", None)
        acc = None
        for j, tr in enumerate(tracks):
            if j not in touched:
                tr["miss"] += 1
                if tr["miss"] <= 2:
                    new_tracks.append(tr)
        tracks = new_tracks
        o = {"vel": res_v.astype(np.float32), "pos": res_p.astype(np.float32), "vstd": res_s.astype(np.float32), "hits": res_h, "tid": res_id}
        if n_s == 6:
            o["acc"] = np.array([tr["x"][4:6] @ R for tr in new_tracks[:n]], np.float32).reshape(-1, 2)
        out[key] = o
    return out


def run_tracker(dets, q, r, g, model="cv"):
    seqs = {}
    for key in sorted(dets):
        seqs.setdefault((key[0], key[2]), []).append((key, dets[key]))
    out = {}
    for s in seqs.values():
        out.update(track_sequence(s, q, r, g, model))
    return out


# ------------------------------------------------------------------ evaluation
_G = {}


def _init(split, run, calib=False, vrej=True, cap=5.0):
    global CALIB, VREJ, CAP
    CAP = cap
    VREJ = vrej
    if calib:
        CALIB = json.load(open(Path(run) / "eval" / "calib.json"))
    dets = pickle.load(open(Path(run) / "eval" / f"dets_{split}.pkl", "rb"))
    from kacop import paths
    infos = pickle.load(open(paths.infos_pkl(split, opv2v=paths.run_opv2v(run)), "rb"))
    fk = [tuple(map(int, re.search(r"scene_(\d+)_(\d+)\.pcd", i["lidar_path_1"]).groups())) for i in infos]
    _G.update(dets=dets, tracks=build_tracks(infos, fk))


def vel_stats(dets, vel_of):
    errs, spd, lon = [], [], []
    for k, r in dets.items():
        if len(r["boxes"]) == 0:
            continue
        v = vel_of(k, r)
        for gi in range(len(r["gt_boxes"])):
            gv = r["gt_vel"][gi]; gs = np.linalg.norm(gv)
            if not r["gt_vmask"][gi] or gs < 0.5:
                continue
            dd = np.linalg.norm(r["boxes"][:, :2] - r["gt_boxes"][gi, :2], axis=1); j = int(np.argmin(dd))
            if dd[j] < 2.0:
                e = v[j] - gv
                errs.append(np.linalg.norm(e)); spd.append(gs); lon.append(float(e @ gv / gs))
    errs, spd, lon = map(np.array, (errs, spd, lon))
    b = [(0.5, 3), (3, 6), (6, 10), (10, 100)]
    return {"vel_err_mean": round(float(errs.mean()), 3), "vel_err_median": round(float(np.median(errs)), 3),
            "by_speed": {f"{lo}-{hi}": round(float(errs[(spd >= lo) & (spd < hi)].mean()), 3) for lo, hi in b},
            "lon_bias_gt10": round(float(lon[spd >= 10].mean()), 3), "frac_err_gt3": round(float((errs > 3).mean()), 4),
            "n": int(len(errs))}


def extrap_ap(dets, tracks, vel_of, pos_of=None, acc_of=None, horizons=(1, 2, 3)):
    from eval_m1 import ap_of
    res = {}
    for kk in horizons:
        pairs = []
        for (sc, ts, ag), r in dets.items():
            fut = tracks.get((sc, ts + kk))
            if fut is None:
                continue
            gb = []
            for gbox, oid in zip(r["gt_boxes"], r["gt_ids"]):
                if oid in fut:
                    qv = np.linalg.solve(r["pose"], np.r_[fut[oid], 1])[:3]; g2 = gbox.copy(); g2[:3] = qv; gb.append(g2)
            s = r["score"] > 0.2
            b = r["boxes"][s].copy()
            if len(b):
                key = (sc, ts, ag)
                if pos_of is not None:
                    b[:, :2] = pos_of(key, r)[s]
                dt = DT * kk
                disp = vel_of(key, r)[s] * dt
                if acc_of is not None:
                    disp = disp + 0.5 * acc_of(key, r)[s] * dt * dt
                b[:, :2] += disp
            pairs.append((b, r["score"][s], np.array(gb).reshape(-1, 7)))
        res[f"AP70_{kk * 200}ms"] = round(ap_of(pairs)["AP70"], 2)
    return res


def eval_combo(args):
    q, r, g, model, horizons, full = args
    dets, tracks = _G["dets"], _G["tracks"]
    tk = run_tracker(dets, q, r, g, model)
    vo = lambda k, rr: tk[k]["vel"]
    out = {"q": q, "r": r, "g": g, "model": model}
    out.update(extrap_ap(dets, tracks, vo, horizons=horizons))
    if full:
        out["pos_filtered"] = extrap_ap(dets, tracks, vo, pos_of=lambda k, rr: tk[k]["pos"], horizons=horizons)
        if model == "ca":
            out["ca_extrap"] = extrap_ap(dets, tracks, vo, acc_of=lambda k, rr: tk[k]["acc"], horizons=horizons)
        out["vel"] = vel_stats(dets, vo)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--q", type=float, default=4.0)
    ap.add_argument("--r", type=float, default=1.0)
    ap.add_argument("--g", type=float, default=0.1)
    ap.add_argument("--model", default="cv", choices=["cv", "ca"])
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--save", action="store_true", help="write tracked token cache dets_{split}_trk.pkl")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_vrej", action="store_true")
    ap.add_argument("--save_only", action="store_true")
    ap.add_argument("--cap", type=float, default=5.0)
    ap.add_argument("--calib", action="store_true", help="use RUN/eval/calib.json for measurement variances")
    a = ap.parse_args()
    run = Path(a.run)
    t0 = time.time()
    if a.save_only:  # write the tracked token cache only; no metrics
        _init(a.split, str(run), a.calib, not a.no_vrej, a.cap)
        dets = _G["dets"]
        tk = run_tracker(dets, a.q, a.r, a.g, a.model)
        for k, r in dets.items():
            r["vel_raw"] = r["vel"]; r["vel"] = tk[k]["vel"]; r["pos_trk"] = tk[k]["pos"]
            r["vstd_trk"] = tk[k]["vstd"]; r["hits"] = tk[k]["hits"]
        pickle.dump(dets, open(run / "eval" / f"dets_{a.split}_trk.pkl", "wb"))
        print(f"saved dets_{a.split}_trk.pkl {time.time() - t0:.0f}s")
        return
    res = {"run": str(run), "split": a.split}
    if a.grid:
        combos = [(q, r, g, a.model, (2,), False) for q, r, g in itertools.product([1, 4, 9, 16], [0.5, 1, 2, 4], [0.05, 0.1, 0.15])]
        with Pool(a.procs, initializer=_init, initargs=(a.split, str(run), a.calib, not a.no_vrej, a.cap)) as pool:
            grid = pool.map(eval_combo, combos)
        grid.sort(key=lambda x: -x["AP70_400ms"])
        res["grid"] = grid
        best = grid[0]; a.q, a.r, a.g = best["q"], best["r"], best["g"]
        print("grid top5", json.dumps(grid[:5]), f"{time.time() - t0:.0f}s", flush=True)
    _init(a.split, str(run), a.calib, not a.no_vrej, a.cap)
    res["cap"] = a.cap
    res["vrej"] = not a.no_vrej
    res["calib"] = a.calib
    res["best"] = eval_combo((a.q, a.r, a.g, a.model, (1, 2, 3), True))
    print("best", json.dumps(res["best"]), flush=True)
    name = f"tracker_{a.model}_{a.split}{('_' + a.tag) if a.tag else ''}.json"
    (run / "eval" / name).write_text(json.dumps(res, indent=2))
    if a.save:
        dets = _G["dets"]
        tk = run_tracker(dets, a.q, a.r, a.g, a.model)
        for k, r in dets.items():
            r["vel_raw"] = r["vel"]; r["vel"] = tk[k]["vel"]; r["pos_trk"] = tk[k]["pos"]
            r["vstd_trk"] = tk[k]["vstd"]; r["hits"] = tk[k]["hits"]
        pickle.dump(dets, open(run / "eval" / f"dets_{a.split}_trk.pkl", "wb"))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
