"""Calibrate M1 Laplace scales into Gaussian stds. Fit on train detections, check on val.
Position: one temperature tau_p (std = tau_p * sqrt(2) * b, per axis). Velocity: one temperature per predicted-speed bucket.
tau = 68th percentile of |e| / (sqrt(2) b) over matched detections (nearest GT within 2 m; velocity on GT with vmask).
Coverage check on val: fraction of |e| / std within 1 and 2 (target 68 / 95 +- 5).
python tools/calib.py --run RUN   -> RUN/eval/calib.json
"""
import argparse, json, pickle
from pathlib import Path
import numpy as np

VB = [0, 0.5, 3, 6, 10, 1e9]  # predicted-speed buckets (m/s)


def residuals(dets):
    ep, bp, ev, bv, sp = [], [], [], [], []
    for r in dets.values():
        if not len(r["boxes"]) or not len(r["gt_boxes"]):
            continue
        d = np.linalg.norm(r["boxes"][:, None, :2] - r["gt_boxes"][None, :, :2], axis=2)
        for i in range(len(r["boxes"])):
            j = int(np.argmin(d[i]))
            if d[i, j] >= 2.0:
                continue
            ep.append(r["boxes"][i, :2] - r["gt_boxes"][j, :2]); bp.append(r["unc"][i, :2])
            if r["gt_vmask"][j]:
                ev.append(r["vel"][i] - r["gt_vel"][j]); bv.append(r["unc"][i, 3:5]); sp.append(np.linalg.norm(r["vel"][i]))
    return [np.asarray(x, np.float64) for x in (ep, bp, ev, bv, sp)]


def bucket(s):
    return np.clip(np.searchsorted(VB, s, side="right") - 1, 0, len(VB) - 2)


def fit(dets):
    ep, bp, ev, bv, sp = residuals(dets)
    zp = np.abs(ep) / (np.sqrt(2) * np.maximum(bp, 1e-4))
    tau_p = float(np.quantile(zp, 0.6827))
    zv = np.abs(ev) / (np.sqrt(2) * np.maximum(bv, 1e-4))
    bk = bucket(sp)
    tau_v = [float(np.quantile(zv[bk == k], 0.6827)) if (bk == k).sum() > 50 else 1.0 for k in range(len(VB) - 1)]
    return {"tau_p": tau_p, "tau_v": tau_v, "v_buckets": VB[:-1]}


def coverage(dets, c):
    ep, bp, ev, bv, sp = residuals(dets)
    sdp = c["tau_p"] * np.sqrt(2) * np.maximum(bp, 1e-4)
    tv = np.asarray(c["tau_v"])[bucket(sp)][:, None]
    sdv = tv * np.sqrt(2) * np.maximum(bv, 1e-4)
    zp, zv = np.abs(ep) / sdp, np.abs(ev) / sdv
    out = {"pos": {"1sigma": round(float((zp <= 1).mean() * 100), 1), "2sigma": round(float((zp <= 2).mean() * 100), 1)},
           "vel": {"1sigma": round(float((zv <= 1).mean() * 100), 1), "2sigma": round(float((zv <= 2).mean() * 100), 1)}}
    bk = bucket(sp)
    out["vel_by_bucket"] = {f"{VB[k]}-{VB[k + 1] if VB[k + 1] < 1e8 else 'inf'}": [round(float((zv[bk == k] <= 1).mean() * 100), 1),
                            round(float((zv[bk == k] <= 2).mean() * 100), 1), int((bk == k).sum())] for k in range(len(VB) - 1)}
    return out


def calibrated_vars(r, c):
    """per-detection isotropic position var and velocity var (Gaussian) for tracker use."""
    u = r["unc"].astype(np.float64)
    vp = (c["tau_p"] ** 2) * 2 * 0.5 * (u[:, 0] ** 2 + u[:, 1] ** 2)
    tv = np.asarray(c["tau_v"])[bucket(np.linalg.norm(r["vel"], axis=1))]
    vv = (tv ** 2) * 2 * 0.5 * (u[:, 3] ** 2 + u[:, 4] ** 2)
    return vp, vv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    ev = Path(a.run) / "eval"
    c = fit(pickle.load(open(ev / "dets_train.pkl", "rb")))
    raw = {"tau_p": 1.0, "tau_v": [1.0] * (len(VB) - 1)}
    va = pickle.load(open(ev / "dets_val.pkl", "rb"))
    c["val_coverage"] = coverage(va, c)
    c["val_coverage_uncalibrated"] = coverage(va, raw)
    (ev / "calib.json").write_text(json.dumps(c, indent=2))
    print(json.dumps(c, indent=1))


if __name__ == "__main__":
    main()
