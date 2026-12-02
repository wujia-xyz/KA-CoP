"""Streaming scoring of per-frame prediction dumps (used by stream.py score).
At each GT frame g the newest output with t_out <= g*DT is used (so every method is scored >= 200 ms after capture at 5 Hz),
propagated from its capture time to g*DT in world coordinates and expressed in the ego frame at g:
  own  - the method's own per-box velocity (KA-CoP, token merge);
  none - ego-motion compensation only.
"""
import pickle, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kacop import paths
paths.setup()
import numpy as np, torch
from opencood.utils import eval_utils, box_utils

DT = 0.2


def frame_meta(split):
    from kacop import paths  # KACOP_DATA=opv2v -> converted OPV2V infos (val = validate)
    infos = pickle.load(open(paths.infos_pkl(split), "rb"))
    meta = []
    for i, inf in enumerate(infos):
        m = re.search(r"scene_(\d+)_(\d+)\.pcd", inf["lidar_path_1"].replace("\\", "/"))
        meta.append({"i": i, "scene": int(m.group(1)), "ts": int(m.group(2)), "n": int(inf["agent_num"]),
                     "T": np.asarray(inf["lidar_pose_1"], np.float64)})
    scenes = {}
    for m in meta:
        scenes.setdefault(m["scene"], []).append(m)
    for s in scenes.values():
        s.sort(key=lambda m: m["ts"])
    return meta, scenes


def to_corners(d):
    if "pred" in d:  # kacop_eval dump: corners (N,8,3)
        c = d["pred"]; s = d["score"]
        return (np.zeros((0, 8, 3)) if c is None else np.asarray(c, np.float64)), (np.zeros(0) if s is None else np.asarray(s)), None
    b = np.asarray(d["boxes"], np.float32).reshape(-1, 7)
    c = box_utils.boxes_to_corners_3d(b, order="hwl") if len(b) else np.zeros((0, 8, 3))
    return np.asarray(c, np.float64), np.asarray(d["score"]), np.asarray(d["vel"], np.float64).reshape(-1, 2)


def evaluate(method, dump, scenes, gt, t_out, eval_range):
    """AP@0.5 / AP@0.7 of one prediction dump {frame: {"boxes", "score", "vel"}} under a schedule t_out {scene: [t_out per frame]};
    boxes are cropped to eval_range (ego frame, the dataset's GT range) after propagation."""
    assert method["extrap"] in ("own", "none"), method["extrap"]
    rs = {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.5, 0.7)}
    lags = []
    for sc, frames in scenes.items():
        preds = []
        for f, fr in enumerate(frames):
            c, s, v = to_corners(dump[fr["i"]])
            T = fr["T"]
            cw = c @ T[:3, :3].T + T[:3, 3] if len(c) else c
            vw = (v @ T[:2, :2].T) if v is not None and len(v) else None
            preds.append((t_out[sc][f], cw, s, vw))
        for g in range(1, len(frames)):
            avail = [f for f in range(g + 1) if preds[f][0] <= g * DT + 1e-9]
            gtc = gt[frames[g]["i"]]["gt"]
            gtc = torch.as_tensor(np.asarray(gtc)) if gtc is not None else torch.zeros((0, 8, 3))
            if not avail:
                for th in rs:
                    eval_utils.caluclate_tp_fp(None, None, gtc, rs, th)
                continue
            f = max(avail); _, cw, s, vw = preds[f]
            lag = (g - f) * DT; lags.append(lag)
            if len(cw):
                w = vw if method["extrap"] == "own" and vw is not None else np.zeros((len(cw), 2))
                cw2 = cw.copy(); cw2[:, :, :2] += w[:, None, :] * lag
                Tg = frames[g]["T"]; Ri = Tg[:3, :3].T
                ce = (cw2 - Tg[:3, 3]) @ Ri.T
                ctr = ce.mean(1)
                xr, yr = eval_range
                keep = (np.abs(ctr[:, 0]) <= xr) & (np.abs(ctr[:, 1]) <= yr)
                ce, ss = ce[keep], s[keep]
            else:
                ce, ss = cw, s
            for th in rs:
                eval_utils.caluclate_tp_fp(torch.as_tensor(ce).float() if len(ce) else None,
                                           torch.as_tensor(ss).float() if len(ce) else None, gtc, rs, th)
    return {"AP50": eval_utils.calculate_ap(rs, 0.5)[0] * 100, "AP70": eval_utils.calculate_ap(rs, 0.7)[0] * 100,
            "lag_mean_ms": float(np.mean(lags) * 1000)}
