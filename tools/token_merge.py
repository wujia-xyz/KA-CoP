"""Token-merge control on the KA-CoP sender tokens (M1: detector, tracker, velocity, uncertainty) and the same ego detector
(ego M1 detections), on CPU. No network, no learned correction. Not a reproduction of DAIR-V2X's TCLF.

Per frame (eval ego = agent 1): the tokens of the fused collaborators (first max_cav agents, in comm range by current pose),
each at its own delay, transformed to the ego frame and extrapolated by their age with the KA-CoP run's constants
(M2v2Dataset.collaborator_tokens_v2), tokens outside the ego lidar range dropped (as M2v2Dataset.__getitem__), then
  merge      ego dets (score > 0.2) U tokens (raw score > 0.2), rotated NMS IoU 0.15         (= eval_m2v2.py 'merge')
  merge_pn   same, token score x p_n (p_fresh_aniso), filtered on the raw score > 0.2        (as eval_m2v2.py 'union')
  merge_pnf  same, filtered on score x p_n > 0.2
  ego_kd     ego dets (score > 0.2)                                                          (= eval_m2v2.py 'ego_only')
Velocities ride along (ego: its own; tokens: transformed by the dataset), so the outputs can be propagated with their own
velocity in the streaming replay. Constants are eval_m2v2.py's, not tuned.
Fixed delays (every collaborator at age k): OUT/<split>_d<k>_<variant>.pkl {frame: {"boxes" (N,7 hwl, ego frame), "score", "vel"}}
and OUT/token_merge_<split>.json (AP@0.5/0.7 per delay and variant, on the GT of eval_m2v2.py, gt_range crop).
The streaming replay (token_merge_stream.py) calls build_frame() with a per-car schedule.
[KACOP_DATA=opv2v] python tools/token_merge.py --run M2RUN --gt_dir DIR --out OUT [--split val] [--delays 0 1 2 3 4 5]
"""
import argparse, json, os, sys, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_m2v2 as E  # puts kacop and CoAlign on sys.path
import numpy as np, torch
from opencood.utils import eval_utils, box_utils
from kacop.m2v2 import M2v2Dataset, p_fresh_aniso
from train_m1 import load_hypes

VARIANTS = ("merge", "merge_pn", "merge_pnf", "ego_kd")
SCORE_THR, NMS_THR = 0.2, 0.15


def nms_keep(boxes, scores):
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    k = box_utils.nms_rotated(E.corners(boxes), torch.as_tensor(scores), NMS_THR)
    return np.asarray(k, np.int64).reshape(-1)


def setup(run, split):
    """Hypes, M1 run, sender tokens and calibration of a KA-CoP M2-v2 run (its model weights are not used)."""
    h = load_hypes(str(Path(run) / "config.yaml"), from_run=True, eval_split=split)
    m1 = Path(h["kacop_run"]["m1_run"])
    suf = h.get("kacop_m2v2", {}).get("token_suffix", "")
    tokens = pickle.load(open(m1 / "eval" / f"dets_{split}{suf}.pkl", "rb"))
    calib = json.load(open(m1 / "eval" / "calib.json")) if (m1 / "eval" / "calib.json").exists() else {}
    return h, m1, tokens, calib


def frame_tokens(ds, i, ego=1):
    """Collaborator tokens of frame i as M2v2Dataset.__getitem__ hands them to the model (range-masked, with p_fresh)."""
    agents_in, tk = ds.collaborator_tokens_v2(i, ego)
    if len(tk["boxes"]):
        kt = box_utils.mask_boxes_outside_range_numpy(tk["boxes"].copy(), ds.lidar_range, order="hwl", return_mask=True)[1]
        tk = {kx: vx[kt] for kx, vx in tk.items()}
    b = tk["boxes"]
    tk["p_fresh"] = p_fresh_aniso(b[:, 5], b[:, 4], tk["s_par"], tk["s_perp"]) if len(b) else np.zeros(0, np.float32)
    return agents_in, tk


def build_frame(tokens, scene, ts, tk):
    """The four variants for one frame from the ego KD tokens at (scene, ts) and the prepared collaborator tokens tk."""
    ego = tokens.get((scene, ts, 1))
    es = ego["score"] > SCORE_THR
    eb, esc = ego["boxes"][es].reshape(-1, 7), ego["score"][es]
    ev = np.asarray(ego["vel"])[es].reshape(-1, 2)
    rb, rs, rv, pf = tk["boxes"].reshape(-1, 7), tk["score"], np.asarray(tk["vel"]).reshape(-1, 2), tk["p_fresh"]
    out = {"ego_kd": (eb, esc, ev)}
    for name, sel, sc in (("merge", rs > SCORE_THR, rs), ("merge_pn", rs > SCORE_THR, rs * pf), ("merge_pnf", rs * pf > SCORE_THR, rs * pf)):
        B = np.concatenate([eb, rb[sel]]); S = np.concatenate([esc, sc[sel]]); V = np.concatenate([ev, rv[sel]])
        k = nms_keep(B, S)
        out[name] = (B[k], S[k], V[k])
    return {v: {"boxes": np.asarray(b, np.float32).reshape(-1, 7), "score": np.asarray(s, np.float32), "vel": np.asarray(w, np.float32).reshape(-1, 2)}
            for v, (b, s, w) in out.items()}


def load_gt(gt_dir, split, d):
    return pickle.load(open(Path(gt_dir) / f"gt_{split}_d{d}.pkl", "rb"))


def ap_of(preds, gt, gt_range):
    rs = {t: {"tp": [], "fp": [], "gt": 0, "score": []} for t in (0.5, 0.7)}
    for i in sorted(preds):
        g = gt[i]["gt"]
        gtc = torch.as_tensor(g) if g is not None else torch.zeros((0, 8, 3))
        pb, ps = preds[i]["boxes"], preds[i]["score"]
        if len(pb):
            keep = box_utils.mask_boxes_outside_range_numpy(pb.copy(), gt_range, order="hwl", return_mask=True)[1]
            pb, ps = pb[keep], ps[keep]
        for th in (0.5, 0.7):
            eval_utils.caluclate_tp_fp(E.corners(pb) if len(pb) else None, torch.as_tensor(ps) if len(pb) else None, gtc, rs, th)
    return {f"AP{int(th * 100)}": eval_utils.calculate_ap(rs, th)[0] * 100 for th in (0.5, 0.7)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="KA-CoP M2-v2 run (its sender tokens and constants)")
    ap.add_argument("--gt_dir", required=True, help="output dir of tools/dump_gt.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--delays", type=int, nargs="*", default=[0, 1, 2, 3, 4, 5])
    a = ap.parse_args()
    h, m1, tokens, calib = setup(a.run, a.split)
    outd = Path(a.out); outd.mkdir(parents=True, exist_ok=True)
    resp = outd / f"token_merge_{a.split}.json"
    res = json.loads(resp.read_text()) if resp.exists() else {}
    res["_meta"] = {"run": str(a.run), "m1": str(m1), "score_thr": SCORE_THR, "nms_thr": NMS_THR}
    for d in a.delays:
        t0 = time.time()
        ds = M2v2Dataset(h, tokens, train=False, delay=d, calib=calib)
        preds = {v: {} for v in VARIANTS}
        for i, ego in ds.pairs:
            if ego > ds.dataset_info_pkl[i]["agent_num"]:
                ego = 1
            scene, ts = ds.frame_key[i]
            _, tk = frame_tokens(ds, i, ego)
            fr = build_frame(tokens, scene, ts, tk)
            for v in VARIANTS:
                preds[v][i] = fr[v]
        gt = load_gt(a.gt_dir, a.split, d)
        r = {v: ap_of(preds[v], gt, h["postprocess"]["gt_range"]) for v in VARIANTS}
        for v in VARIANTS:
            pickle.dump(preds[v], open(outd / f"{a.split}_d{d}_{v}.pkl", "wb"))
        res[f"d{d}"] = r
        print(a.split, f"d{d}", json.dumps({v: round(r[v]["AP70"], 3) for v in VARIANTS}), f"{time.time() - t0:.0f}s", flush=True)
        resp.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
