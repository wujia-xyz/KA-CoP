"""Evaluation of M1 on val (agents: all; detection AP also reported for ego only).
python tools/eval_m1.py --run RUN [--ckpt FILE] [--split val] [--cache_only] [--horizons 1 2 3]
Outputs RUN/eval/g1_val.json and caches decoded detections to RUN/eval/dets_val.pkl.
Metrics
- det AP@0.5/0.7 at the capture time (score>0.2, as the OpenCOOD single baseline)
- velocity error (m/s) on matched moving GT (speed > 0.5 m/s, centre distance < 2 m)
- extrapolated AP@0.7: detections at t moved by k*0.2 s with {learned velocity, two-point difference, hold}, scored
  against GT at t+k expressed in the agent frame at t (objects visible at t).
"""
import argparse, json, os, sys, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kacop import paths
paths.setup()
import numpy as np, torch
from torch.utils.data import DataLoader
from opencood.utils import eval_utils, box_utils
from kacop.m1 import M1Dataset, KinematicPointPillar, decode, DT
from train_m1 import load_hypes, dev_by_name, to_dev


def corners(b):
    if len(b) == 0:
        return torch.zeros((0, 8, 3))
    return box_utils.boxes_to_corners_3d(torch.as_tensor(np.asarray(b), dtype=torch.float32), order="hwl")


def ap_of(pairs):
    rs = {t: {"tp": [], "fp": [], "gt": 0, "score": []} for t in (0.5, 0.7)}
    for pb, ps, gb in pairs:
        pc = corners(pb) if len(pb) else None
        gc = corners(gb)
        for t in (0.5, 0.7):
            eval_utils.caluclate_tp_fp(pc, torch.as_tensor(ps) if len(ps) else None, gc, rs, t)
    return {f"AP{int(t * 100)}": eval_utils.calculate_ap(rs, t)[0] * 100 for t in (0.5, 0.7)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--gpu", default="0", help="CUDA index or a substring of the device name")
    ap.add_argument("--split", default="val")
    ap.add_argument("--horizons", type=int, nargs="*", default=[1, 2, 3])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cache_only", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    h = load_hypes(str(run / "config.yaml"), from_run=True, eval_split=a.split)
    dev = dev_by_name(a.gpu); torch.cuda.set_device(dev)
    ck = a.ckpt or sorted(run.glob("net_epoch_bestval_at*.pth"))[-1].name
    model = KinematicPointPillar(h["model"]["args"])
    model.load_state_dict(torch.load(run / ck, map_location="cpu")); model.to(dev).eval()
    ds = M1Dataset(h, train=False, agents="all")
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=a.workers, collate_fn=M1Dataset.collate,
                    prefetch_factor=2 if a.workers else None)
    dets = {}
    t0 = time.time()
    with torch.no_grad():
        for bd in dl:
            meta, gtc, gtm, gtv, gtvm, gid = bd["meta"], bd["object_bbx_center"], bd["object_bbx_mask"], bd["object_vel"], bd["object_vel_mask"], bd["object_ids"]
            bd = to_dev(bd, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(bd)
            res = decode({k: v.float() for k, v in o.items()}, ds.anchor_box, h["postprocess"], score_thr=0.1)
            for b, r in enumerate(res):
                n = int(gtm[b].sum())
                m = meta[b]
                keep = box_utils.mask_boxes_outside_range_numpy(r["boxes"], h["postprocess"]["gt_range"], order="hwl",
                                                                return_mask=True)[1] if len(r["boxes"]) else np.zeros(0, bool)
                r = {k: v[keep] for k, v in r.items()}
                r.update({"gt_boxes": gtc[b, :n].numpy(), "gt_vel": gtv[b, :n].numpy(), "gt_vmask": gtvm[b, :n].numpy(),
                          "gt_ids": gid[b], "pose": m["pose"], "has_prev": m["has_prev"]})
                dets[(m["scene"], m["ts"], m["agent"])] = r
    print(f"inference {len(dets)} samples {time.time() - t0:.0f}s", flush=True)
    (run / "eval").mkdir(exist_ok=True)
    pickle.dump(dets, open(run / "eval" / f"dets_{a.split}.pkl", "wb"))
    if a.cache_only:
        return

    out = {"ckpt": ck, "split": a.split, "samples": len(dets)}
    # 1) detection AP at capture time (score > 0.2)
    def det_pairs(agent_filter):
        for (sc, ts, ag), r in dets.items():
            if agent_filter(ag):
                s = r["score"] > 0.2
                yield r["boxes"][s], r["score"][s], r["gt_boxes"]
    out["det_all"] = ap_of(det_pairs(lambda g: True))
    out["det_ego"] = ap_of(det_pairs(lambda g: g == 1))

    # 2) velocity error on matched moving GT
    errs, errs2 = [], []
    tracks = ds.tracks
    for key, r in dets.items():
        for k in range(len(r["gt_boxes"])):
            if not r["gt_vmask"][k] or np.linalg.norm(r["gt_vel"][k]) < 0.5 or len(r["boxes"]) == 0:
                continue
            d = np.linalg.norm(r["boxes"][:, :2] - r["gt_boxes"][k, :2], axis=1)
            j = int(np.argmin(d))
            if d[j] < 2.0:
                errs.append(np.linalg.norm(r["vel"][j] - r["gt_vel"][k]))
    out["vel_err_moving_mean"] = float(np.mean(errs)) if errs else None
    out["vel_err_moving_median"] = float(np.median(errs)) if errs else None
    out["vel_err_n"] = len(errs)

    # two-point difference velocity from consecutive detections of the same agent
    def two_point_vel(sc, ts, ag, r):
        p = dets.get((sc, ts - 1, ag))
        v = np.zeros((len(r["boxes"]), 2), np.float32)
        if p is None or len(p["boxes"]) == 0 or len(r["boxes"]) == 0:
            return v
        T = np.linalg.solve(r["pose"], p["pose"])  # prev frame -> current frame
        pc = p["boxes"][:, :2] @ T[:2, :2].T + T[:2, 3]
        used = set()
        for i in np.argsort(-r["score"]):
            d = np.linalg.norm(pc - r["boxes"][i, :2], axis=1)
            for j in np.argsort(d):
                if d[j] > 2.0:
                    break
                if j not in used:
                    used.add(j); v[i] = (r["boxes"][i, :2] - pc[j]) / DT; break
        return v

    # 3) extrapolated AP
    for k in a.horizons:
        pairs = {"learned": [], "two_point": [], "hold": [], "oracle_gt_vel_on_gt": []}
        for (sc, ts, ag), r in dets.items():
            fut = tracks.get((sc, ts + k))
            if fut is None:
                continue
            gb = []
            for g, oid in zip(r["gt_boxes"], r["gt_ids"]):
                if oid in fut:
                    q = np.linalg.solve(r["pose"], np.r_[fut[oid], 1])[:3]
                    g2 = g.copy(); g2[:3] = q; gb.append(g2)
            gb = np.array(gb).reshape(-1, 7)
            s = r["score"] > 0.2
            b0, sc0 = r["boxes"][s], r["score"][s]
            vt = two_point_vel(sc, ts, ag, r)[s]
            for name, v in (("learned", r["vel"][s]), ("two_point", vt), ("hold", np.zeros_like(vt))):
                b = b0.copy()
                if len(b):
                    b[:, :2] += v * DT * k
                pairs[name].append((b, sc0, gb))
        out[f"extrap_{k * 200}ms"] = {n: ap_of(p) for n, p in pairs.items() if p}
    (run / "eval" / f"g1_{a.split}.json").write_text(json.dumps(out, indent=2))
    print("RESULT", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
