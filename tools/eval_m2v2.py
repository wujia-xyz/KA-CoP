"""Fixed-delay evaluation of KA-CoP M2-v2 (dense / token / full outputs) and token late-fusion controls.
Variants: dense (dense decode), full (dense U corrected tokens), tok_only (ego M1 dets U corrected tokens), merge (ego M1 dets U
extrapolated tokens), union (dense U tokens x p_fresh). --epochs evaluates several checkpoints; best = max mean AP70 over delays.
GT: gt_<split>_d<k>.pkl of tools/dump_gt.py for the same delay (identical GT to the baselines). -> OUT/ap_<split>.json
python tools/eval_m2v2.py --run M2RUN --m1_run M1RUN --gt_dir DIR [--split val] [--delays 0 1 2 3] [--epochs 30 27 24 21]
                          [--ckpt FILE --dump]  (OUT defaults to M2RUN/eval)
"""
import argparse, json, os, sys, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kacop import paths
paths.setup()
import numpy as np, torch
from torch.utils.data import DataLoader
from opencood.utils import eval_utils, box_utils, common_utils
from kacop.m1 import decode, DT
from kacop.m2v2 import M2v2Dataset, KACoPv2, PRIOR_CH_V2, apply_residual
from train_m1 import load_hypes, dev_by_name, to_dev

BYTES_PER_TOKEN = 40  # v2 token: pose, size, yaw, vel, s_par, s_perp, vstd, hits, score  # 16 fields x 16 bit (x y z h w l yaw vx vy score + 5 uncertainties + id)


def corners(b):
    return box_utils.boxes_to_corners_3d(torch.as_tensor(np.asarray(b, np.float32).reshape(-1, 7)), order="hwl")


KAPPA = 2 * 0.7 / 1.7
_Z = np.random.default_rng(0).standard_normal((512, 2)).astype(np.float32)


def p_fresh(boxes, sig):
    """P[(1-|e_l|/l)(1-|e_w|/w) >= kappa] with isotropic per-axis position std `sig`."""
    if len(boxes) == 0:
        return np.zeros(0, np.float32)
    l, w = boxes[:, 5:6], boxes[:, 4:5]
    el = np.abs(_Z[None, :, 0] * sig[:, None]); ew = np.abs(_Z[None, :, 1] * sig[:, None])
    return (np.clip(1 - el / l, 0, None) * np.clip(1 - ew / w, 0, None) >= KAPPA).mean(1).astype(np.float32)


def recall_mask(pb, gtc, thr=0.7):
    """bool per GT: some prediction has BEV IoU >= thr."""
    hit = np.zeros(len(gtc), bool)
    if len(pb) == 0 or len(gtc) == 0:
        return hit
    pp = common_utils.convert_format(corners(pb).numpy())
    gp = common_utils.convert_format(np.asarray(gtc))
    for g, poly in enumerate(gp):
        hit[g] = np.max(common_utils.compute_iou(poly, pp)) >= thr
    return hit


def nms_merge(boxes, scores, thr=0.15):
    if len(boxes) == 0:
        return boxes, scores
    c = corners(boxes)
    k = box_utils.nms_rotated(c, torch.as_tensor(scores), thr)
    return boxes[k], scores[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--m1_run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--delays", type=int, nargs="*", default=[0, 1, 2, 3])
    ap.add_argument("--gt_dir", required=True, help="output dir of tools/dump_gt.py")
    ap.add_argument("--gpu", default="0", help="CUDA index or a substring of the device name")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--no_model", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tokens", default=None, help="override token cache pkl")
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, nargs="*", default=None)
    ap.add_argument("--dump", action="store_true", help="save the per-frame 'full' output (boxes hwl, score, vel; ego frame) per delay")
    a = ap.parse_args()
    m1 = Path(a.m1_run)
    cfg = Path(a.run) / "config.yaml" if a.run else m1 / "config.yaml"
    h = load_hypes(str(cfg), from_run=True, eval_split=a.split)
    if a.run is None:
        h.setdefault("kacop_m2", {"q_a": 16.0, "token_drop": 0.0})
    suf = h.get("kacop_m2v2", {}).get("token_suffix", "")
    tokens = pickle.load(open(a.tokens or (m1 / "eval" / f"dets_{a.split}{suf}.pkl"), "rb"))
    calib = json.load(open(m1 / "eval" / "calib.json")) if (m1 / "eval" / "calib.json").exists() else {}
    dev = dev_by_name(a.gpu); torch.cuda.set_device(dev)
    run = Path(a.run); v2 = h.get("kacop_m2v2", {})
    if a.epochs:
        cks = [f"net_epoch{e}.pth" for e in a.epochs]
    else:
        cks = [a.ckpt or sorted(run.glob("net_epoch[0-9]*.pth"), key=lambda q: int(q.stem.replace("net_epoch", "")))[-1].name]
    gts = {}
    for d in a.delays:
        paths.run_opv2v(a.m1_run)  # refuses a KACOP_DATA / run dataset mismatch
        gts[d] = pickle.load(open(Path(a.gt_dir) / f"gt_{a.split}_d{d}.pkl", "rb"))
    outp = Path(a.out) if a.out else run / "eval"
    outp.mkdir(parents=True, exist_ok=True)
    allres = {}
    for ck in cks:
        dsx = M2v2Dataset(h, tokens, train=False, delay=0, calib=calib)
        model = KACoPv2(h["model"]["args"], (dsx.H, dsx.W, dsx.x0, dsx.y0, dsx.cell), prior_ch=len(PRIOR_CH_V2),
                        token_branch=v2.get("token_branch", True), range_mode=v2.get("range_mode", "sigma"),
                        quality_prior=v2.get("quality_prior", "pfresh"))
        model.load_state_dict(torch.load(run / ck, map_location="cpu")); model.to(dev).eval()
        results = {}
        for d in a.delays:
            gt = gts[d]
            ds = M2v2Dataset(h, tokens, train=False, delay=d, calib=calib)
            dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=a.workers, collate_fn=M2v2Dataset.collate,
                            prefetch_factor=2 if a.workers else None)
            V = ("dense", "full", "tok_only", "merge", "union", "ego_only")
            rs = {v: {t: {"tp": [], "fp": [], "gt": 0, "score": []} for t in (0.5, 0.7)} for v in V}
            ntok = []
            pbd = {}
            t0 = time.time()
            with torch.no_grad():
                for bd in dl:
                    metas = bd["meta"]
                    bdd = to_dev(bd, dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = model(bdd)
                    res = decode({k: v.float() for k, v in o.items() if k not in ("res", "qual_logit")}, ds.anchor_box,
                                 h["postprocess"], score_thr=0.2)
                    if model.token is not None:
                        corr = apply_residual(bdd["tok"]["boxes"].float(), o["res"].float()).cpu().numpy()
                        qs = torch.sigmoid(o["qual_logit"].float()).cpu().numpy()
                    for b, m in enumerate(metas):
                        i = m["frame"]
                        g = gt[i]["gt"]
                        gtc = torch.as_tensor(g) if g is not None else torch.zeros((0, 8, 3))
                        ego = tokens.get((m["scene"], m["ts"], 1))
                        es = ego["score"] > 0.2
                        eb, esc = ego["boxes"][es], ego["score"][es]
                        t = bd["tokens"][b]
                        k = len(t["boxes"])
                        ntok.append(m["n_sent"] / max(1, len(m["agents_in"]) - 1))
                        rawb, raws, pf = t["boxes"], t["score"], t["p_fresh"]
                        s2 = raws > 0.2
                        kb, ksc = np.asarray(res[b]["boxes"]).reshape(-1, 7), np.asarray(res[b]["score"])
                        preds = {"dense": (kb, ksc), "ego_only": (eb, esc),
                                 "merge": nms_merge(np.concatenate([eb, rawb[s2]]), np.concatenate([esc, raws[s2]])),
                                 "union": nms_merge(np.concatenate([kb, rawb[s2]]), np.concatenate([ksc, (raws * pf)[s2]]))}
                        if model.token is not None and k:
                            cb, cq = corr[b, :k], qs[b, :k]
                            s3 = cq > 0.2
                            preds["full"] = nms_merge(np.concatenate([kb, cb[s3]]), np.concatenate([ksc, cq[s3]]))
                            if a.dump:
                                ab, asc = np.concatenate([kb, cb[s3]]), np.concatenate([ksc, cq[s3]])
                                av = np.concatenate([np.asarray(res[b]["vel"]).reshape(-1, 2), np.asarray(t["vel"])[:k][s3].reshape(-1, 2)])
                                kk = box_utils.nms_rotated(corners(ab), torch.as_tensor(asc), 0.15) if len(ab) else []
                                pbd[i] = {"boxes": ab[kk].astype(np.float32), "score": asc[kk].astype(np.float32), "vel": av[kk].astype(np.float32)}
                            preds["tok_only"] = nms_merge(np.concatenate([eb, cb[s3]]), np.concatenate([esc, cq[s3]]))
                        else:
                            preds["full"] = preds["dense"]
                            if a.dump:
                                pbd[i] = {"boxes": kb.astype(np.float32), "score": ksc.astype(np.float32), "vel": np.asarray(res[b]["vel"]).reshape(-1, 2).astype(np.float32)}
                            preds["tok_only"] = preds["ego_only"]
                        for v, (pb, ps) in preds.items():
                            pb = np.asarray(pb).reshape(-1, 7)
                            if len(pb):
                                keep = box_utils.mask_boxes_outside_range_numpy(pb, h["postprocess"]["gt_range"], order="hwl", return_mask=True)[1]
                                pb, ps = pb[keep], np.asarray(ps)[keep]
                            for th in (0.5, 0.7):
                                eval_utils.caluclate_tp_fp(corners(pb) if len(pb) else None,
                                                           torch.as_tensor(ps) if len(pb) else None, gtc, rs[v], th)
            if a.dump:
                pickle.dump(pbd, open(outp / f"dump_{a.split}_d{d}{('_' + a.tag) if a.tag else ''}.pkl", "wb"))
            r = {v: {f"AP{int(th * 100)}": eval_utils.calculate_ap(rs[v], th)[0] * 100 for th in (0.5, 0.7)}
                 for v in rs if rs[v][0.7]["gt"] > 0}
            tok = float(np.mean(ntok))
            r["tokens_per_msg"] = tok
            r["bytes_per_msg"] = tok * BYTES_PER_TOKEN
            r["Mbps_5Hz"] = tok * BYTES_PER_TOKEN * 8 * 5 / 1e6
            results[f"d{d}_{d * 200}ms"] = r
            short = {k_: ({kk: round(vv, 2) for kk, vv in v_.items()} if isinstance(v_, dict) else round(v_, 3)) for k_, v_ in r.items()}
            print(ck, d, json.dumps(short), f"{time.time() - t0:.0f}s", flush=True)
        results["mean_AP70"] = {v: float(np.mean([results[k_][v]["AP70"] for k_ in results if k_.startswith("d")]))
                                for v in ("dense", "full", "tok_only")}
        allres[ck] = results
        (outp / f"ap_{a.split}{('_' + a.tag) if a.tag else ''}.json").write_text(json.dumps(allres, indent=2))
    best = max(allres, key=lambda c: allres[c]["mean_AP70"]["full"])
    print("BEST", best, json.dumps(allres[best]["mean_AP70"]), flush=True)


if __name__ == "__main__":
    main()
