"""KA-CoP inference for the streaming replay: one prediction dump per schedule of stream.py sched.
Per frame the cars with status 'ok' are fused at their own age and the others masked (stream_dataset.M2v2DatasetV2); inference
runs once per distinct (frame, choice) over all schedules given. Same model call, decode, residual, NMS and dump format as
eval_m2v2.py --dump ('full' output: dense U corrected tokens; boxes hwl / score / vel in the ego frame), batch 4, bf16 autocast.
-> OUT/<schedule name>_dump.pkl
python tools/stream_infer.py --run RUN --ckpt net_epoch24.pth --sched OUT/sched/kacop_seed0__*.pkl --out OUT/dumps [--skew 0.1]
"""
import argparse, json, os, sys, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_m2v2 as E  # puts kacop and CoAlign on sys.path
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset
from opencood.utils import box_utils
from kacop.m1 import decode
from kacop.m2v2 import KACoPv2, PRIOR_CH_V2, apply_residual, M2v2Dataset
from train_m1 import load_hypes, dev_by_name, to_dev
from stream_dataset import M2v2DatasetV2, sched_choice_ka


class ItemsKA(Dataset):
    def __init__(self, ds, idx, choices):
        self.ds, self.idx, self.choices = ds, idx, choices

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, n):
        j = self.idx[n]
        self.ds._v2_choice = (j, self.choices[n]) if self.choices is not None else None
        return self.ds[j]


def run_items_ka(ds, idx, choices, model, dev, h, workers):
    """{position: pb-format output} for items idx, batch 4 in order (eval_m2v2.py's batches when idx is the whole split)."""
    dl = DataLoader(ItemsKA(ds, idx, choices), batch_size=4, shuffle=False, num_workers=workers, collate_fn=M2v2Dataset.collate,
                    prefetch_factor=2 if workers else None)
    outs, n = {}, 0
    with torch.no_grad():
        for bd in dl:
            metas = bd["meta"]
            bdd = to_dev(bd, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(bdd)
            res = decode({k: v.float() for k, v in o.items() if k not in ("res", "qual_logit")}, ds.anchor_box, h["postprocess"], score_thr=0.2)
            if model.token is not None:
                corr = apply_residual(bdd["tok"]["boxes"].float(), o["res"].float()).cpu().numpy()
                qs = torch.sigmoid(o["qual_logit"].float()).cpu().numpy()
            for b, m in enumerate(metas):
                t = bd["tokens"][b]; k = len(t["boxes"])
                kb, ksc = np.asarray(res[b]["boxes"]).reshape(-1, 7), np.asarray(res[b]["score"])
                if model.token is not None and k:
                    cb, cq = corr[b, :k], qs[b, :k]
                    s3 = cq > 0.2
                    ab, asc = np.concatenate([kb, cb[s3]]), np.concatenate([ksc, cq[s3]])
                    av = np.concatenate([np.asarray(res[b]["vel"]).reshape(-1, 2), np.asarray(t["vel"])[:k][s3].reshape(-1, 2)])
                    kk = box_utils.nms_rotated(E.corners(ab), torch.as_tensor(asc), 0.15) if len(ab) else []
                    outs[n] = {"boxes": ab[kk].astype(np.float32), "score": asc[kk].astype(np.float32), "vel": av[kk].astype(np.float32)}
                else:
                    outs[n] = {"boxes": kb.astype(np.float32), "score": ksc.astype(np.float32), "vel": np.asarray(res[b]["vel"]).reshape(-1, 2).astype(np.float32)}
                assert m["frame"] == idx[n]
                n += 1
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="KA-CoP M2-v2 run dir")
    ap.add_argument("--ckpt", required=True, help="checkpoint in the run dir (selected on val by eval_m2v2.py)")
    ap.add_argument("--sched", nargs="+", required=True, help="schedule pkls of stream.py sched")
    ap.add_argument("--out", required=True, help="dump dir (OUT/dumps of stream.py)")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--skew", type=float, default=0.0, help="clock skew (s): every sender's clock ahead by this much")
    ap.add_argument("--frames", default=None, help="A:B or A:B,C:D (quick tests)")
    ap.add_argument("--gpu", default="0", help="CUDA index or a substring of the device name")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    run = Path(a.run)
    h = load_hypes(str(run / "config.yaml"), from_run=True, eval_split=a.split)
    m1 = Path(h["kacop_run"]["m1_run"])
    suf = h.get("kacop_m2v2", {}).get("token_suffix", "")
    tokens = pickle.load(open(m1 / "eval" / f"dets_{a.split}{suf}.pkl", "rb"))
    calib = json.load(open(m1 / "eval" / "calib.json")) if (m1 / "eval" / "calib.json").exists() else {}
    dev = dev_by_name(a.gpu); torch.cuda.set_device(dev)
    v2 = h.get("kacop_m2v2", {})
    ds = M2v2DatasetV2(h, tokens, train=False, delay=0, calib=calib)
    if a.skew:
        ds._v2_skew = float(a.skew)
        print("clock skew (s)", ds._v2_skew, flush=True)
    model = KACoPv2(h["model"]["args"], (ds.H, ds.W, ds.x0, ds.y0, ds.cell), prior_ch=len(PRIOR_CH_V2),
                    token_branch=v2.get("token_branch", True), range_mode=v2.get("range_mode", "sigma"),
                    quality_prior=v2.get("quality_prior", "pfresh"))
    model.load_state_dict(torch.load(run / a.ckpt, map_location="cpu")); model.to(dev).eval()
    idx = list(range(len(ds)))
    if a.frames:
        idx = [j for part in a.frames.split(",") for j in range(int(part.split(":")[0]), min(int(part.split(":")[1]), len(ds)))]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    uniq, run_idx, choices, per_sched = {}, [], [], []
    for p in a.sched:
        recs = pickle.load(open(p, "rb"))["recs"]; mp = {}
        for j in idx:
            rec = recs[j]
            assert (rec["scene"], rec["ts"]) == tuple(ds.frame_key[j]), ("schedule / dataset frame mismatch", p, j)
            ch, key = sched_choice_ka(rec)
            if (j, key) not in uniq:
                uniq[(j, key)] = len(run_idx); run_idx.append(j); choices.append(ch)
            mp[j] = uniq[(j, key)]
        per_sched.append((Path(p).stem, mp))
    print(f"{len(a.sched)} schedules x {len(idx)} frames -> {len(run_idx)} distinct items", flush=True)
    outs = run_items_ka(ds, run_idx, choices, model, dev, h, a.workers)
    for nm, mp in per_sched:
        d = {j: outs[q] for j, q in mp.items()}
        pickle.dump(d, open(out / f"{nm}_dump.pkl", "wb")); print("wrote", nm, len(d), flush=True)
    print(f"{len(outs)} items {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
