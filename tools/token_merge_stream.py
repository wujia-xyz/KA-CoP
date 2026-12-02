"""Token merge under the streaming replay, on CPU (no network inference).
Per schedule of a token-merge registry entry (OUT/index.json of stream.py sched): per frame the cars with status 'ok' at their
own age (sched_choice_ka, as KA-CoP's streaming inference), the others masked, through stream_dataset.M2v2DatasetV2 (same token
lookup, transform, extrapolation and range mask as the fixed-delay path); then token_merge.build_frame (ego dets > 0.2 U
tokens > 0.2, rotated NMS 0.15; merge_pn: token score x p_n). Frames whose cars are all masked give the ego output.
-> OUT/dumps/<schedule>_dump.pkl {frame: {"boxes" hwl, "score", "vel"}} (as stream_infer.py), scored by stream.py score.
Not a reproduction of DAIR-V2X's TCLF.
[KACOP_DATA=opv2v] python tools/token_merge_stream.py --dataset opv2v --run M2RUN --out OUT [--entries token_merge token_merge_pn]
"""
import argparse, json, os, sys, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import token_merge as TM  # puts kacop and CoAlign on sys.path (via eval_m2v2)
import numpy as np
from stream_dataset import M2v2DatasetV2, sched_choice_ka

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "stream"


def frame_out(ds, tokens, i, ego, ch, variant):
    ds._v2_choice = (i, ch)
    _, tk = TM.frame_tokens(ds, i, ego)
    ds._v2_choice = None
    scene, ts = ds.frame_key[i]
    return TM.build_frame(tokens, scene, ts, tk)[variant]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["opv2v", "v2xsim"])
    ap.add_argument("--run", required=True, help="KA-CoP M2-v2 run whose sender tokens are merged")
    ap.add_argument("--out", required=True, help="streaming dir of stream.py sched")
    ap.add_argument("--entries", nargs="*", default=None)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    h, m1, tokens, calib = TM.setup(a.run, a.split)
    ds = M2v2DatasetV2(h, tokens, train=False, delay=0, calib=calib)
    reg = json.load(open(CONFIGS / f"registry_{a.dataset}.json", encoding="utf-8"))
    rt = Path(a.out)
    index = json.loads((rt / "index.json").read_text())
    if index["split"] != a.split:
        raise SystemExit(f"{rt} holds {index['split']} schedules, not {a.split}")
    (rt / "dumps").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, per in index["entries"].items():
        e = reg["methods"][name]
        if e["family"] != "tm" or (a.entries and name not in a.entries):
            continue
        for R, sname in per.items():
            dp = rt / "dumps" / f"{sname}_dump.pkl"
            if dp.exists():
                print("exists", name, R, sname, flush=True)
                continue
            recs = pickle.load(open(rt / "sched" / f"{sname}.pkl", "rb"))["recs"]
            d, cache = {}, {}
            for i, ego in ds.pairs:
                rec = recs[i]
                assert (rec["scene"], rec["ts"]) == tuple(ds.frame_key[i]), ("schedule / dataset frame mismatch", sname, i)
                ch, key = sched_choice_ka(rec)
                if (i, key) not in cache:
                    cache[(i, key)] = frame_out(ds, tokens, i, ego, ch, e["tm_variant"])
                d[i] = cache[(i, key)]
            pickle.dump(d, open(dp, "wb"))
            print("wrote", name, R, sname, len(d), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
