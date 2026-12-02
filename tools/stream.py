"""Streaming replay: per-car schedules for registry entries x link rates, then scoring of the per-schedule prediction dumps.
  sched  schedule records (stream_sched.py) of each entry at each link rate R (Mbit/s), with the entry's compute times from
         the timing file, packet loss p and the 1 s validity rule; one pkl per distinct schedule.
  score  per schedule, the dump written by stream_infer.py (KA-CoP) or token_merge_stream.py (token merge), scored by
         stream_score.evaluate at each frame's output time; outputs are propagated with their own velocities.
Layout: OUT/sched/<schedule>.pkl, OUT/dumps/<schedule>_dump.pkl, OUT/index.json, OUT/score.json
[KACOP_DATA=opv2v] python tools/stream.py sched --dataset opv2v --out runs/stream_opv2v --methods kacop token_merge --rates 1 3 6
[KACOP_DATA=opv2v] python tools/stream.py score --dataset opv2v --out runs/stream_opv2v --gt runs/gt_opv2v/gt_val_d0.pkl
"""
import argparse, hashlib, json, os, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream_sched as SV

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "stream"


def slug(s):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in s)


def load_registry(ds):
    return json.load(open(CONFIGS / f"registry_{ds}.json", encoding="utf-8"))


def entry_timing(e, rows):
    """compute times (s) of an entry: its row in the timing file (timing_key)."""
    o = rows.get(e["timing_key"])
    if not o:
        raise SystemExit(f"no timing row '{e['timing_key']}' for {e['name']}")
    return {k: o[k] for k in ("c_send", "c_ego", "c_fuse")}


def cmd_sched(a):
    reg = load_registry(a.dataset)
    tf = Path(a.timing) if a.timing else CONFIGS / f"timing_{a.dataset}.json"
    tj = json.load(open(tf, encoding="utf-8"))
    scenes = SV.load_frames(a.split)
    rt = Path(a.out); (rt / "sched").mkdir(parents=True, exist_ok=True)
    idxp = rt / "index.json"
    index = json.loads(idxp.read_text()) if idxp.exists() else {"split": a.split, "entries": {}, "schedules": {}}
    if index["split"] != a.split:
        raise SystemExit(f"{rt} holds {index['split']} schedules, not {a.split}")
    validity = None if a.no_validity else SV.KMAX
    for name in a.methods:
        e = dict(reg["methods"][name]); e["name"] = name
        t = entry_timing(e, tj["rows"])
        m = {**e, **t}
        timing = {"timeout": tj["timeout"], **t}
        for R in a.rates:
            params = {"bytes": m.get("bytes", 0), **t, "timeout": timing["timeout"], "handshake": m.get("handshake"), "nocomm": m.get("nocomm", False),
                      "max_cav": m.get("max_cav", 5), "comm_range": m.get("comm_range"), "rate": R, "loss_p": a.loss_p, "validity": validity}
            h = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
            sname = slug(f"{e['infer_key']}__R{R}__{h}")
            p = rt / "sched" / f"{sname}.pkl"
            if not p.exists():
                recs = {}
                for frames in scenes.values():
                    for r in SV.schedule_scene_v2(frames, m, timing, R, loss_p=a.loss_p, validity=validity)[2]:
                        recs[r["i"]] = r
                pickle.dump({"meta": {"entry": name, "infer_key": e["infer_key"], "params": params}, "recs": recs}, open(p, "wb"))
                st = SV.stats(list(recs.values()))
                index["schedules"][sname] = {"infer_key": e["infer_key"], "params": params, "stats": st}
                print(f"{name} R{R}: masked {st['masked_share']:.3f} unequal(multi) {st['unequal_share_multi']:.3f} "
                      f"ages {st['age_hist_valid']} all-masked frames {st['frames_all_masked']}", flush=True)
            index["entries"].setdefault(name, {})[str(R)] = sname
    index["timing"] = tf.name; index["validity"] = validity; index["loss_p"] = a.loss_p
    idxp.write_text(json.dumps(index, indent=1))
    print("->", idxp)


def cmd_score(a):
    import stream_score as SS
    reg = load_registry(a.dataset)
    rt = Path(a.out); index = json.loads((rt / "index.json").read_text())
    if index["split"] != a.split:
        raise SystemExit(f"{rt} holds {index['split']} schedules, not {a.split}")
    scenes = SS.frame_meta(a.split)[1]
    gt = pickle.load(open(a.gt, "rb"))
    outp = rt / "score.json"
    out = json.loads(outp.read_text()) if outp.exists() else {}
    for name, per in index["entries"].items():
        if a.methods and name not in a.methods:
            continue
        e = reg["methods"][name]
        for R, sname in per.items():
            dp = rt / "dumps" / f"{sname}_dump.pkl"
            if not dp.exists():
                print("  no dump yet:", name, R, sname)
                continue
            S = pickle.load(open(rt / "sched" / f"{sname}.pkl", "rb"))["recs"]
            t_out = {sc: [S[fr["i"]]["t_out"] for fr in frames] for sc, frames in scenes.items()}
            t0 = time.time()
            r = SS.evaluate(e, pickle.load(open(dp, "rb")), scenes, gt, t_out, reg["eval_range"])
            r["sched"] = sname; r["stats"] = index["schedules"].get(sname, {}).get("stats")
            out.setdefault(name, {})[R] = r
            print(name, R, json.dumps({k: round(v, 2) for k, v in r.items() if k in ("AP50", "AP70", "lag_mean_ms")}),
                  f"{time.time() - t0:.0f}s", flush=True)
            outp.write_text(json.dumps(out, indent=1))
    print("->", outp)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sched")
    s.add_argument("--dataset", required=True, choices=["opv2v", "v2xsim"]); s.add_argument("--out", required=True)
    s.add_argument("--methods", nargs="+", required=True, help="entries of configs/stream/registry_<dataset>.json")
    s.add_argument("--rates", type=float, nargs="+", default=[1, 3, 6], help="link rates (Mbit/s)")
    s.add_argument("--timing", default=None, help="timing json (default: configs/stream/timing_<dataset>.json)")
    s.add_argument("--loss_p", type=float, default=0.0, help="packet loss probability")
    s.add_argument("--no_validity", action="store_true", help="keep messages older than 1 s")
    s.add_argument("--split", default="val", choices=["val", "test"])
    c = sub.add_parser("score")
    c.add_argument("--dataset", required=True, choices=["opv2v", "v2xsim"]); c.add_argument("--out", required=True)
    c.add_argument("--gt", required=True, help="gt_<split>_d0.pkl of tools/dump_gt.py")
    c.add_argument("--methods", nargs="*", default=None)
    c.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    if (os.environ.get("KACOP_DATA") == "opv2v") != (a.dataset == "opv2v"):
        raise SystemExit("set KACOP_DATA=opv2v exactly for --dataset opv2v")
    if a.cmd == "sched":
        a.rates = [int(r) if float(r).is_integer() else r for r in a.rates]
    {"sched": cmd_sched, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
