"""Train KA-CoP M2-v2 (prior + token branch). Tokens: M1 cache dets_train[_suffix].pkl; calibration M1RUN/eval/calib.json.
Saves every epoch; model selection is done afterwards by eval_m2v2.py (mean val AP70 over the four delays, every 3 epochs).
python tools/train_m2v2.py --config CONFIG --m1_run M1RUN --out RUN [--seed 0] [--gpu 0] [--set k=v ...]"""
import argparse, json, os, sys, time, glob, pickle, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kacop import paths
paths.setup()
import numpy as np, torch
from torch.utils.data import DataLoader
import opencood.hypes_yaml.yaml_utils as yu
from opencood.tools import train_utils
from kacop.m1 import KinematicLoss
from kacop.m2v2 import M2v2Dataset, KACoPv2, PRIOR_CH_V2, token_loss
from train_m1 import load_hypes, dev_by_name, to_dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--m1_run", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpu", default="0", help="CUDA index or a substring of the device name")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_iters", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "config.yaml").exists():
        h = load_hypes(str(out / "config.yaml"), from_run=True)
    else:
        h = load_hypes(a.config)
        # ego network = the frozen M1 run: take its model, voxelisation and frame settings
        h1 = load_hypes(str(Path(a.m1_run) / "config.yaml"), from_run=True)
        for key in ("model", "preprocess"):
            h[key] = h1[key]
        h["kacop_m1"] = {k: v for k, v in h1.get("kacop_m1", {}).items() if k in ("two_frame", "n_frames", "unc_weight")}
        h["kacop_m1"]["vel_weight"] = 0.2  # dense-head velocity loss weight
        import yaml
        for s in a.set:
            k, v = s.split("=", 1); node = h; ks = k.split(".")
            for kk in ks[:-1]:
                node = node.setdefault(kk, {})
            node[ks[-1]] = yaml.safe_load(v)
        h["kacop_run"] = {"seed": a.seed, "gpu": a.gpu, "m1_run": str(Path(a.m1_run).resolve())}
        yu.save_yaml(h, str(out / "config.yaml"))
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = dev_by_name(a.gpu); torch.cuda.set_device(dev)
    m1 = Path(a.m1_run)
    v2 = h.get("kacop_m2v2", {})
    suf = v2.get("token_suffix", "")
    tok_tr = pickle.load(open(m1 / "eval" / f"dets_train{suf}.pkl", "rb"))
    calib = json.load(open(m1 / "eval" / "calib.json")) if (m1 / "eval" / "calib.json").exists() else {}
    bs = h["train_params"]["batch_size"]
    tr = M2v2Dataset(h, tok_tr, train=True, calib=calib)
    pf = 2 if a.workers else None
    tl = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=a.workers, collate_fn=M2v2Dataset.collate,
                    pin_memory=True, drop_last=True, prefetch_factor=pf, persistent_workers=bool(a.workers))
    grid = (tr.H, tr.W, tr.x0, tr.y0, tr.cell)
    model = KACoPv2(h["model"]["args"], grid, prior_ch=len(PRIOR_CH_V2), token_branch=v2.get("token_branch", True),
                    range_mode=v2.get("range_mode", "sigma"), quality_prior=v2.get("quality_prior", "pfresh"))
    ck1 = sorted(m1.glob("net_epoch_bestval_at*.pth"))[-1]
    model.ego.load_state_dict(torch.load(ck1, map_location="cpu"))
    model.to(dev)
    km = h.get("kacop_m1", {})
    crit = KinematicLoss(h["loss"]["args"], km.get("vel_weight", 0.2), km.get("unc_weight", 0.05))
    an = torch.as_tensor(tr.anchor_box).float().reshape(-1, 7)
    anchors_d = torch.sqrt(an[:, 4] ** 2 + an[:, 5] ** 2).to(dev)
    lr = h["optimizer"]["lr"]; wd = float(h["optimizer"]["args"]["weight_decay"])
    ego_lr = lr * h.get("kacop_m2", {}).get("ego_lr_mult", 0.1)
    opt = torch.optim.Adam([{"params": model.ego.parameters(), "lr": ego_lr},
                            {"params": list(model.prior_embed.parameters()) + list(model.fuse.parameters())
                             + (list(model.token.parameters()) if model.token is not None else []), "lr": lr}],
                           eps=1e-10, weight_decay=wd)
    E = h["train_params"]["epoches"]
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, h["lr_scheduler"]["step_size"], h["lr_scheduler"]["gamma"])
    start, best, best_ep = 0, 1e9, -1
    if (out / "latest.pth").exists():
        ck = torch.load(out / "latest.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, best_ep = ck["epoch"], ck["best"], ck["best_ep"]
    log = open(out / "progress.jsonl", "a")
    for ep in range(start, E):
        model.train(); t0 = time.time(); acc = []
        for it, bd in enumerate(tl):
            if a.max_iters and it >= a.max_iters:
                break
            bd = to_dev(bd, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(bd)
            loss = crit({k: v.float() for k, v in o.items() if k not in ("res", "qual_logit")}, bd["label_dict"], anchors_d)
            ld = dict(crit.loss_dict)
            if model.token is not None:
                lt, ltd = token_loss(o, bd["tok"], v2.get("w_res", 2.0), v2.get("w_q", 1.0))
                loss = loss + lt; ld.update(ltd)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            acc.append([loss.item(), ld["base"], ld["vel"], ld["unc"], ld.get("tok_res", 0.0), ld.get("tok_q", 0.0)])
            if it % 500 == 0:
                print(f"ep {ep} it {it}/{len(tl)} loss {loss.item():.3f} {ld} {time.time() - t0:.0f}s", flush=True)
        rec = {"epoch": ep + 1, "train": np.mean(acc, 0).round(4).tolist() if acc else None, "sec": round(time.time() - t0)}
        torch.save(model.state_dict(), out / f"net_epoch{ep + 1}.pth")
        sched.step()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep + 1,
                    "best": best, "best_ep": best_ep}, out / "latest.pth")
        log.write(json.dumps(rec) + "\n"); log.flush()
        print("EPOCH", json.dumps(rec), flush=True)
        if a.max_iters:
            break
    if not a.max_iters:
        (out / "DONE").write_text(json.dumps({"epochs": E}))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
