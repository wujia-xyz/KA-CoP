"""Train KA-CoP M1 (kinematic detector). python tools/train_m1.py --config CONFIG --out RUN [--gpu 0] [--set k=v ...]
bf16 autocast, resumes from RUN/latest.pth, keeps bestval by val loss."""
import argparse, json, os, sys, time, glob, statistics, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kacop import paths
paths.setup()
import numpy as np, torch
from torch.utils.data import DataLoader
import opencood.hypes_yaml.yaml_utils as yu
from opencood.tools import train_utils
from kacop.m1 import M1Dataset, KinematicPointPillar, KinematicLoss


def dev_by_name(h):
    """CUDA device by index ("0") or by a substring of its name ("A100")."""
    if str(h).isdigit() and int(h) < torch.cuda.device_count():
        return torch.device(f"cuda:{h}")
    for i in range(torch.cuda.device_count()):
        if h in torch.cuda.get_device_name(i):
            return torch.device(f"cuda:{i}")
    raise RuntimeError(h)


def to_dev(bd, dev):
    out = {}
    for k, v in bd.items():
        if isinstance(v, dict):
            out[k] = {kk: vv.to(dev, non_blocking=True) if torch.is_tensor(vv) else vv for kk, vv in v.items()}
        elif torch.is_tensor(v):
            out[k] = v.to(dev, non_blocking=True)
        else:
            out[k] = v
    return out


def load_hypes(cfg, from_run=False, eval_split=None):
    """Data paths via kacop.paths (V2X-Sim, or OPV2V with KACOP_DATA=opv2v; fail closed on a mismatch)."""
    from kacop import paths
    h = yu.load_yaml(cfg, None)
    return paths.apply(h, from_run=from_run, eval_split=eval_split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpu", default="0", help="CUDA index or a substring of the device name")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_iters", type=int, default=0, help="smoke test")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "config.yaml").exists():
        h = load_hypes(str(out / "config.yaml"), from_run=True)
    else:
        h = load_hypes(a.config)
        import yaml
        for s in a.set:
            k, v = s.split("=", 1); node = h; ks = k.split(".")
            for kk in ks[:-1]:
                node = node.setdefault(kk, {})
            node[ks[-1]] = yaml.safe_load(v)
        h["kacop_run"] = {"seed": a.seed, "gpu": a.gpu}
        yu.save_yaml(h, str(out / "config.yaml"))
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = dev_by_name(a.gpu); torch.cuda.set_device(dev)
    bs = h["train_params"]["batch_size"]
    tr = M1Dataset(h, train=True, agents="all")
    va = M1Dataset(h, train=False, agents="all")
    tl = DataLoader(tr, batch_size=bs, shuffle=True, num_workers=a.workers, collate_fn=M1Dataset.collate,
                    pin_memory=True, drop_last=True, prefetch_factor=2 if a.workers else None, persistent_workers=bool(a.workers))
    vl = DataLoader(va, batch_size=bs, shuffle=False, num_workers=a.workers, collate_fn=M1Dataset.collate,
                    pin_memory=True, prefetch_factor=2 if a.workers else None)
    model = KinematicPointPillar(h["model"]["args"]).to(dev)
    km = h.get("kacop_m1", {})
    crit = KinematicLoss(h["loss"]["args"], km.get("vel_weight", 0.2), km.get("unc_weight", 0.05),
                         km.get("vel_loss", "smoothl1"), km.get("speed_weight", False))
    an = torch.as_tensor(tr.anchor_box).float().reshape(-1, 7)
    anchors_d = torch.sqrt(an[:, 4] ** 2 + an[:, 5] ** 2).to(dev)
    # decoupled velocity training: init from a trained M1 and train only the listed modules (detection stays identical)
    frozen = []
    if km.get("init_from"):
        ref = out.parent / km["init_from"]  # run name next to this run
        ckf = sorted(ref.glob("net_epoch_bestval_at*.pth"))[-1]
        sd = torch.load(ckf, map_location="cpu"); own = model.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        missing = model.load_state_dict(sd, strict=False).missing_keys
        print(f"init_from {ckf} loaded {len(sd)} tensors; not loaded: {sorted(set(k.split('.')[0] for k in missing))}", flush=True)
    if km.get("train_only"):
        keep = tuple(km["train_only"])
        for n_, p_ in model.named_parameters():
            p_.requires_grad = n_.startswith(keep)
        frozen = [m_ for n_, m_ in model.named_children() if not n_.startswith(keep)]
        print("trainable:", sum(p_.numel() for p_ in model.parameters() if p_.requires_grad), flush=True)
    opt = train_utils.setup_optimizer(h, model)
    start, best, best_ep = 0, 1e9, -1
    if (out / "latest.pth").exists():
        ck = torch.load(out / "latest.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start, best, best_ep = ck["epoch"], ck["best"], ck["best_ep"]
    sched = train_utils.setup_lr_schedular(h, opt, init_epoch=start) if start else train_utils.setup_lr_schedular(h, opt)
    E = h["train_params"]["epoches"]
    log = open(out / "progress.jsonl", "a")
    for ep in range(start, E):
        model.train(); t0 = time.time(); acc = []
        for m_ in frozen:
            m_.eval()  # keep BN statistics of frozen parts fixed
        for it, bd in enumerate(tl):
            if a.max_iters and it >= a.max_iters:
                break
            bd = to_dev(bd, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(bd)
            o = {k: v.float() for k, v in o.items()}
            loss = crit(o, bd["label_dict"], anchors_d)
            if not torch.isfinite(loss):
                print("non-finite loss", flush=True); continue
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            acc.append([loss.item(), crit.loss_dict["base"], crit.loss_dict["vel"], crit.loss_dict["unc"]])
            if it % 200 == 0:
                print(f"ep {ep} it {it}/{len(tl)} loss {loss.item():.3f} {crit.loss_dict} {time.time() - t0:.0f}s", flush=True)
        rec = {"epoch": ep + 1, "train": np.mean(acc, 0).round(4).tolist() if acc else None, "lr": opt.param_groups[0]["lr"],
               "sec": round(time.time() - t0)}
        model.eval(); vls = []
        with torch.no_grad():
            for it, bd in enumerate(vl):
                if a.max_iters and it >= a.max_iters:
                    break
                bd = to_dev(bd, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(bd)
                vls.append([crit({k: v.float() for k, v in o.items()}, bd["label_dict"], anchors_d).item(),
                            crit.loss_dict["base"], crit.loss_dict["vel"], crit.loss_dict["unc"]])
        vm = np.mean(vls, 0); rec["val"] = vm.round(4).tolist()
        if vm[0] < best:
            for f in glob.glob(str(out / "net_epoch_bestval_at*.pth")):
                os.remove(f)
            best, best_ep = float(vm[0]), ep + 1
            torch.save(model.state_dict(), out / f"net_epoch_bestval_at{ep + 1}.pth")
        torch.save(model.state_dict(), out / f"net_epoch{ep + 1}.pth")
        sched.step(ep)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "best": best, "best_ep": best_ep},
                   out / "latest.pth")
        rec["best_ep"] = best_ep
        log.write(json.dumps(rec) + "\n"); log.flush()
        print("EPOCH", json.dumps(rec), flush=True)
        if a.max_iters:
            break
    if not a.max_iters:
        (out / "DONE").write_text(json.dumps({"best_ep": best_ep, "best": best}))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
