"""Ground truth of CoAlign's intermediate-fusion evaluation, per frame and collaborator delay, so that KA-CoP and the
baselines are scored on identical GT: the dataset of a CoAlign config at time_delay = d, noise off, GT boxes from its
post-processor. -> OUT/gt_<split>_d<d>.pkl {frame index: {"gt": (N, 8, 3) corners in the ego frame, or None}}
[KACOP_DATA=opv2v] python tools/dump_gt.py --config configs/opv2v_gt.yaml --split val --delays 0 1 2 3 4 5 --out runs/gt_opv2v
"""
import argparse, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kacop import paths
paths.setup()
import numpy as np, torch
from torch.utils.data import DataLoader
import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils
from opencood.data_utils.datasets import build_dataset


def device(name):
    """CUDA device by index ("0") or by a substring of its name ("A100")."""
    if name.isdigit() and int(name) < torch.cuda.device_count():
        return torch.device(f"cuda:{name}")
    for i in range(torch.cuda.device_count()):
        if name in torch.cuda.get_device_name(i):
            return torch.device(f"cuda:{i}")
    raise RuntimeError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configs/<dataset>_gt.yaml")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0", help="CUDA index or a substring of the device name")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = device(a.gpu); torch.cuda.set_device(dev)
    for d in a.delays:
        h = paths.apply(yaml_utils.load_yaml(a.config, None), eval_split=a.split)
        h["test_dir"] = h["validate_dir"]
        h["time_delay"] = d
        h.setdefault("noise_setting", {})["add_noise"] = False
        h.pop("box_align", None)
        np.random.seed(303)
        ds = build_dataset(h, visualize=False, train=False)
        dl = DataLoader(ds, batch_size=1, num_workers=a.workers, collate_fn=ds.collate_batch_test, shuffle=False,
                        pin_memory=False, drop_last=False, persistent_workers=False)
        gt, t0 = {}, time.time()
        with torch.no_grad():
            for i, bd in enumerate(dl):
                if bd is None:
                    continue
                g = ds.post_processor.generate_gt_bbx(train_utils.to_device(bd, dev))
                gt[i] = {"gt": None if g is None else g.detach().cpu().numpy()}
        f = out / f"gt_{a.split}_d{d}.pkl"
        pickle.dump(gt, open(f, "wb"))
        print(f"{a.split} d{d}: {len(gt)} frames -> {f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
