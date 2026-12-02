"""Data and code locations for the KA-CoP scripts, from environment variables.
  KACOP_COALIGN  CoAlign checkout patched by tools/patch_coalign.py
  KACOP_V2XSIM   V2X-Sim 2.0 root with infos/ (CoAlign's v2xsim_infos_{train,val,test}.pkl) and sweeps/; point clouds spread
                 over several roots can be given as a list separated by os.pathsep (the infos are read from the first root)
  KACOP_OPV2V    OPV2V converted by tools/opv2v_to_infos.py (infos/, sweeps/)
  KACOP_DATA     'opv2v' switches every script to OPV2V; otherwise V2X-Sim 2.0.
Fail closed: a run whose config says OPV2V never reads V2X-Sim infos, and KACOP_DATA=opv2v never runs on a V2X-Sim run."""
import os
import sys
from pathlib import Path

COALIGN = os.environ.get("KACOP_COALIGN", "")
V2XSIM_ROOTS = [p for p in os.environ.get("KACOP_V2XSIM", "").split(os.pathsep) if p]
OPV2V_ROOT = os.environ.get("KACOP_OPV2V", "")
SPLIT_OPV2V = {"train": "train", "val": "validate", "validate": "validate", "test": "test"}


def setup():
    """Put the patched CoAlign checkout on sys.path."""
    if not COALIGN:
        raise SystemExit("set KACOP_COALIGN to the CoAlign checkout patched by tools/patch_coalign.py")
    if COALIGN not in sys.path:
        sys.path.insert(0, COALIGN)


def env_opv2v():
    return os.environ.get("KACOP_DATA") == "opv2v"


def hypes_opv2v(h):
    return h.get("kacop_dataset") == "opv2v" or "opv2v" in str(h.get("root_dir", "")).lower()


def opv2v_root():
    if not OPV2V_ROOT:
        raise SystemExit("set KACOP_OPV2V to the output of tools/opv2v_to_infos.py")
    return Path(OPV2V_ROOT)


def infos_pkl(split, opv2v=None):
    opv2v = env_opv2v() if opv2v is None else opv2v
    if opv2v:
        return str(opv2v_root() / "infos" / f"opv2v_infos_{SPLIT_OPV2V[split]}.pkl")
    if not V2XSIM_ROOTS:
        raise SystemExit("set KACOP_V2XSIM to the V2X-Sim 2.0 root (infos/, sweeps/)")
    return str(Path(V2XSIM_ROOTS[0]) / "infos" / f"v2xsim_infos_{split}.pkl")


def apply(h, from_run=False, eval_split=None):
    """Set data paths in hypes h. from_run: h was loaded from an existing run dir (its dataset decides).
    eval_split: if given, validate_dir points to that split."""
    run_opv2v = hypes_opv2v(h)
    if from_run and env_opv2v() != run_opv2v:
        raise SystemExit(f"KACOP_DATA={os.environ.get('KACOP_DATA')} but the run config is "
                         f"{'OPV2V' if run_opv2v else 'V2X-Sim'}: {h.get('root_dir')}")
    if not from_run and str(h.get("name", "")).startswith("opv2v") and not env_opv2v():
        raise SystemExit("OPV2V config needs KACOP_DATA=opv2v")
    opv = run_opv2v if from_run else env_opv2v()
    h["root_dir"] = infos_pkl("train", opv)
    h["validate_dir"] = infos_pkl(eval_split or "val", opv)
    h["test_dir"] = infos_pkl("test", opv)
    if opv:
        h["kacop_dataset"] = "opv2v"
        h["kacop_data_roots"] = [str(opv2v_root())]
        h["comm_range"] = 70
    assert ("opv2v" in h["validate_dir"]) == opv and ("opv2v" in h["root_dir"]) == opv
    return h


def run_opv2v(run_dir):
    """Dataset of an existing run dir, from its config.yaml; refuses a mismatch with KACOP_DATA."""
    txt = (Path(run_dir) / "config.yaml").read_text(encoding="utf-8", errors="ignore")
    h = {}
    for line in txt.splitlines():
        if line.startswith(("root_dir:", "kacop_dataset:")):
            k, v = line.split(":", 1); h[k] = v.strip().strip('"')
    opv = hypes_opv2v(h)
    if env_opv2v() != opv:
        raise SystemExit(f"KACOP_DATA={os.environ.get('KACOP_DATA')} but run {run_dir} is {'OPV2V' if opv else 'V2X-Sim'}")
    return opv
