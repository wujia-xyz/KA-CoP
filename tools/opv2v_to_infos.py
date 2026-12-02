"""OPV2V -> V2X-Sim-style KA-CoP info pkls, so the KA-CoP / CoAlign V2X-Sim loaders read OPV2V unchanged.

* 10 Hz OPV2V frames are split into two 5-Hz phases (frame 2t+p -> phase p, ts = t), each a separate scene with
  id BASE[split] + 2*scenario_index + p. Train keeps both phases; validate/test keep phase 0 in the main pkl
  (phase 1 is listed in the map but not converted).
* Agents follow OpenCOOD's evaluation order: CAV folders sorted as strings, a negative id (RSU) moved to the end;
  agent 1 = ego.
* Point clouds -> float32 (N, 5) [x, y, z, intensity, 0] at sweeps/LIDAR_TOP_id_k/scene_S_TTTTTT.pcd.bin.
* Boxes -> gt_boxes_global (N, 10) = [x, y, z, l, w, h, qw, qx, qy, qz] with the same pose convention as
  OpenCOOD's project_world_objects (centre = location + center, rotation = x_to_world(angle), lwh = 2 * extent).
* lidar_pose_k = x_to_world(yaml lidar_pose).

python tools/opv2v_to_infos.py validate test train --src OPV2V_ROOT --dst OUT [--workers 12] [--infos-only]
-> OUT/infos/opv2v_infos_{split}.pkl, OUT/infos/opv2v_map_{split}.json, OUT/sweeps/... (set KACOP_OPV2V=OUT)"""
import os, sys, re, json, math, time, pickle, argparse
from multiprocessing import Pool
import numpy as np
import yaml
from pyquaternion import Quaternion

SRC = DST = None  # set by --src / --dst
BASE = {"train": 10000, "validate": 20000, "test": 30000}
Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def log(*a):
    print(time.strftime("[%Y-%m-%dT%H:%M:%SZ]", time.gmtime()), *a, flush=True)


def _ignore_tags(loader, suffix, node):  # OPV2V yamls may carry python tags (tuples); read them as plain data
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


Loader.add_multi_constructor("tag:yaml.org,2002:python/", _ignore_tags)
Loader.add_multi_constructor("!", _ignore_tags)


def load_yaml(p):
    with open(p, "r") as f:
        return yaml.load(f, Loader=Loader)


def x_to_world(pose):
    """Copy of opencood.utils.transformation_utils.x_to_world: [x, y, z, roll, yaw, pitch] (degrees) -> T_world_x."""
    x, y, z, roll, yaw, pitch = [float(v) for v in pose[:6]]
    c_y, s_y = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    c_r, s_r = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    c_p, s_p = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    m = np.identity(4)
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    m[0, 0] = c_p * c_y
    m[0, 1] = c_y * s_p * s_r - s_y * c_r
    m[0, 2] = -c_y * s_p * c_r - s_y * s_r
    m[1, 0] = s_y * c_p
    m[1, 1] = s_y * s_p * s_r + c_y * c_r
    m[1, 2] = -s_y * s_p * c_r + c_y * s_r
    m[2, 0] = s_p
    m[2, 1] = -c_p * s_r
    m[2, 2] = c_p * c_r
    return m


_PCD_T = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4",
          ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4"}


def read_pcd(path):
    """x, y, z, intensity as float32 (N, 4); ascii or binary PCD (same values as OpenCOOD pcd_to_np)."""
    with open(path, "rb") as f:
        hdr = {}
        while True:
            line = f.readline()
            if not line:
                raise ValueError("no DATA line: " + path)
            s = line.decode("ascii", "ignore").strip()
            if not s or s.startswith("#"):
                continue
            k, *v = s.split()
            hdr[k.upper()] = v
            if k.upper() == "DATA":
                break
        body = f.read()
    fields = [x.lower() for x in hdr["FIELDS"]]
    n = int(hdr["POINTS"][0])
    cnt = [int(c) for c in hdr.get("COUNT", ["1"] * len(fields))]
    assert all(c == 1 for c in cnt), path
    mode = hdr["DATA"][0].lower()
    if mode == "ascii":
        a = np.array(body.split(), dtype=np.float64).reshape(n, len(fields))
        cols = {f: a[:, i] for i, f in enumerate(fields)}
    elif mode == "binary":
        dt = np.dtype([(f, _PCD_T[(t, int(s))]) for f, t, s in zip(fields, hdr["TYPE"], hdr["SIZE"])])
        a = np.frombuffer(body[:n * dt.itemsize], dtype=dt, count=n)
        cols = {f: a[f].astype(np.float64) for f in fields}
    else:
        raise ValueError(mode + " PCD not supported: " + path)
    if "intensity" in cols:
        inten = cols["intensity"]
    elif "rgb" in cols:  # OPV2V packs intensity into a float 'rgb' field; open3d (OpenCOOD pcd_to_np) reads colors[:, 0] = R / 255
        inten = ((cols["rgb"].astype(np.float32).view(np.uint32) >> 16) & 255) / 255.0
    else:
        inten = np.zeros(n)
    return np.stack([cols["x"], cols["y"], cols["z"], inten], 1).astype(np.float32)


def convert_pcd(job):
    src, dst = job
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return 0
    p = read_pcd(src)
    out = np.zeros((len(p), 5), np.float32); out[:, :4] = p
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    out.tofile(dst + ".tmp"); os.replace(dst + ".tmp", dst)
    return len(p)


def cav_order(scen_dir):
    cav = sorted(x for x in os.listdir(scen_dir) if os.path.isdir(os.path.join(scen_dir, x)))
    cav = [c for c in cav if re.fullmatch(r"-?\d+", c)]
    if cav and int(cav[0]) < 0:
        cav = cav[1:] + [cav[0]]
    return cav


def box_global(v):
    loc, ang, ext = v["location"], v["angle"], v["extent"]
    ctr = v.get("center", [0, 0, 0])
    T = x_to_world([loc[0] + ctr[0], loc[1] + ctr[1], loc[2] + ctr[2], ang[0], ang[1], ang[2]])
    q = Quaternion(matrix=T[:3, :3], rtol=1e-6, atol=1e-6)
    return np.array([T[0, 3], T[1, 3], T[2, 3], 2 * ext[0], 2 * ext[1], 2 * ext[2], q.w, q.x, q.y, q.z], np.float64)


def labels(y):
    veh = y.get("vehicles", {}) or {}
    ids = sorted(int(k) for k in veh)
    boxes = np.array([box_global(veh[k if k in veh else str(k)]) for k in ids], np.float64).reshape(-1, 10)
    return {"gt_names": np.array(["vehicle.car"] * len(ids), dtype="<U24"),
            "gt_boxes_token": np.array([str(i) for i in ids], dtype="<U32"),
            "gt_boxes_global": boxes,
            "gt_object_ids": np.array(ids, np.int64),
            "speed_kmh": np.array([float((veh[k if k in veh else str(k)]).get("speed", np.nan)) for k in ids])}


def build(split, workers, infos_only=False):
    sdir = os.path.join(SRC, split)
    scen = sorted(x for x in os.listdir(sdir) if os.path.isdir(os.path.join(sdir, x)))
    phases = (0, 1) if split == "train" else (0,)
    infos, jobs, smap, issues = [], [], {}, []
    for si, sc in enumerate(scen):
        d = os.path.join(sdir, sc)
        cav = cav_order(d)
        stamps = [sorted(f[:-5] for f in os.listdir(os.path.join(d, c)) if f.endswith(".yaml")) for c in cav]
        common = sorted(set(stamps[0]).intersection(*map(set, stamps[1:]))) if cav else []
        if any(len(s) != len(common) for s in stamps):
            issues.append(f"{sc}: per-CAV stamps {[len(s) for s in stamps]}, common {len(common)}")
        gaps = [(a, b) for a, b in zip(common, common[1:]) if int(b) - int(a) != 2]
        if gaps:  # ts is an index into common[p::2]; a missing stamp would break the 0.2 s spacing
            issues.append(f"{sc}: stamp gaps {gaps[:5]} ({len(gaps)} total)")
        for p in (0, 1):
            S = BASE[split] + 2 * si + p
            smap[S] = {"scenario": sc, "phase": p, "cav_ids": cav, "stamps": common[p::2], "converted": p in phases}
        for p in phases:
            S = BASE[split] + 2 * si + p
            for t, st in enumerate(common[p::2]):
                info = {"token": f"opv2v_{split}_{sc}_{st}", "sample_token": f"opv2v_{split}_{sc}_{st}",
                        "timestamp": int(st) * 50000, "agent_num": len(cav)}
                for k, c in enumerate(cav, 1):
                    y = load_yaml(os.path.join(d, c, st + ".yaml"))
                    dst = f"{DST}/sweeps/LIDAR_TOP_id_{k}/scene_{S}_{t:06d}.pcd.bin".replace("\\", "/")
                    info[f"lidar_path_{k}"] = dst
                    info[f"lidar_pose_{k}"] = x_to_world(y["lidar_pose"])
                    info[f"labels_{k}"] = labels(y)
                    jobs.append((os.path.join(d, c, st + ".pcd"), dst))
                infos.append(info)
        log(split, sc, "cav", len(cav), "stamps", len(common))
    os.makedirs(os.path.join(DST, "infos"), exist_ok=True)
    with open(os.path.join(DST, "infos", f"opv2v_infos_{split}.pkl"), "wb") as f:
        pickle.dump(infos, f)
    json.dump({"base": BASE[split], "scenes": smap, "issues": issues},
              open(os.path.join(DST, "infos", f"opv2v_map_{split}.json"), "w"), indent=1)
    log(split, "infos", len(infos), "scenarios", len(scen), "pcd jobs", len(jobs), "issues", len(issues))
    if infos_only:
        return
    npts = []
    with Pool(workers) as pool:
        for k, n in enumerate(pool.imap_unordered(convert_pcd, jobs, chunksize=8), 1):
            npts.append(n)
            if k % 2000 == 0:
                log(split, "pcd", k, "/", len(jobs))
    nz = [n for n in npts if n]
    log(split, "pcd done", len(jobs), "new", len(nz), "points/frame mean", int(np.mean(nz)) if nz else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--infos-only", action="store_true")
    ap.add_argument("--src", required=True, help="OPV2V root with train/ validate/ test/")
    ap.add_argument("--dst", required=True, help="output root (infos/, sweeps/)")
    a = ap.parse_args()
    SRC, DST = a.src, a.dst
    for s in a.splits:
        build(s, a.workers, a.infos_only)
    log("all done")
