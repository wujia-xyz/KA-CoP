"""Apply the KA-CoP changes to a CoAlign checkout (https://github.com/yifanlu0227/CoAlign, tested at commit 64d1987).
CoAlign is not redistributed here; this script edits your own copy in place (each anchor must match once; files already
carrying a KA-CoP edit are left alone).
  datasets/basedataset/v2xsim_basedataset.py  sweep paths resolved against KACOP_V2XSIM (or the config's kacop_data_roots),
                                              k-frame collaborator delay (time_delay), frame index by (scene, timestamp)
  datasets/__init__.py                        dataset classes built once at import (picklable for spawn workers)
  pre_processor/sp_voxel_preprocessor.py      picklable voxel generator (spawn workers)
  post_processor/base_postprocessor.py        device of the GT tensor
  utils/box_overlaps.py                       NumPy bbox_overlaps (no Cython build needed)
  open3d / pypcd imports made optional (only needed for visualisation and .pcd reading)
python tools/patch_coalign.py PATH/TO/CoAlign
"""
import re
import sys
from pathlib import Path

MARK = "KA-CoP"

V2XSIM_HELPERS = r'''    # ---- KA-CoP additions: data roots and k-frame collaborator delay ----
    # sweeps may live in several roots (KACOP_V2XSIM, separated by os.pathsep); each path resolves to the root that has it
    DATA_ROOTS = [p for p in os.environ.get('KACOP_V2XSIM', '').split(os.pathsep) if p]
    _path_cache = {}

    def _remap(self, p):
        rel = p.split('/sweeps/')[1]
        hit = V2XSIMBaseDataset._path_cache.get(rel)
        if hit is None:
            roots = self.params.get('kacop_data_roots', self.DATA_ROOTS)
            for r in roots:
                q = os.path.join(r, 'sweeps', rel)
                if os.path.exists(q):
                    hit = q
                    break
            if hit is None:
                raise FileNotFoundError(rel)
            V2XSIMBaseDataset._path_cache[rel] = hit
        return hit

    @staticmethod
    def _scene_ts(info):
        import re
        m = re.search(r'scene_(\d+)_(\d+)\.pcd', info['lidar_path_1'])
        return int(m.group(1)), int(m.group(2))

    def _build_time_index(self):
        self.frame_key = []
        self.key_to_idx = {}
        for i, info in enumerate(self.dataset_info_pkl):
            k = self._scene_ts(info)
            self.frame_key.append(k)
            self.key_to_idx[k] = i

    def delayed_index(self, idx, k):
        """Index of the frame k steps earlier in the same scene (clamped to the scene's first frame)."""
        scene, ts = self.frame_key[idx]
        for kk in range(k, -1, -1):
            j = self.key_to_idx.get((scene, ts - kk))
            if j is not None:
                return j, kk
        return idx, 0

    def sample_delay(self):
        """Per-collaborator delay in frames. params['time_delay'] may be an int or {'probs': [...]} (train)."""
        td = self.params.get('time_delay', 0)
        if isinstance(td, dict):
            return int(np.random.choice(len(td['probs']), p=td['probs']))
        return int(td)

    def reinitialize(self):
        if not hasattr(self, 'frame_key'):
            self._build_time_index()
'''

V2XSIM_DELAY = '''            params = OrderedDict(cav_content['params'])
            lidar_path = cav_content['lidar']
            delay = 0
            if not cav_content['ego']:
                k = self.sample_delay()
                if k > 0:
                    j, delay = self.delayed_index(idx, k)
                    info_d = self.dataset_info_pkl[j]
                    if f'lidar_path_{cav_id}' in info_d and cav_id <= info_d['agent_num']:
                        # stale sensor data + stale pose; labels stay at the ego capture time
                        lidar_path = self._remap(info_d[f'lidar_path_{cav_id}'])
                        params['lidar_pose'] = tfm_to_pose(info_d[f'lidar_pose_{cav_id}'])
                    else:
                        delay = 0
            params['delay_frames'] = delay
            data[f'{cav_id}']['params'] = params
'''

REGISTRY = '''
# KA-CoP: build every (fusion, dataset) class once at import time and expose it as a module-level
# name, so DataLoader workers on Windows (spawn) can pickle dataset instances.
_CLASSES = {}
for _f in ['late', 'intermediate', 'intermediate2stage', 'early']:
    for _d in ['opv2v', 'v2xsim', 'dairv2x', 'v2xset']:
        _cls = eval("get" + _f.capitalize() + "FusionDataset")(eval(_d.upper() + "BaseDataset"))
        _name = f"{_f.capitalize()}{_d.upper()}Dataset"
        _cls.__name__ = _cls.__qualname__ = _name
        _cls.__module__ = __name__
        globals()[_name] = _cls
        _CLASSES[(_f, _d)] = _cls

'''

PICKLE = '''    # KA-CoP: picklable for Windows spawn workers (drop the module ref and C++ generator, rebuild on load)
    def __getstate__(self):
        d = self.__dict__.copy()
        d.pop('tv', None)
        d.pop('voxel_generator', None)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        from cumm import tensorview as tv
        from spconv.utils import Point2VoxelCPU3d as VoxelGenerator
        self.tv = tv
        self.voxel_generator = VoxelGenerator(
            vsize_xyz=self.voxel_size, coors_range_xyz=self.lidar_range,
            max_num_points_per_voxel=self.max_points_per_voxel, num_point_features=4,
            max_num_voxels=self.max_voxels)

'''

BOX_OVERLAPS = '''# KA-CoP: NumPy drop-in for the upstream Cython bbox_overlaps (axis-aligned 2D IoU, +1 pixel convention).
import numpy as np


def bbox_overlaps(boxes, query_boxes):
    a = np.asarray(boxes, dtype=np.float32)
    b = np.asarray(query_boxes, dtype=np.float32)
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]) + 1
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]) + 1
    iw = np.maximum(iw, 0); ih = np.maximum(ih, 0)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0] + 1) * (a[:, 3] - a[:, 1] + 1)
    bb = (b[:, 2] - b[:, 0] + 1) * (b[:, 3] - b[:, 1] + 1)
    ua = aa[:, None] + bb[None, :] - inter
    return np.where(inter > 0, inter / np.maximum(ua, 1e-12), 0).astype(np.float32)
'''

EDITS = {
    "opencood/data_utils/datasets/basedataset/v2xsim_basedataset.py": [
        ("    def reinitialize(self):\n", V2XSIM_HELPERS),
        ("""                self.scene_database[i][cav_id]['lidar'] = \\
                    self.scene_database[i][cav_id]['lidar'].replace("/GPFS/rhome/yifanlu/workspace/dataset/v2xsim2-complete", "dataset/V2X-Sim-2.0")
""", """                self.scene_database[i][cav_id]['lidar'] = self._remap(
                    self.scene_database[i][cav_id]['lidar'])
"""),
        ("            data[f'{cav_id}']['params'] = cav_content['params']\n", V2XSIM_DELAY),
        ("            scan = np.fromfile(cav_content['lidar'], dtype='float32')\n",
         "            scan = np.fromfile(lidar_path, dtype='float32')\n"),
    ],
    "opencood/data_utils/datasets/__init__.py": [
        ("from opencood.data_utils.datasets.basedataset.v2xset_basedataset import V2XSETBaseDataset\n",
         "from opencood.data_utils.datasets.basedataset.v2xset_basedataset import V2XSETBaseDataset\n" + REGISTRY),
        ("""    fusion_dataset_func = "get" + fusion_name.capitalize() + "FusionDataset"
    fusion_dataset_func = eval(fusion_dataset_func)
    base_dataset_cls = dataset_name.upper() + "BaseDataset"
    base_dataset_cls = eval(base_dataset_cls)

    dataset = fusion_dataset_func(base_dataset_cls)(
""", "    dataset = _CLASSES[(fusion_name, dataset_name)](\n"),
    ],
    "opencood/data_utils/pre_processor/sp_voxel_preprocessor.py": [
        ("    def preprocess(self, pcd_np):\n", PICKLE + "    def preprocess(self, pcd_np):\n"),
    ],
    "opencood/data_utils/post_processor/base_postprocessor.py": [
        ("        gt_box3d_tensor = torch.from_numpy(gt_box3d_np).to(device=gt_box3d_list[0].device)\n",
         "        gt_box3d_tensor = torch.from_numpy(gt_box3d_np).to(device=gt_box3d_list.device)  # KA-CoP: safe when no GT\n"),
    ],
}


def read(p):
    raw = p.read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n"), "\r\n" in raw


def write(p, s, crlf):
    p.write_bytes((s.replace("\n", "\r\n") if crlf else s).encode("utf-8"))


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    root = Path(sys.argv[1])
    if not (root / "opencood").is_dir():
        raise SystemExit(f"{root} is not a CoAlign checkout (no opencood/)")
    for rel, pairs in EDITS.items():
        p = root / rel
        s, crlf = read(p)
        if MARK in s:
            print("already patched:", rel)
            continue
        for old, new in pairs:
            n = s.count(old)
            if n != 1:
                raise SystemExit(f"{rel}: anchor found {n} times (CoAlign version differs?): {old.strip()[:70]!r}")
            s = s.replace(old, new)
        write(p, s, crlf)
        print("patched:", rel)
    for p in sorted((root / "opencood").rglob("*.py")):
        s, crlf = read(p)
        t = re.sub(r"^import open3d as o3d$", "try:\n    import open3d as o3d\nexcept ImportError:\n    o3d = None", s, flags=re.M)
        t = re.sub(r"^from pypcd import pypcd$", "try:\n    from pypcd import pypcd\nexcept ImportError:\n    pypcd = None", t, flags=re.M)
        if t != s:
            write(p, t, crlf)
            print("optional open3d / pypcd import:", p.relative_to(root).as_posix())
    bo = root / "opencood" / "utils" / "box_overlaps.py"
    if not bo.exists():
        bo.write_text(BOX_OVERLAPS, encoding="utf-8")
        print("added: opencood/utils/box_overlaps.py")


if __name__ == "__main__":
    main()
