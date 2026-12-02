"""KA-CoP M1: kinematic single-agent detector (two-frame PointPillars + velocity + heteroscedastic uncertainty).

Each vehicle runs one copy. Input = current sweep + previous sweep (0.2 s earlier) aligned into the current lidar frame
with a time channel (0 for current, 0.2 for previous). Output per box: x y z h w l yaw (lidar frame, 'hwl'), vx vy (m/s,
lidar frame), score, and Laplace scales for x, y, yaw, vx, vy.
"""
import os, sys, math, random
from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import paths
paths.setup()

from opencood.data_utils.datasets.basedataset.v2xsim_basedataset import V2XSIMBaseDataset
from opencood.utils.pcd_utils import mask_points_by_range, mask_ego_points, shuffle_points
from opencood.utils.transformation_utils import tfm_to_pose
from opencood.utils.box_overlaps import bbox_overlaps
from opencood.utils import box_utils
from opencood.utils.common_utils import limit_period
from opencood.data_utils.post_processor.voxel_postprocessor import VoxelPostprocessor
from opencood.models.sub_modules.pillar_vfe import PillarVFE
from opencood.models.sub_modules.point_pillar_scatter import PointPillarScatter
from opencood.models.sub_modules.base_bev_backbone import BaseBEVBackbone
from opencood.models.sub_modules.downsample_conv import DownsampleConv
from opencood.loss.point_pillar_loss import PointPillarLoss

DT = 0.2  # V2X-Sim 2.0 frame interval (5 Hz)
NPF = 5   # x y z intensity dt


# ----------------------------------------------------------------------------------------------------------------
# ground-truth tracks and velocities
# ----------------------------------------------------------------------------------------------------------------
def build_tracks(infos, frame_key):
    """(scene, ts) -> {object_id: global xyz} from the union of all agents' labels."""
    tracks = {}
    for i, info in enumerate(infos):
        d = {}
        for a in range(1, info['agent_num'] + 1):
            lab = info[f'labels_{a}']
            for oid, b in zip(lab['gt_object_ids'].tolist(), lab['gt_boxes_global']):
                d[int(oid)] = np.asarray(b[:3], dtype=np.float64)
        tracks[frame_key[i]] = d
    return tracks


def global_velocity(tracks, scene, ts, oid):
    """Central difference (one-sided at track ends). Returns (v_xyz or None)."""
    prv = tracks.get((scene, ts - 1), {}).get(oid)
    nxt = tracks.get((scene, ts + 1), {}).get(oid)
    cur = tracks.get((scene, ts), {}).get(oid)
    if prv is not None and nxt is not None:
        return (nxt - prv) / (2 * DT)
    if nxt is not None and cur is not None:
        return (nxt - cur) / DT
    if prv is not None and cur is not None:
        return (cur - prv) / DT
    return None


# ----------------------------------------------------------------------------------------------------------------
# dataset
# ----------------------------------------------------------------------------------------------------------------
class M1Dataset(V2XSIMBaseDataset):
    """One sample = (frame, agent). Train: all agents of all frames. Eval: selectable agents."""

    def __init__(self, params, train=True, agents='all'):
        super().__init__(params, visualize=False, train=train)
        self.frame_index_build()
        self.tracks = build_tracks(self.dataset_info_pkl, self.frame_key)
        self.samples = []
        for i, info in enumerate(self.dataset_info_pkl):
            ids = range(1, info['agent_num'] + 1) if agents == 'all' else [1]
            self.samples += [(i, a) for a in ids]
        pp = params['preprocess']
        self.lidar_range = pp['cav_lidar_range']
        self.voxel_size = pp['args']['voxel_size']
        self.max_pts = pp['args']['max_points_per_voxel']
        self.max_vox = pp['args']['max_voxel_train'] if train else pp['args']['max_voxel_test']
        self.anchor_box = self.post_processor.generate_anchor_box()
        km = params.get('kacop_m1', {})
        self.use_prev = km.get('two_frame', True)
        self.n_frames = km.get('n_frames', 2) if self.use_prev else 1
        self._gen = None

    def frame_index_build(self):
        if not hasattr(self, 'frame_key'):
            self._build_time_index()

    def __len__(self):
        return len(self.samples)

    # spconv generator is not picklable; build lazily per worker
    def __getstate__(self):
        d = self.__dict__.copy(); d['_gen'] = None
        d.pop('pre_processor', None)
        return d

    def voxelize(self, pts):
        if self._gen is None:
            from spconv.utils import Point2VoxelCPU3d
            self._gen = Point2VoxelCPU3d(vsize_xyz=self.voxel_size, coors_range_xyz=self.lidar_range,
                                         max_num_points_per_voxel=self.max_pts, num_point_features=NPF,
                                         max_num_voxels=self.max_vox)
        from cumm import tensorview as tv
        v, c, n = self._gen.point_to_voxel(tv.from_numpy(np.ascontiguousarray(pts, dtype=np.float32)))
        return {'voxel_features': v.numpy(), 'voxel_coords': c.numpy(), 'voxel_num_points': n.numpy()}

    def load(self, path):
        return np.fromfile(self._remap(path), dtype=np.float32).reshape(-1, 5)[:, :4]

    def item_points(self, i, a):
        """Current sweep + (n_frames-1) previous sweeps aligned to the current lidar frame, time channel k*DT.
        Missing earlier frames are filled with the earliest available frame (the current one at scene start)."""
        info = self.dataset_info_pkl[i]
        pose_t = info[f'lidar_pose_{a}']
        cur = mask_ego_points(self.load(info[f'lidar_path_{a}']))
        out = [np.hstack([cur, np.zeros((len(cur), 1), np.float32)])]
        if not self.use_prev:
            return out[0], pose_t, False
        has_prev = False
        last = cur
        for kk in range(1, self.n_frames):
            j, k = self.delayed_index(i, kk)
            info_p = self.dataset_info_pkl[j]
            if k == kk and a <= info_p['agent_num']:
                prev = mask_ego_points(self.load(info_p[f'lidar_path_{a}']))
                T = np.linalg.solve(pose_t, info_p[f'lidar_pose_{a}'])  # prev lidar -> current lidar
                xyz = prev[:, :3] @ T[:3, :3].T + T[:3, 3]
                last = np.hstack([xyz, prev[:, 3:4]]).astype(np.float32)
                if kk == 1:
                    has_prev = True
            out.append(np.hstack([last, np.full((len(last), 1), DT * kk, np.float32)]))
        return np.vstack(out), pose_t, has_prev

    def item_labels(self, i, a, cur_pts):
        info = self.dataset_info_pkl[i]
        lab = info[f'labels_{a}']
        cav = [{'params': {'vehicles': lab['gt_boxes_global'], 'object_ids': lab['gt_object_ids'].tolist()},
                'lidar_np': cur_pts}]
        centers, mask, ids = self.post_processor.generate_object_center_v2x(cav, tfm_to_pose(info[f'lidar_pose_{a}']))
        n = int(mask.sum())
        R = info[f'lidar_pose_{a}'][:3, :3]
        scene, ts = self.frame_key[i]
        vel = np.zeros((len(mask), 2), np.float32); vmask = np.zeros(len(mask), np.float32)
        for k, oid in enumerate(ids):
            vg = global_velocity(self.tracks, scene, ts, int(oid))
            if vg is not None:
                vel[k] = (R.T @ vg)[:2]
                vmask[k] = 1
        return centers, mask, ids, vel, vmask

    def augment_np(self, pts, boxes, vel, n):
        # flip along x (y -> -y), rotation about z, global scaling (same ranges as the CoAlign yaml)
        if random.random() < 0.5:
            pts[:, 1] *= -1; boxes[:n, 1] *= -1; boxes[:n, 6] *= -1; vel[:n, 1] *= -1
        th = random.uniform(-math.pi / 4, math.pi / 4)
        c, s = math.cos(th), math.sin(th)
        Rz = np.array([[c, -s], [s, c]], np.float32)
        pts[:, :2] = pts[:, :2] @ Rz.T
        boxes[:n, :2] = boxes[:n, :2] @ Rz.T
        boxes[:n, 6] += th
        vel[:n] = vel[:n] @ Rz.T
        sc = random.uniform(0.95, 1.05)
        pts[:, :3] *= sc; boxes[:n, :6] *= sc; vel[:n] *= sc
        return pts, boxes, vel

    def __getitem__(self, idx):
        i, a = self.samples[idx]
        pts, pose_t, has_prev = self.item_points(i, a)
        cur = pts[pts[:, 4] == 0][:, :4]
        centers, mask, ids, vel, vmask = self.item_labels(i, a, cur)
        n = int(mask.sum())
        if self.train:
            pts = shuffle_points(pts)
            pts, centers, vel = self.augment_np(pts, centers.astype(np.float32), vel, n)
            keep = box_utils.mask_boxes_outside_range_numpy(centers[:n], self.lidar_range, order='hwl', return_mask=True)[1]
            sel = np.where(keep)[0]
            c2 = np.zeros_like(centers); v2 = np.zeros_like(vel); vm2 = np.zeros_like(vmask); m2 = np.zeros_like(mask)
            c2[:len(sel)] = centers[sel]; v2[:len(sel)] = vel[sel]; vm2[:len(sel)] = vmask[sel]; m2[:len(sel)] = 1
            centers, vel, vmask, mask = c2, v2, vm2, m2
            ids = [ids[k] for k in sel]
        pts = mask_points_by_range(pts, self.lidar_range)
        label = gen_label_vel(self.post_processor, centers, mask, self.anchor_box, vel, vmask)
        scene, ts = self.frame_key[i]
        return {'processed_lidar': self.voxelize(pts), 'label_dict': label,
                'object_bbx_center': centers.astype(np.float32), 'object_bbx_mask': mask.astype(np.float32),
                'object_vel': vel, 'object_vel_mask': vmask, 'object_ids': ids,
                'meta': {'frame': i, 'agent': a, 'scene': scene, 'ts': ts, 'has_prev': has_prev,
                         'pose': pose_t.astype(np.float64)}}

    @staticmethod
    def collate(batch):
        vf, vc, vn = [], [], []
        for b, s in enumerate(batch):
            p = s['processed_lidar']
            vf.append(p['voxel_features']); vn.append(p['voxel_num_points'])
            vc.append(np.pad(p['voxel_coords'], ((0, 0), (1, 0)), constant_values=b))
        out = {'processed_lidar': {'voxel_features': torch.from_numpy(np.concatenate(vf)),
                                   'voxel_coords': torch.from_numpy(np.concatenate(vc)),
                                   'voxel_num_points': torch.from_numpy(np.concatenate(vn))},
               'label_dict': {k: torch.from_numpy(np.stack([s['label_dict'][k] for s in batch])).float()
                              for k in batch[0]['label_dict']},
               'object_bbx_center': torch.from_numpy(np.stack([s['object_bbx_center'] for s in batch])),
               'object_bbx_mask': torch.from_numpy(np.stack([s['object_bbx_mask'] for s in batch])),
               'object_vel': torch.from_numpy(np.stack([s['object_vel'] for s in batch])),
               'object_vel_mask': torch.from_numpy(np.stack([s['object_vel_mask'] for s in batch])),
               'object_ids': [s['object_ids'] for s in batch],
               'meta': [s['meta'] for s in batch]}
        return out


def gen_label_vel(pp, gt_box_center, masks, anchors, vel, vmask):
    """VoxelPostprocessor.generate_label plus per-anchor velocity targets for positive anchors."""
    feature_map_shape = anchors.shape[:2]
    A = pp.anchor_num
    anchors = anchors.reshape(-1, 7)
    anchors_d = np.sqrt(anchors[:, 4] ** 2 + anchors[:, 5] ** 2)
    pos = np.zeros((*feature_map_shape, A)); neg = np.zeros((*feature_map_shape, A))
    targets = np.zeros((*feature_map_shape, A * 7))
    vt = np.zeros((*feature_map_shape, A * 2)); vw = np.zeros((*feature_map_shape, A))
    valid = gt_box_center[masks == 1]
    if len(valid) == 0:
        neg[:] = 1
        return {'pos_equal_one': pos, 'neg_equal_one': neg, 'targets': targets, 'vel_targets': vt, 'vel_weight': vw}
    gt_c = box_utils.boxes_to_corners_3d(valid, pp.params['order'])
    an_c = box_utils.boxes_to_corners_3d(anchors, order=pp.params['order'])
    iou = bbox_overlaps(np.ascontiguousarray(box_utils.corner2d_to_standup_box(an_c)).astype(np.float32),
                        np.ascontiguousarray(box_utils.corner2d_to_standup_box(gt_c)).astype(np.float32))
    id_highest = np.argmax(iou.T, axis=1); id_highest_gt = np.arange(iou.T.shape[0])
    m = iou.T[id_highest_gt, id_highest] > 0
    id_highest, id_highest_gt = id_highest[m], id_highest_gt[m]
    id_pos, id_pos_gt = np.where(iou > pp.params['target_args']['pos_threshold'])
    id_neg = np.where(np.sum(iou < pp.params['target_args']['neg_threshold'], axis=1) == iou.shape[1])[0]
    id_pos = np.concatenate([id_pos, id_highest]); id_pos_gt = np.concatenate([id_pos_gt, id_highest_gt])
    id_pos, index = np.unique(id_pos, return_index=True); id_pos_gt = id_pos_gt[index]
    ix, iy, iz = np.unravel_index(id_pos, (*feature_map_shape, A))
    pos[ix, iy, iz] = 1
    g = gt_box_center[id_pos_gt]; an = anchors[id_pos]
    targets[ix, iy, iz * 7] = (g[:, 0] - an[:, 0]) / anchors_d[id_pos]
    targets[ix, iy, iz * 7 + 1] = (g[:, 1] - an[:, 1]) / anchors_d[id_pos]
    targets[ix, iy, iz * 7 + 2] = (g[:, 2] - an[:, 2]) / an[:, 3]
    targets[ix, iy, iz * 7 + 3] = np.log(g[:, 3] / an[:, 3])
    targets[ix, iy, iz * 7 + 4] = np.log(g[:, 4] / an[:, 4])
    targets[ix, iy, iz * 7 + 5] = np.log(g[:, 5] / an[:, 5])
    targets[ix, iy, iz * 7 + 6] = g[:, 6] - an[:, 6]
    vt[ix, iy, iz * 2] = vel[id_pos_gt, 0]
    vt[ix, iy, iz * 2 + 1] = vel[id_pos_gt, 1]
    vw[ix, iy, iz] = vmask[id_pos_gt]
    nx, ny, nz = np.unravel_index(id_neg, (*feature_map_shape, A)); neg[nx, ny, nz] = 1
    hx, hy, hz = np.unravel_index(id_highest, (*feature_map_shape, A)); neg[hx, hy, hz] = 0
    return {'pos_equal_one': pos, 'neg_equal_one': neg, 'targets': targets, 'vel_targets': vt, 'vel_weight': vw}


# ----------------------------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------------------------
SPD_EDGES = [0.0, 0.5, 2.0, 4.0, 7.0, 10.0, 14.0, 18.0, 26.0]  # speed bins (last bin 18+; 26 only sets its width)
SPD_C = [(a + b) / 2 for a, b in zip(SPD_EDGES[:-1], SPD_EDGES[1:])]
SPD_W = [b - a for a, b in zip(SPD_EDGES[:-1], SPD_EDGES[1:])]
NB = len(SPD_C)


class KinematicPointPillar(nn.Module):
    N_UNC = 5  # log Laplace scale for x, y, yaw, vx, vy

    def __init__(self, args):
        super().__init__()
        A = args['anchor_number']
        self.A = A
        self.pillar_vfe = PillarVFE(args['pillar_vfe'], num_point_features=NPF, voxel_size=args['voxel_size'],
                                    point_cloud_range=args['lidar_range'])
        self.scatter = PointPillarScatter(args['point_pillar_scatter'])
        self.backbone = BaseBEVBackbone(args['base_bev_backbone'], 64)
        self.shrink_conv = DownsampleConv(args['shrink_header'])
        ch = args['shrink_header']['dim'][-1]
        self.cls_head = nn.Conv2d(ch, A, 1)
        self.reg_head = nn.Conv2d(ch, 7 * A, 1)
        self.dir_head = nn.Conv2d(ch, args['dir_args']['num_bins'] * A, 1)
        self.vel_mode = args.get('vel_branch', '1x1')
        if self.vel_mode in ('deep', 'bins'):  # 'deep': two 3x3 conv layers before the 1x1 output; 'bins': binned speed
            last = nn.Conv2d(128, (2 + 2 * NB) * A if self.vel_mode == 'bins' else 2 * A, 1)
            self.vel_head = nn.Sequential(nn.Conv2d(ch, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                                          nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), last)
        else:
            last = self.vel_head = nn.Conv2d(ch, 2 * A, 1)
        self.unc_head = nn.Conv2d(ch, self.N_UNC * A, 1)
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        if self.vel_mode == 'bins':
            nn.init.normal_(last.weight, std=0.01)  # direction channels need a non-degenerate start
            self.register_buffer('spd_c', torch.tensor(SPD_C)); self.register_buffer('spd_w', torch.tensor(SPD_W))
        nn.init.zeros_(self.unc_head.weight); nn.init.zeros_(self.unc_head.bias)

    def features(self, data_dict):
        bd = {'voxel_features': data_dict['processed_lidar']['voxel_features'],
              'voxel_coords': data_dict['processed_lidar']['voxel_coords'],
              'voxel_num_points': data_dict['processed_lidar']['voxel_num_points']}
        bd = self.pillar_vfe(bd); bd = self.scatter(bd); bd = self.backbone(bd)
        return self.shrink_conv(bd['spatial_features_2d'])

    def heads(self, f):
        out = {'cls_preds': self.cls_head(f), 'reg_preds': self.reg_head(f), 'dir_preds': self.dir_head(f),
               'unc_preds': self.unc_head(f)}
        if self.vel_mode == 'bins':
            raw = self.vel_head(f)
            B, _, H, W = raw.shape
            r = raw.float().reshape(B, self.A, 2 + 2 * NB, H, W)
            d = r[:, :, :2]; lg = r[:, :, 2:2 + NB]; rs = r[:, :, 2 + NB:]
            k = lg.argmax(2, keepdim=True)
            spd = self.spd_c[k.squeeze(2)] + torch.gather(rs, 2, k).squeeze(2) * self.spd_w[k.squeeze(2)]
            dirn = d / (d.norm(dim=2, keepdim=True) + 1e-3)
            out['vel_preds'] = (dirn * spd.clamp(min=0).unsqueeze(2)).reshape(B, 2 * self.A, H, W)
            out['vel_aux'] = raw
        else:
            out['vel_preds'] = self.vel_head(f)
        return out

    def forward(self, data_dict):
        return self.heads(self.features(data_dict))


class KinematicLoss(nn.Module):
    """PointPillar loss + smooth-L1 velocity + Laplace NLL for (x, y, yaw, vx, vy) with detached means."""

    def __init__(self, loss_args, vel_weight=0.2, unc_weight=0.05, vel_loss='smoothl1', speed_weight=False):
        super().__init__()
        self.base = PointPillarLoss(loss_args)
        self.vw, self.uw = vel_weight, unc_weight
        self.vel_loss_type, self.speed_weight = vel_loss, speed_weight
        self.loss_dict = {}

    def forward(self, out, tgt, anchors_d=None):
        B = tgt['pos_equal_one'].shape[0]
        base = self.base(out, tgt)
        A = tgt['pos_equal_one'].shape[-1]
        vp = out['vel_preds'].permute(0, 2, 3, 1).reshape(B, -1, 2)
        vt = tgt['vel_targets'].reshape(B, -1, 2)
        w = tgt['vel_weight'].reshape(B, -1)
        nrm = torch.clamp(w.sum(), min=1.0)
        d = (vp - vt).abs()
        if self.vel_loss_type == 'bins':  # CE over speed bins + in-bin residual L1 + direction L1
            raw = out['vel_aux'].float().permute(0, 2, 3, 1).reshape(B, -1, 2 + 2 * NB)
            spd = vt.norm(dim=-1)
            edges = torch.tensor(SPD_EDGES[1:-1], device=vt.device)
            kb = torch.bucketize(spd, edges)
            ce = F.cross_entropy(raw[..., 2:2 + NB].reshape(-1, NB), kb.reshape(-1), reduction='none').reshape(kb.shape)
            c = torch.tensor(SPD_C, device=vt.device)[kb]; wd = torch.tensor(SPD_W, device=vt.device)[kb]
            rr = torch.gather(raw[..., 2 + NB:], -1, kb.unsqueeze(-1)).squeeze(-1)
            rl = (rr - (spd - c) / wd).abs()
            dd = raw[..., :2]; dn = dd / (dd.norm(dim=-1, keepdim=True) + 1e-3)
            mv = (spd > 0.5).float()
            dl = (dn - vt / spd.clamp(min=1e-3).unsqueeze(-1)).abs().sum(-1) * mv
            vl = ce + rl + dl
        elif self.vel_loss_type == 'l1':
            vl = d.sum(-1)
        else:
            vl = torch.where(d < 1.0, 0.5 * d ** 2, d - 0.5).sum(-1)
        ws = w
        if self.speed_weight:  # up-weight fast targets, w = min(1 + |v|/4, 5)
            ws = w * torch.clamp(1 + vt.norm(dim=-1) / 4, max=5.0)
        vel_loss = (vl * ws).sum() / nrm
        # uncertainty: residuals in metres / rad / m/s, means detached
        pos = tgt['pos_equal_one'].reshape(B, -1)
        up = out['unc_preds'].permute(0, 2, 3, 1).reshape(B, -1, 5)
        rp = out['reg_preds'].permute(0, 2, 3, 1).reshape(B, -1, 7).detach()
        rt = tgt['targets'].reshape(B, -1, 7)
        ad = anchors_d.reshape(1, -1) if anchors_d is not None else 1.0
        res = torch.stack([(rp[..., 0] - rt[..., 0]) * ad, (rp[..., 1] - rt[..., 1]) * ad,
                           torch.sin(rp[..., 6] - rt[..., 6]),
                           vp[..., 0].detach() - vt[..., 0], vp[..., 1].detach() - vt[..., 1]], -1).abs()
        s = up.clamp(-6, 4)
        nll = res * torch.exp(-s) + s
        mask = torch.stack([pos, pos, pos, w, w], -1)
        unc_loss = (nll * mask).sum() / torch.clamp(pos.sum(), min=1.0)
        total = base + self.vw * vel_loss + self.uw * unc_loss
        self.loss_dict = {'base': float(base), 'vel': float(vel_loss), 'unc': float(unc_loss)}
        return total


# ----------------------------------------------------------------------------------------------------------------
# decoding: boxes + velocity + uncertainty per frame
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def decode(out, anchor_box, params, score_thr=0.1, nms_thr=0.15, top_k=100):
    """Returns list (per batch item) of dicts with numpy arrays: boxes (N,7 hwl), vel (N,2), score (N,), unc (N,5)."""
    B = out['cls_preds'].shape[0]
    A = out['cls_preds'].shape[1]
    anchors = torch.as_tensor(anchor_box, device=out['cls_preds'].device).float()
    prob = torch.sigmoid(out['cls_preds'].float().permute(0, 2, 3, 1)).reshape(B, -1)
    boxes = VoxelPostprocessor.delta_to_boxes3d(out['reg_preds'].float(), anchors)
    vel = out['vel_preds'].float().permute(0, 2, 3, 1).reshape(B, -1, 2)
    unc = torch.exp(out['unc_preds'].float().permute(0, 2, 3, 1).reshape(B, -1, 5).clamp(-6, 4))
    dirp = out['dir_preds'].float().permute(0, 2, 3, 1).reshape(B, -1, 2)
    dir_offset = params['dir_args']['dir_offset']; period = 2 * np.pi / params['dir_args']['num_bins']
    res = []
    for b in range(B):
        m = prob[b] > score_thr
        if m.sum() > 300:  # pre-NMS top-k (python rotated NMS is quadratic)
            thr = torch.topk(prob[b], 300).values[-1]
            m = prob[b] >= torch.clamp(thr, min=score_thr)
        bx, sc, v, u = boxes[b][m], prob[b][m], vel[b][m], unc[b][m]
        if len(bx):
            lab = torch.max(dirp[b][m], dim=-1)[1]
            rot = limit_period(bx[:, 6] - dir_offset, 0, period)
            bx[:, 6] = limit_period(rot + dir_offset + period * lab.float(), 0.5, 2 * np.pi)
            corners = box_utils.boxes_to_corners_3d(bx, order='hwl')
            keep = box_utils.remove_large_pred_bbx(corners) & box_utils.remove_bbx_abnormal_z(corners)
            bx, sc, v, u, corners = bx[keep], sc[keep], v[keep], u[keep], corners[keep]
            k = box_utils.nms_rotated(corners, sc, nms_thr)
            k = k[:top_k] if len(k) else k
            bx, sc, v, u = bx[k], sc[k], v[k], u[k]
        res.append({'boxes': bx.cpu().numpy(), 'score': sc.cpu().numpy(), 'vel': v.cpu().numpy(), 'unc': u.cpu().numpy()})
    return res
