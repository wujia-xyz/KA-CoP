"""KA-CoP M2: kinematic-age prior fusion at the ego vehicle.

Collaborator tokens (M1 outputs cached per (scene, ts, agent)) are delayed by k frames, transformed into the ego frame
at its capture time, extrapolated by their age with the token velocity, and rasterised into a BEV prior at the
detection-head resolution. Gaussian heat is shaped by box size plus the extrapolated position covariance
    sigma_p^2(age) = sigma_p0^2 + age^2 sigma_v^2 + 1/4 q_a age^4.
The prior is embedded and fused with the ego two-frame BEV features (M1 backbone) before the shared heads.
"""
import math, random
import numpy as np
import torch
import torch.nn as nn

from opencood.utils.transformation_utils import tfm_to_pose
from opencood.utils import box_utils
from opencood.utils.pcd_utils import mask_points_by_range, shuffle_points
from .m1 import M1Dataset, KinematicPointPillar, gen_label_vel, global_velocity, DT

PRIOR_CH = ['heat', 'dx', 'dy', 'logl', 'logw', 'sin2', 'cos2', 'vx', 'vy', 'age', 'logsig', 'count', 'score']
DELAY_PROBS = [0.4, 0.2, 0.15, 0.15, 0.05, 0.05]


def laplace_var(b):
    return 2.0 * b ** 2


def transform_tokens(tok, T, age, q_a, extrapolate=True):
    """tok: dict boxes (N,7 hwl), vel (N,2), score, unc (N,5 Laplace scales x,y,yaw,vx,vy) in sender frame.
    T: 4x4 sender(t-k) -> ego(t). Returns arrays in ego frame after extrapolation by `age` seconds."""
    b = tok['boxes'].astype(np.float32).copy()
    if len(b) == 0:
        return b, np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    R = T[:3, :3]
    b[:, :3] = b[:, :3] @ R.T + T[:3, 3]
    b[:, 6] += math.atan2(R[1, 0], R[0, 0])
    v = tok['vel'].astype(np.float32) @ R[:2, :2].T
    u = tok['unc'].astype(np.float32)
    var_p = laplace_var(u[:, 0]) + laplace_var(u[:, 1])
    var_v = laplace_var(u[:, 3]) + laplace_var(u[:, 4])
    if extrapolate:
        b[:, :2] += v * age
        var = 0.5 * var_p + age ** 2 * 0.5 * var_v + 0.25 * q_a * age ** 4
    else:
        var = 0.5 * var_p + (np.linalg.norm(v, axis=1) * age) ** 2  # unmodelled motion when not extrapolating
    return b, v, tok['score'].astype(np.float32), np.sqrt(var).astype(np.float32)


def rasterize(boxes, vel, score, sig, age, H, W, x0, y0, cell, shape_mode='cov', use_age=True, use_offset=True):
    """Draw tokens into a (C,H,W) prior. Grid row = y index, col = x index (anchor map layout)."""
    P = np.zeros((len(PRIOR_CH), H, W), np.float32)
    best = np.zeros((H, W), np.float32)
    for n in range(len(boxes)):
        x, y = boxes[n, 0], boxes[n, 1]
        h_, w_, l_, th = boxes[n, 3], boxes[n, 4], boxes[n, 5], boxes[n, 6]
        if shape_mode == 'fixed':
            sx = sy = 1.0; c, s = 1.0, 0.0
        else:
            s2 = sig[n] ** 2
            sx = math.sqrt((l_ / 4) ** 2 + s2); sy = math.sqrt((w_ / 4) ** 2 + s2)
            c, s = math.cos(th), math.sin(th)
        r = 3.0 * max(sx, sy)
        ci0 = int(max(0, math.floor((x - r - x0) / cell))); ci1 = int(min(W - 1, math.ceil((x + r - x0) / cell)))
        ri0 = int(max(0, math.floor((y - r - y0) / cell))); ri1 = int(min(H - 1, math.ceil((y + r - y0) / cell)))
        if ci0 > ci1 or ri0 > ri1:
            continue
        xs = x0 + (np.arange(ci0, ci1 + 1) + 0.5) * cell
        ys = y0 + (np.arange(ri0, ri1 + 1) + 0.5) * cell
        dx = xs[None, :] - x; dy = ys[:, None] - y
        u = c * dx + s * dy; v_ = -s * dx + c * dy
        g = score[n] * np.exp(-0.5 * ((u / sx) ** 2 + (v_ / sy) ** 2))
        sub = (slice(ri0, ri1 + 1), slice(ci0, ci1 + 1))
        P[11][sub] += (g > 0.5 * score[n]).astype(np.float32)
        upd = g > best[sub]
        if not upd.any():
            continue
        best[sub] = np.where(upd, g, best[sub])
        vals = [None, -dx if use_offset else 0 * dx, -dy if use_offset else 0 * dy, math.log(l_), math.log(w_),
                math.sin(2 * th), math.cos(2 * th), vel[n, 0], vel[n, 1], age[n] if use_age else 0.0,
                math.log(sig[n] + 1e-3), None, score[n]]
        for ch, val in enumerate(vals):
            if val is None:
                continue
            arr = np.broadcast_to(np.asarray(val, np.float32), upd.shape)
            P[ch][sub] = np.where(upd, arr, P[ch][sub])
    P[0] = best
    return P


class M2Dataset(M1Dataset):
    """One sample = (frame, ego agent). Train: random ego per frame + random delays; eval: ego = agent 1, fixed delay."""

    def __init__(self, params, tokens, train=True, delay=0, comm_range=None):
        super().__init__(params, train=train, agents='all')
        self.tokens = tokens
        self.delay = delay
        # comm range from the config (V2X-Sim 50 m, OPV2V 70 m); eval keeps agents 1..max_cav like the baselines' dataset
        self.comm_range = float(params.get('comm_range', 50.0)) if comm_range is None else comm_range
        self.max_agent = 10 ** 6 if train else int(params.get('train_params', {}).get('max_cav', 5))
        cfg = params.get('kacop_m2', {})
        self.q_a = cfg.get('q_a', 4.0)
        self.drop = cfg.get('token_drop', 0.1) if train else 0.0
        self.shape_mode = cfg.get('shape_mode', 'cov')
        self.use_age = cfg.get('use_age', True)
        self.use_offset = cfg.get('use_offset', True)
        self.extrapolate = cfg.get('extrapolate', True)
        self.delay_probs = cfg.get('delay_probs', DELAY_PROBS)
        self.max_tokens = cfg.get('max_tokens', 40)
        self.frames = list(range(len(self.dataset_info_pkl)))
        ar = params['postprocess']['anchor_args']
        lr = ar['cav_lidar_range']
        self.cell = params['preprocess']['args']['voxel_size'][0] * ar['feature_stride']
        self.W = int(round((lr[3] - lr[0]) / self.cell)); self.H = int(round((lr[4] - lr[1]) / self.cell))
        self.x0, self.y0 = lr[0], lr[1]

    def __len__(self):
        return len(self.frames)

    def gt_union(self, i, ego, agents):
        info = self.dataset_info_pkl[i]
        ref = tfm_to_pose(info[f'lidar_pose_{ego}'])
        out = {}
        for a in agents:
            lab = info[f'labels_{a}']
            cav = [{'params': {'vehicles': lab['gt_boxes_global'], 'object_ids': lab['gt_object_ids'].tolist()},
                    'lidar_np': None}]
            c, m, ids = self.post_processor.generate_object_center_v2x(cav, ref)
            for k, oid in enumerate(ids):
                out.setdefault(int(oid), c[k])
        ids = list(out.keys())
        centers = np.zeros((self.post_processor.params['max_num'], 7), np.float32)
        mask = np.zeros(self.post_processor.params['max_num'], np.float32)
        for k, oid in enumerate(ids[:len(mask)]):
            centers[k] = out[oid]; mask[k] = 1
        R = info[f'lidar_pose_{ego}'][:3, :3]
        scene, ts = self.frame_key[i]
        vel = np.zeros((len(mask), 2), np.float32); vm = np.zeros(len(mask), np.float32)
        for k, oid in enumerate(ids[:len(mask)]):
            vg = global_velocity(self.tracks, scene, ts, oid)
            if vg is not None:
                vel[k] = (R.T @ vg)[:2]; vm[k] = 1
        return centers, mask, ids[:len(mask)], vel, vm

    def collaborator_tokens(self, i, ego):
        info = self.dataset_info_pkl[i]
        scene, ts = self.frame_key[i]
        pe = info[f'lidar_pose_{ego}']
        agents_in = [ego]
        B, V, S, G, A = [], [], [], [], []
        for a in range(1, min(info['agent_num'], self.max_agent) + 1):
            if a == ego:
                continue
            pa = info[f'lidar_pose_{a}']
            if np.linalg.norm(pa[:2, 3] - pe[:2, 3]) > self.comm_range:
                continue
            agents_in.append(a)
            k = int(np.random.choice(len(self.delay_probs), p=self.delay_probs)) if self.train else self.delay
            j, kk = self.delayed_index(i, k)
            tok = self.tokens.get((scene, ts - kk, a))
            info_j = self.dataset_info_pkl[j]
            if tok is None or a > info_j['agent_num']:
                continue
            T = np.linalg.solve(pe, info_j[f'lidar_pose_{a}'])
            sel = np.argsort(-tok['score'])[:self.max_tokens]
            t2 = {kx: tok[kx][sel] for kx in ('boxes', 'vel', 'score', 'unc')}
            age = kk * DT
            b, v, s, g = transform_tokens(t2, T, age, self.q_a, self.extrapolate)
            if self.drop > 0 and len(b):
                keep = np.random.rand(len(b)) >= self.drop
                b, v, s, g = b[keep], v[keep], s[keep], g[keep]
            B.append(b); V.append(v); S.append(s); G.append(g); A.append(np.full(len(b), age, np.float32))
        cat = lambda L, d: np.concatenate(L) if L else np.zeros((0,) + d, np.float32)
        return agents_in, cat(B, (7,)), cat(V, (2,)), cat(S, ()), cat(G, ()), cat(A, ())

    def __getitem__(self, idx):
        i = self.frames[idx]
        info = self.dataset_info_pkl[i]
        ego = random.randint(1, info['agent_num']) if self.train else 1
        pts, pose_t, has_prev = self.item_points(i, ego)
        agents_in, tb, tv, ts_, tg, ta = self.collaborator_tokens(i, ego)
        centers, mask, ids, vel, vmask = self.gt_union(i, ego, agents_in)
        n = int(mask.sum())
        if self.train:
            pts = shuffle_points(pts)
            pts, centers, vel, tb, tv = augment_all(pts, centers, vel, n, tb, tv)
            keep = box_utils.mask_boxes_outside_range_numpy(centers[:n], self.lidar_range, order='hwl', return_mask=True)[1]
            sel = np.where(keep)[0]
            c2 = np.zeros_like(centers); v2 = np.zeros_like(vel); vm2 = np.zeros_like(vmask); m2 = np.zeros_like(mask)
            c2[:len(sel)] = centers[sel]; v2[:len(sel)] = vel[sel]; vm2[:len(sel)] = vmask[sel]; m2[:len(sel)] = 1
            centers, vel, vmask, mask = c2, v2, vm2, m2
            ids = [ids[k] for k in sel]
        pts = mask_points_by_range(pts, self.lidar_range)
        prior = rasterize(tb, tv, ts_, tg, ta, self.H, self.W, self.x0, self.y0, self.cell,
                          self.shape_mode, self.use_age, self.use_offset)
        label = gen_label_vel(self.post_processor, centers, mask, self.anchor_box, vel, vmask)
        scene, tsn = self.frame_key[i]
        return {'processed_lidar': self.voxelize(pts), 'label_dict': label, 'prior': prior,
                'object_bbx_center': centers.astype(np.float32), 'object_bbx_mask': mask.astype(np.float32),
                'object_vel': vel, 'object_vel_mask': vmask, 'object_ids': ids,
                'tokens': {'boxes': tb, 'vel': tv, 'score': ts_, 'sig': tg, 'age': ta},
                'meta': {'frame': i, 'agent': ego, 'scene': scene, 'ts': tsn, 'has_prev': has_prev,
                         'pose': pose_t.astype(np.float64), 'agents_in': agents_in}}

    @staticmethod
    def collate(batch):
        out = M1Dataset.collate(batch)
        out['prior'] = torch.from_numpy(np.stack([s['prior'] for s in batch]))
        out['tokens'] = [s['tokens'] for s in batch]
        return out


def augment_all(pts, boxes, vel, n, tb, tv):
    boxes = boxes.astype(np.float32); tb = tb.copy(); tv = tv.copy()
    if random.random() < 0.5:
        pts[:, 1] *= -1; boxes[:n, 1] *= -1; boxes[:n, 6] *= -1; vel[:n, 1] *= -1
        tb[:, 1] *= -1; tb[:, 6] *= -1; tv[:, 1] *= -1
    th = random.uniform(-math.pi / 4, math.pi / 4)
    c, s = math.cos(th), math.sin(th)
    Rz = np.array([[c, -s], [s, c]], np.float32)
    pts[:, :2] = pts[:, :2] @ Rz.T
    boxes[:n, :2] = boxes[:n, :2] @ Rz.T; boxes[:n, 6] += th; vel[:n] = vel[:n] @ Rz.T
    tb[:, :2] = tb[:, :2] @ Rz.T; tb[:, 6] += th; tv = tv @ Rz.T
    sc = random.uniform(0.95, 1.05)
    pts[:, :3] *= sc; boxes[:n, :6] *= sc; vel[:n] *= sc; tb[:, :6] *= sc; tv *= sc
    return pts, boxes, vel, tb, tv


class KACoP(nn.Module):
    """Ego M1 backbone + prior embedding + fusion convs + shared M1 heads."""

    def __init__(self, args, prior_ch=len(PRIOR_CH), emb=64):
        super().__init__()
        self.ego = KinematicPointPillar(args)
        ch = args['shrink_header']['dim'][-1]
        self.prior_embed = nn.Sequential(
            nn.Conv2d(prior_ch, emb, 3, padding=1), nn.BatchNorm2d(emb), nn.ReLU(),
            nn.Conv2d(emb, emb, 3, padding=1), nn.BatchNorm2d(emb), nn.ReLU())
        self.fuse = nn.Sequential(
            nn.Conv2d(ch + emb, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch))
        nn.init.zeros_(self.fuse[-1].weight); nn.init.zeros_(self.fuse[-1].bias)  # start as ego-only M1

    def forward(self, data_dict):
        f = self.ego.features(data_dict)
        p = self.prior_embed(data_dict['prior'].to(f.dtype))
        f = torch.relu(f + self.fuse(torch.cat([f, p], 1)))
        return self.ego.heads(f)
