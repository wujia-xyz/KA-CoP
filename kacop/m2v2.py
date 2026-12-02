"""KA-CoP M2-v2: dense branch with an anisotropic age prior plus a verify-and-correct token branch.

Tokens (ego frame, extrapolated by age) carry longitudinal / lateral position stds from the freshness-accuracy law
    s_par^2  = s_par0^2 + age^2 s_spd^2 + 1/4 q_a age^4,      s_perp^2 = s_perp0^2 + age^2 s_vperp^2
(directions = token heading; scales from the calibrated M1 Laplace outputs). Dense branch: rasterised prior as in M2 (m2.py)
with separate longitudinal / lateral Gaussian widths and two log-sigma channels. Token branch: 7 x 5 bilinear samples of the
fused BEV features in the token frame over half-extents l/2 + min(2 s_par, 3) and w/2 + min(2 s_perp, 1.5), concatenated
with an attribute embedding; residual head (zero-init) and quality head = logit(score * p_fresh) + zero-init correction.
Output: dense decode U corrected tokens -> rotated NMS.
"""
import json, math, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from opencood.utils import box_utils
from opencood.utils.pcd_utils import mask_points_by_range, shuffle_points
from .m1 import DT
from .m2 import M2Dataset, KACoP, augment_all, laplace_var

PRIOR_CH_V2 = ['heat', 'dx', 'dy', 'logl', 'logw', 'sin2', 'cos2', 'vx', 'vy', 'age', 'logsig_l', 'logsig_w', 'count', 'score']
N_ATTR = 11  # age, s_par, s_perp, vstd, speed, score, hits, dist_sender, p_fresh, l, w
KAPPA = 2 * 0.7 / 1.7
_Z = np.random.default_rng(0).standard_normal((512, 2)).astype(np.float32)
VB = [0, 0.5, 3, 6, 10, 1e9]


def p_fresh_aniso(l, w, s_par, s_perp):
    if len(l) == 0:
        return np.zeros(0, np.float32)
    el = np.abs(_Z[None, :, 0] * s_par[:, None]); ew = np.abs(_Z[None, :, 1] * s_perp[:, None])
    return (np.clip(1 - el / l[:, None], 0, None) * np.clip(1 - ew / w[:, None], 0, None) >= KAPPA).mean(1).astype(np.float32)


def transform_tokens_v2(tok, T, age, q_a, calib, extrapolate=True, novel=None):
    """Returns dict of ego-frame token arrays after extrapolation by `age` s.
    novel (ablation): dict(par0, perp0, vms) -> the token carries box + score only: no velocity, no per-token
    uncertainty, no extrapolation; position variance = training-set mean position variance + (mean squared speed / 2) age^2
    on both axes (speed and direction unknown)."""
    n = len(tok['boxes'])
    if n == 0:
        z = np.zeros(0, np.float32)
        return {'boxes': np.zeros((0, 7), np.float32), 'vel': np.zeros((0, 2), np.float32), 'score': z, 's_par': z,
                's_perp': z, 'vstd': z, 'hits': z}
    b = tok['boxes'].astype(np.float32).copy()
    th_s = b[:, 6].copy()  # heading in sender frame
    R = T[:3, :3]
    b[:, :3] = b[:, :3] @ R.T + T[:3, 3]
    b[:, 6] += math.atan2(R[1, 0], R[0, 0])
    v = tok['vel'].astype(np.float32) @ R[:2, :2].T
    u = tok['unc'].astype(np.float64)
    tp = calib.get('tau_p', 1.0)
    tv = np.asarray(calib.get('tau_v', [1.0] * 5))[np.clip(np.searchsorted(VB, np.linalg.norm(tok['vel'], axis=1), side='right') - 1, 0, 4)]
    spx2, spy2 = tp ** 2 * laplace_var(u[:, 0]), tp ** 2 * laplace_var(u[:, 1])
    svx2, svy2 = tv ** 2 * laplace_var(u[:, 3]), tv ** 2 * laplace_var(u[:, 4])
    c2, s2 = np.cos(th_s) ** 2, np.sin(th_s) ** 2
    par0, perp0 = c2 * spx2 + s2 * spy2, s2 * spx2 + c2 * spy2
    vpar, vperp = c2 * svx2 + s2 * svy2, s2 * svx2 + c2 * svy2
    if extrapolate:
        b[:, :2] += v * age
        s_par2 = par0 + age ** 2 * vpar + 0.25 * q_a * age ** 4
        s_perp2 = perp0 + age ** 2 * vperp
    else:
        s_par2 = par0 + (np.linalg.norm(v, axis=1) * age) ** 2
        s_perp2 = perp0
    hits = tok['hits'].astype(np.float32) if 'hits' in tok else np.zeros(n, np.float32)
    if novel is not None:
        b = tok['boxes'].astype(np.float32).copy()
        b[:, :3] = b[:, :3] @ R.T + T[:3, 3]
        b[:, 6] += math.atan2(R[1, 0], R[0, 0])
        add = 0.5 * novel['vms'] * age ** 2
        z = np.zeros(n, np.float32)
        return {'boxes': b, 'vel': np.zeros((n, 2), np.float32), 'score': tok['score'].astype(np.float32),
                's_par': np.full(n, math.sqrt(novel['par0'] + add), np.float32), 's_perp': np.full(n, math.sqrt(novel['perp0'] + add), np.float32),
                'vstd': z, 'hits': hits}
    return {'boxes': b, 'vel': v, 'score': tok['score'].astype(np.float32), 's_par': np.sqrt(s_par2).astype(np.float32),
            's_perp': np.sqrt(s_perp2).astype(np.float32), 'vstd': np.sqrt(0.5 * (svx2 + svy2)).astype(np.float32), 'hits': hits}


def rasterize_v2(boxes, vel, score, s_par, s_perp, age, H, W, x0, y0, cell, aniso=True):
    P = np.zeros((len(PRIOR_CH_V2), H, W), np.float32)
    best = np.zeros((H, W), np.float32)
    for n in range(len(boxes)):
        x, y = boxes[n, 0], boxes[n, 1]
        w_, l_, th = boxes[n, 4], boxes[n, 5], boxes[n, 6]
        sp, sq = (s_par[n], s_perp[n]) if aniso else ((math.sqrt(0.5 * (s_par[n] ** 2 + s_perp[n] ** 2)),) * 2)
        sx = math.sqrt((l_ / 4) ** 2 + sp ** 2); sy = math.sqrt((w_ / 4) ** 2 + sq ** 2)
        c, s = math.cos(th), math.sin(th)
        r = 3.0 * max(sx, sy)
        ci0 = int(max(0, math.floor((x - r - x0) / cell))); ci1 = int(min(W - 1, math.ceil((x + r - x0) / cell)))
        ri0 = int(max(0, math.floor((y - r - y0) / cell))); ri1 = int(min(H - 1, math.ceil((y + r - y0) / cell)))
        if ci0 > ci1 or ri0 > ri1:
            continue
        xs = x0 + (np.arange(ci0, ci1 + 1) + 0.5) * cell
        ys = y0 + (np.arange(ri0, ri1 + 1) + 0.5) * cell
        dx = xs[None, :] - x; dy = ys[:, None] - y
        uu = c * dx + s * dy; vv = -s * dx + c * dy
        g = score[n] * np.exp(-0.5 * ((uu / sx) ** 2 + (vv / sy) ** 2))
        sub = (slice(ri0, ri1 + 1), slice(ci0, ci1 + 1))
        P[12][sub] += (g > 0.5 * score[n]).astype(np.float32)
        upd = g > best[sub]
        if not upd.any():
            continue
        best[sub] = np.where(upd, g, best[sub])
        vals = [None, -dx, -dy, math.log(l_), math.log(w_), math.sin(2 * th), math.cos(2 * th), vel[n, 0], vel[n, 1], age[n],
                math.log(sp + 1e-3), math.log(sq + 1e-3), None, score[n]]
        for ch, val in enumerate(vals):
            if val is None:
                continue
            arr = np.broadcast_to(np.asarray(val, np.float32), upd.shape)
            P[ch][sub] = np.where(upd, arr, P[ch][sub])
    P[0] = best
    return P


def wrap_half_pi(a):
    return (a + np.pi / 2) % np.pi - np.pi / 2


class M2v2Dataset(M2Dataset):
    """Train: every (frame, ego) pair per epoch; eval: ego = agent 1, fixed delay."""

    def __init__(self, params, tokens, train=True, delay=0, comm_range=None, calib=None):
        super().__init__(params, tokens, train=train, delay=delay, comm_range=comm_range)
        cfg = params.get('kacop_m2', {})
        self.aniso = cfg.get('aniso', True)
        self.calib = calib or {}
        self.novel = None
        if cfg.get('novel', False):  # constants fitted on the training tokens
            self.novel = json.load(open(cfg['novel_prior']))
        if train:
            self.pairs = [(i, a) for i in self.frames for a in range(1, self.dataset_info_pkl[i]['agent_num'] + 1)]
        else:
            self.pairs = [(i, 1) for i in self.frames]

    def __len__(self):
        return len(self.pairs)

    def collaborator_tokens_v2(self, i, ego):
        info = self.dataset_info_pkl[i]
        scene, ts = self.frame_key[i]
        pe = info[f'lidar_pose_{ego}']
        agents_in = [ego]
        parts = []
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
            t2 = {kx: tok[kx][sel] for kx in ('boxes', 'vel', 'score', 'unc') + (('hits',) if 'hits' in tok else ())}
            age = kk * DT
            d = transform_tokens_v2(t2, T, age, self.q_a, self.calib, self.extrapolate, self.novel)
            if self.drop > 0 and len(d['boxes']):
                keep = np.random.rand(len(d['boxes'])) >= self.drop
                d = {kx: vx[keep] for kx, vx in d.items()}
            d['age'] = np.full(len(d['boxes']), age, np.float32)
            d['dsend'] = np.linalg.norm(d['boxes'][:, :2] - T[:2, 3], axis=1).astype(np.float32) if len(d['boxes']) else np.zeros(0, np.float32)
            parts.append(d)
        keys = ('boxes', 'vel', 'score', 's_par', 's_perp', 'vstd', 'hits', 'age', 'dsend')
        if parts:
            out = {kx: np.concatenate([p[kx] for p in parts]) for kx in keys}
        else:
            out = {kx: np.zeros((0, 7) if kx == 'boxes' else ((0, 2) if kx == 'vel' else (0,)), np.float32) for kx in keys}
        return agents_in, out

    def match_tokens(self, tk, centers, n):
        """Hungarian on centre distance, gate max(1.5, 3 s_par). Returns matched GT index per token (-1 = none)."""
        m = np.full(len(tk['boxes']), -1, int)
        if len(tk['boxes']) == 0 or n == 0:
            return m
        C = np.linalg.norm(tk['boxes'][:, None, :2] - centers[None, :n, :2], axis=2)
        gate = np.maximum(1.5, 3 * tk['s_par'])[:, None]
        Cg = np.where(C <= gate, C, 1e6)
        ri, ci = linear_sum_assignment(Cg)
        for r_, c_ in zip(ri, ci):
            if Cg[r_, c_] < 1e6:
                m[r_] = c_
        return m

    def __getitem__(self, idx):
        from .m1 import gen_label_vel
        i, ego = self.pairs[idx]
        if ego > self.dataset_info_pkl[i]['agent_num']:
            ego = 1
        pts, pose_t, has_prev = self.item_points(i, ego)
        agents_in, tk = self.collaborator_tokens_v2(i, ego)
        centers, mask, ids, vel, vmask = self.gt_union(i, ego, agents_in)
        n = int(mask.sum())
        if self.train:
            pts = shuffle_points(pts)
            pts, centers, vel, tk['boxes'], tk['vel'] = augment_all(pts, centers, vel, n, tk['boxes'], tk['vel'])
            keep = box_utils.mask_boxes_outside_range_numpy(centers[:n], self.lidar_range, order='hwl', return_mask=True)[1]
            sel = np.where(keep)[0]
            c2 = np.zeros_like(centers); v2 = np.zeros_like(vel); vm2 = np.zeros_like(vmask); m2 = np.zeros_like(mask)
            c2[:len(sel)] = centers[sel]; v2[:len(sel)] = vel[sel]; vm2[:len(sel)] = vmask[sel]; m2[:len(sel)] = 1
            centers, vel, vmask, mask = c2, v2, vm2, m2
            ids = [ids[k] for k in sel]
            n = len(sel)
        n_sent = len(tk['boxes'])
        # tokens outside the ego range are dropped from both branches
        if len(tk['boxes']):
            kt = box_utils.mask_boxes_outside_range_numpy(tk['boxes'].copy(), self.lidar_range, order='hwl', return_mask=True)[1]
            tk = {kx: vx[kt] for kx, vx in tk.items()}
        pts = mask_points_by_range(pts, self.lidar_range)
        prior = rasterize_v2(tk['boxes'], tk['vel'], tk['score'], tk['s_par'], tk['s_perp'], tk['age'], self.H, self.W,
                             self.x0, self.y0, self.cell, self.aniso)
        label = gen_label_vel(self.post_processor, centers, mask, self.anchor_box, vel, vmask)
        b = tk['boxes']
        pf = p_fresh_aniso(b[:, 5], b[:, 4], tk['s_par'], tk['s_perp']) if len(b) else np.zeros(0, np.float32)
        tk['p_fresh'] = pf
        mt = self.match_tokens(tk, centers, n)
        tgt = np.zeros((len(b), 5), np.float32); gtb = np.zeros((len(b), 7), np.float32)
        for t_ in np.where(mt >= 0)[0]:
            g = centers[mt[t_]]; dx, dy = g[0] - b[t_, 0], g[1] - b[t_, 1]; c, s = math.cos(b[t_, 6]), math.sin(b[t_, 6])
            tgt[t_] = [(c * dx + s * dy) / b[t_, 5], (-s * dx + c * dy) / b[t_, 4], wrap_half_pi(g[6] - b[t_, 6]),
                       math.log(g[5] / b[t_, 5]), math.log(g[4] / b[t_, 4])]
            gtb[t_] = g
        tk['match'] = mt.astype(np.int64); tk['tgt_res'] = tgt; tk['gt_box'] = gtb
        scene, tsn = self.frame_key[i]
        return {'processed_lidar': self.voxelize(pts), 'label_dict': label, 'prior': prior,
                'object_bbx_center': centers.astype(np.float32), 'object_bbx_mask': mask.astype(np.float32),
                'object_vel': vel, 'object_vel_mask': vmask, 'object_ids': ids, 'tokens': tk,
                'meta': {'frame': i, 'agent': ego, 'scene': scene, 'ts': tsn, 'has_prev': has_prev,
                         'pose': pose_t.astype(np.float64), 'agents_in': agents_in, 'n_sent': n_sent}}

    @staticmethod
    def collate(batch):
        out = M2Dataset.collate(batch)
        Tm = max(1, max(len(s['tokens']['boxes']) for s in batch))
        B = len(batch)
        boxes = np.zeros((B, Tm, 7), np.float32); boxes[..., 3:6] = 1.0
        attr = np.zeros((B, Tm, N_ATTR), np.float32); sig = np.ones((B, Tm, 2), np.float32)
        prior_q = np.zeros((B, Tm), np.float32); mask = np.zeros((B, Tm), np.float32)
        match = -np.ones((B, Tm), np.int64); tgt = np.zeros((B, Tm, 5), np.float32); gtb = np.zeros((B, Tm, 7), np.float32)
        raw_score = np.zeros((B, Tm), np.float32)
        for bi, s in enumerate(batch):
            t = s['tokens']; k = len(t['boxes'])
            if k == 0:
                continue
            boxes[bi, :k] = t['boxes']; sig[bi, :k, 0] = t['s_par']; sig[bi, :k, 1] = t['s_perp']
            sp = np.linalg.norm(t['vel'], axis=1)
            attr[bi, :k] = np.stack([t['age'], t['s_par'], t['s_perp'], t['vstd'], sp / 10, t['score'], np.minimum(t['hits'], 20) / 10,
                                     t['dsend'] / 50, t['p_fresh'], t['boxes'][:, 5] / 4, t['boxes'][:, 4] / 2], 1)
            prior_q[bi, :k] = np.clip(t['score'] * t['p_fresh'], 1e-4, 1 - 1e-4)
            raw_score[bi, :k] = np.clip(t['score'], 1e-4, 1 - 1e-4)
            mask[bi, :k] = 1; match[bi, :k] = t['match']; tgt[bi, :k] = t['tgt_res']; gtb[bi, :k] = t['gt_box']
        out['tok'] = {k: torch.from_numpy(v) for k, v in dict(boxes=boxes, attr=attr, sig=sig, prior_q=prior_q, raw_score=raw_score,
                                                                mask=mask, match=match, tgt_res=tgt, gt_box=gtb).items()}
        return out


class TokenBranch(nn.Module):
    def __init__(self, ch, H, W, x0, y0, cell, fdim=64, adim=64, range_mode='sigma', quality_prior='pfresh'):
        super().__init__()
        self.red = nn.Sequential(nn.Conv2d(ch, fdim, 1), nn.BatchNorm2d(fdim), nn.ReLU())
        self.attr = nn.Sequential(nn.Linear(N_ATTR, adim), nn.ReLU(), nn.Linear(adim, adim), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(fdim * 35 + adim, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU())
        self.res = nn.Linear(256, 5); self.qual = nn.Linear(256, 1)
        for m in (self.res, self.qual):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.H, self.W, self.x0, self.y0, self.cell = H, W, x0, y0, cell
        self.range_mode, self.quality_prior = range_mode, quality_prior
        self.register_buffer('ul', torch.linspace(-1, 1, 7)); self.register_buffer('uw', torch.linspace(-1, 1, 5))

    def forward(self, f, tok):
        fr = self.red(f)  # B,C,H,W
        b = tok['boxes'].to(fr.dtype); B, T, _ = b.shape
        l, w, th = b[..., 5], b[..., 4], b[..., 6]
        if self.range_mode == 'sigma':
            hl = l / 2 + torch.clamp(2 * tok['sig'][..., 0], max=3.0); hw = w / 2 + torch.clamp(2 * tok['sig'][..., 1], max=1.5)
        else:
            hl = l / 2 + 1.5; hw = w / 2 + 0.75
        ol = hl[..., None, None] * self.ul[None, None, :, None]  # B,T,7,1
        ow = hw[..., None, None] * self.uw[None, None, None, :]  # B,T,1,5
        c, s = torch.cos(th)[..., None, None], torch.sin(th)[..., None, None]
        px = b[..., 0, None, None] + c * ol - s * ow
        py = b[..., 1, None, None] + s * ol + c * ow
        gx = (px - self.x0) / (self.W * self.cell) * 2 - 1; gy = (py - self.y0) / (self.H * self.cell) * 2 - 1
        grid = torch.stack([gx, gy], -1).reshape(B, T, 35, 2)
        smp = F.grid_sample(fr, grid.to(fr.dtype), mode='bilinear', align_corners=False)  # B,C,T,35
        smp = smp.permute(0, 2, 1, 3).reshape(B, T, -1)
        h = self.mlp(torch.cat([smp, self.attr(tok['attr'].to(fr.dtype))], -1))
        q0 = tok['prior_q'] if self.quality_prior == 'pfresh' else tok['raw_score']
        return {'res': self.res(h), 'qual_logit': torch.logit(q0.float()) + self.qual(h).squeeze(-1).float()}


def apply_residual(boxes, res):
    """boxes (...,7 hwl), res (...,5) -> corrected boxes."""
    b = boxes.clone()
    c, s = torch.cos(boxes[..., 6]), torch.sin(boxes[..., 6])
    dl, dw = res[..., 0] * boxes[..., 5], res[..., 1] * boxes[..., 4]
    b[..., 0] = boxes[..., 0] + c * dl - s * dw
    b[..., 1] = boxes[..., 1] + s * dl + c * dw
    b[..., 6] = boxes[..., 6] + res[..., 2]
    b[..., 5] = boxes[..., 5] * torch.exp(res[..., 3].clamp(-1, 1))
    b[..., 4] = boxes[..., 4] * torch.exp(res[..., 4].clamp(-1, 1))
    return b


class KACoPv2(KACoP):
    def __init__(self, args, grid, prior_ch=len(PRIOR_CH_V2), emb=64, token_branch=True, range_mode='sigma', quality_prior='pfresh'):
        super().__init__(args, prior_ch=prior_ch, emb=emb)
        ch = args['shrink_header']['dim'][-1]
        self.token = TokenBranch(ch, *grid, range_mode=range_mode, quality_prior=quality_prior) if token_branch else None

    def forward(self, data_dict):
        f = self.ego.features(data_dict)
        p = self.prior_embed(data_dict['prior'].to(f.dtype))
        f = torch.relu(f + self.fuse(torch.cat([f, p], 1)))
        out = self.ego.heads(f)
        if self.token is not None:
            out.update(self.token(f, data_dict['tok']))
        return out


def bev_iou_pairs(a, b):
    """a, b: (N,7) numpy hwl boxes, paired. Rotated BEV IoU via shapely."""
    from opencood.utils import common_utils
    if len(a) == 0:
        return np.zeros(0, np.float32)
    ca = box_utils.boxes_to_corners_3d(torch.as_tensor(a, dtype=torch.float32), order='hwl').numpy()
    cb = box_utils.boxes_to_corners_3d(torch.as_tensor(b, dtype=torch.float32), order='hwl').numpy()
    pa, pb = common_utils.convert_format(ca), common_utils.convert_format(cb)
    out = np.zeros(len(a), np.float32)
    for k in range(len(a)):
        inter = pa[k].intersection(pb[k]).area
        out[k] = inter / max(pa[k].union(pb[k]).area, 1e-6)
    return out


def token_loss(out, tok, w_res=2.0, w_q=1.0):
    mask = tok['mask'] > 0; matched = (tok['match'] >= 0) & mask
    res = out['res'].float(); ql = out['qual_logit']
    if matched.any():
        l_res = F.l1_loss(res[matched], tok['tgt_res'][matched], reduction='mean')
    else:
        l_res = res.sum() * 0
    with torch.no_grad():
        q_t = torch.zeros_like(ql)
        if matched.any():
            corr = apply_residual(tok['boxes'][matched].float(), res[matched].detach())
            iou = bev_iou_pairs(corr.cpu().numpy(), tok['gt_box'][matched].cpu().numpy())
            q_t[matched] = torch.as_tensor(np.clip(2 * iou - 0.5, 0, 1), device=ql.device, dtype=ql.dtype)
    l_q = F.binary_cross_entropy_with_logits(ql[mask], q_t[mask], reduction='mean') if mask.any() else ql.sum() * 0
    return w_res * l_res + w_q * l_q, {'tok_res': float(l_res), 'tok_q': float(l_q)}
