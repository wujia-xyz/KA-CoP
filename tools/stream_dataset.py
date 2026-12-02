"""Per-car ages and masks for KA-CoP's dataset (kacop.m2v2.M2v2Dataset), as a subclass. An instance carries
_v2_choice = (frame index, {agent: {"age": k, ...}}): the listed collaborators send their tokens of k frames before the ego
capture (same lookup, transform and extrapolation as the fixed-delay path), the other in-range collaborators send nothing
(masked). Without a choice for the frame, the fixed-delay method runs.
collaborator_tokens_v2 below is M2v2Dataset.collaborator_tokens_v2 with the two changes marked V2.
_v2_skew (s): clock skew, every sender's clock ahead by this much (0 by default): token age = kk*DT - skew; set on the instance
(pickled into the DataLoader workers)."""
import numpy as np
from kacop.m1 import DT
from kacop.m2v2 import M2v2Dataset, transform_tokens_v2


class M2v2DatasetV2(M2v2Dataset):
    _v2_choice = None
    _v2_skew = 0.0

    def collaborator_tokens_v2(self, i, ego):
        ch = self._v2_choice
        if ch is None or ch[0] != i:
            return super().collaborator_tokens_v2(i, ego)
        choice = ch[1]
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
            if a not in choice:                      # V2: masked in this frame
                continue
            k = int(choice[a]["age"])               # V2: this car's own age
            j, kk = self.delayed_index(i, k)
            tok = self.tokens.get((scene, ts - kk, a))
            info_j = self.dataset_info_pkl[j]
            if tok is None or a > info_j['agent_num']:
                continue
            T = np.linalg.solve(pe, info_j[f'lidar_pose_{a}'])
            sel = np.argsort(-tok['score'])[:self.max_tokens]
            t2 = {kx: tok[kx][sel] for kx in ('boxes', 'vel', 'score', 'unc') + (('hits',) if 'hits' in tok else ())}
            age = kk * DT - self._v2_skew            # skew 0.0: kk * DT exactly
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


def sched_choice_ka(rec):
    ch = {int(a): {"age": int(c["age"])} for a, c in rec["cars"].items() if c["status"] == "ok"}
    return ch, tuple(sorted((a, v["age"]) for a, v in ch.items()))
