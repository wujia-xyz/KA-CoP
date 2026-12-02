"""Streaming schedule with per-car ages.

Timing (deterministic, per scene): all agents capture at f*DT. A sender's frame-f message is ready at f*DT + c_send and goes
on one shared link of rate R: newest-only per sender (an older queued message is replaced by a newer one), senders served first
come first served by their oldest unsent message, messages older than 1.0 s dropped. The ego fuses frame f at
t_use = max(t_cap + c_ego, min(all frame-f messages arrived, t_cap + timeout)); the result is ready at t_out = t_use + c_fuse.
Senders of frame f: among the first max_cav agents (the ego, agent 1, counts), every agent except the ego within comm_range of
the ego (current poses). Other cars do not use the link, are not waited for and get no age.
Each sender is fused with its newest message (captured at g <= f) that arrived by t_use; ages may differ between cars. A sender
without an arrived message captured within 1 s (f - g <= 5 frames) is masked in frame f ('missing' / 'expired'); when every
sender is masked, the inference feeds no collaborator (the same model's ego-only output).
Packet loss p: each message is lost if u < p, with one sha1 draw per scene, frame timestamp and sender.
Record per frame: t_cap, t_use, t_out and, per sender, status, age, the capture timestamps of that sender's messages that arrived
by t_use (newest first, at most 8) and the arrival time of the newest one. validity=None keeps ages above 5.
python tools/stream_sched.py   (self-test on toy cases)
"""
import hashlib, json, math, os, pickle, re, sys
from pathlib import Path
import numpy as np

DT, KMAX, WINDOW = 0.2, 5, 1.0
INF = float("inf")


# ---------------------------------------------------------------- frames and sender sets
def load_frames(split):
    """Scenes of a split from the infos the evals use (KACOP_DATA=opv2v -> converted OPV2V infos). Returns {scene: [frame]}
    with frame = {i, scene, ts, n, xy: {agent: (x, y)}}; asserts consecutive timestamps (one per 0.2 s) in every scene."""
    from kacop import paths
    infos = pickle.load(open(paths.infos_pkl(split), "rb"))
    scenes = {}
    for i, inf in enumerate(infos):
        m = re.search(r"scene_(\d+)_(\d+)\.pcd", inf["lidar_path_1"].replace("\\", "/"))
        n = int(inf["agent_num"])
        xy = {a: tuple(np.asarray(inf[f"lidar_pose_{a}"], np.float64)[:2, 3]) for a in range(1, n + 1)}
        scenes.setdefault(int(m.group(1)), []).append({"i": i, "scene": int(m.group(1)), "ts": int(m.group(2)), "n": n, "xy": xy})
    for s in scenes.values():
        s.sort(key=lambda fr: fr["ts"])
        assert all(b["ts"] - a["ts"] == 1 for a, b in zip(s, s[1:])), ("non-consecutive timestamps", s[0]["scene"])
    return scenes


def sender_sets(frames, max_cav, comm_range, legacy=False):
    out = []
    for fr in frames:
        if legacy:
            out.append(list(range(2, fr["n"] + 1)))
            continue
        e = fr["xy"][1]
        out.append([a for a in range(2, min(fr["n"], max_cav) + 1)
                    if math.hypot(fr["xy"][a][0] - e[0], fr["xy"][a][1] - e[1]) <= comm_range])
    return out


# ---------------------------------------------------------------- link
def u01(*key):
    h = hashlib.sha1(("e4loss|" + "|".join(map(str, key))).encode()).digest()
    return int.from_bytes(h[:8], "little") / 2.0 ** 64


def link_schedule(frames, S, msg_bytes, rate_bps, c_send, handshake=None, loss_p=0.0):
    """Arrival time of every message (f, a), a in S[f]."""
    nF = len(frames)
    sc = frames[0]["scene"]
    lost = lambda f, a: loss_p > 0 and u01(sc, frames[f]["ts"], a) < loss_p
    senders = sorted({a for s in S for a in s})
    if handshake is None:
        ready = {(f, a): f * DT + c_send for f in range(nF) for a in S[f]}
    else:
        ready = {}
        req_ready = {f: f * DT + handshake["c_req"] for f in range(nF) if len(S[f]) > 0}
        req_sent = set()
    arrive = {}
    link = 0.0
    last_sent = {a: -1 for a in senders}
    while True:
        if handshake is not None:  # serve the newest ready request first
            rq = [f for f, r in req_ready.items() if r <= link + 1e-12 and f not in req_sent]
            if rq:
                f = max(rq)
                for g in rq:
                    req_sent.add(g)
                end = max(link, req_ready[f]) + handshake["req_bytes"] * 8.0 / rate_bps
                link = end
                if not lost(f, "req"):
                    for a in S[f]:
                        ready[(f, a)] = max(f * DT + c_send, end)
                continue

        def pending(t):
            out = []
            for a in senders:
                fs = [f for (f, b), r in ready.items() if b == a and r <= t + 1e-12 and f > last_sent[a] and t - f * DT <= WINDOW]
                if fs:  # FIFO by how long the sender has been waiting (oldest unsent frame); send its newest frame
                    out.append((ready[(min(fs), a)], a, max(fs)))
            return out
        p = pending(link)
        if not p:
            nxt = [r for (f, a), r in ready.items() if r > link + 1e-12 and f > last_sent[a]]
            if handshake is not None:
                nxt += [r for f, r in req_ready.items() if f not in req_sent and r > link + 1e-12]
            if not nxt:
                break
            link = min(nxt); continue
        r, a, f = min(p)
        end = max(link, r) + msg_bytes * 8.0 / rate_bps
        if not lost(f, a):
            arrive[(f, a)] = end
        last_sent[a] = f; link = end
    return arrive


# ---------------------------------------------------------------- fusion records
def fuse_records(frames, S, arrive, c_ego, c_fuse, timeout, validity=KMAX, nocomm=False):
    recs = []
    for f, fr in enumerate(frames):
        t_cap = f * DT
        if nocomm:
            recs.append({"i": fr["i"], "scene": fr["scene"], "ts": fr["ts"], "t_cap": t_cap, "t_use": t_cap + c_ego, "t_out": t_cap + c_ego + c_fuse, "cars": {}})
            continue
        mine = [arrive.get((f, a), INF) for a in S[f]]
        t_all = max(mine) if mine else t_cap
        t_use = max(t_cap + c_ego, min(t_all, t_cap + timeout))
        cars = {}
        for a in S[f]:
            got = [g for g in range(f, -1, -1) if arrive.get((g, a), INF) <= t_use + 1e-12]
            if not got:
                cars[a] = {"status": "missing", "age": None, "hist": [], "arr": None}
                continue
            age = f - got[0]
            ok = validity is None or age <= validity
            cars[a] = {"status": "ok" if ok else "expired", "age": age, "hist": [frames[g]["ts"] for g in got[:8]],
                       "arr": arrive[(got[0], a)]}
        recs.append({"i": fr["i"], "scene": fr["scene"], "ts": fr["ts"], "t_cap": t_cap, "t_use": t_use, "t_out": t_use + c_fuse, "cars": cars})
    return recs


def schedule_scene_v2(frames, m, timing, rate_mbps, legacy=False, loss_p=0.0, validity=KMAX):
    """m: method entry (bytes, optional c_send / c_ego / c_fuse / handshake / nocomm, max_cav, comm_range)."""
    c_send, c_ego, c_fuse = (m.get(k, timing[k]) for k in ("c_send", "c_ego", "c_fuse"))
    S = sender_sets(frames, m.get("max_cav", 5), m.get("comm_range", 1e9), legacy=legacy)
    if m.get("nocomm", False):
        return S, {}, fuse_records(frames, [[] for _ in frames], {}, c_ego, c_fuse, timing["timeout"], validity, nocomm=True)
    arrive = link_schedule(frames, S, m["bytes"], rate_mbps * 1e6, c_send, m.get("handshake"), loss_p)
    return S, arrive, fuse_records(frames, S, arrive, c_ego, c_fuse, timing["timeout"], validity)


# ---------------------------------------------------------------- statistics of one schedule
def stats(recs_all):
    """recs_all: list of per-frame records of a split. Car-frame and frame statistics for the report."""
    n_cf = n_masked = n_missing = n_expired = n_age5 = 0
    ages = []
    multi = unequal = unequal_valid2 = mixed = n_valid2 = all_masked = with_senders = 0
    for r in recs_all:
        cs = list(r["cars"].values())
        if cs:
            with_senders += 1
        for c in cs:
            n_cf += 1
            if c["status"] != "ok":
                n_masked += 1
                n_missing += c["status"] == "missing"; n_expired += c["status"] == "expired"
            else:
                ages.append(c["age"]); n_age5 += c["age"] == KMAX
        if cs and all(c["status"] != "ok" for c in cs):
            all_masked += 1
        if len(cs) >= 2:
            multi += 1
            st = [c["age"] if c["status"] == "ok" else "m" for c in cs]
            unequal += len(set(st)) > 1
            ok = [c["age"] for c in cs if c["status"] == "ok"]
            mixed += 0 < len(ok) < len(cs)
            if len(ok) >= 2:
                n_valid2 += 1; unequal_valid2 += len(set(ok)) > 1
    h = np.bincount(np.asarray(ages, int), minlength=KMAX + 1).tolist() if ages else [0] * (KMAX + 1)
    return {"car_frames": n_cf, "masked_share": n_masked / max(1, n_cf), "missing": n_missing, "expired": n_expired,
            "age_hist_valid": h, "age_mean_valid": float(np.mean(ages)) if ages else None, "valid_age5": n_age5,
            "frames": len(recs_all), "frames_with_senders": with_senders, "frames_all_masked": all_masked,
            "multi_sender_frames": multi, "unequal_share_multi": unequal / max(1, multi), "mixed_valid_masked_multi": mixed,
            "unequal_share_valid2": unequal_valid2 / max(1, n_valid2), "frames_valid2": n_valid2}


# ---------------------------------------------------------------- self-test: toy cases
def selftest():
    fr = lambda n, xy: {"i": 0, "scene": 1, "ts": 0, "n": n, "xy": xy}
    # sender set: agent 6 beyond max_cav = 5, agent 3 out of range, agent 4 exactly at the range edge (kept, as the datasets use '>')
    f0 = fr(6, {1: (0, 0), 2: (10, 0), 3: (80, 0), 4: (70, 0), 5: (0, 5), 6: (1, 1)})
    assert sender_sets([f0], 5, 70)[0] == [2, 4, 5], sender_sets([f0], 5, 70)
    assert sender_sets([f0], 5, 70, legacy=True)[0] == [2, 3, 4, 5, 6]
    frames = [{"i": f, "scene": 1, "ts": 100 + f, "n": 3, "xy": {1: (0, 0), 2: (1, 0), 3: (2, 0)}} for f in range(4)]
    S = [[2, 3]] * 4
    # ages [0, 2] stay [0, 2]: car 2 has frame 3, car 3's newest arrived message is frame 1
    arrive = {(0, 2): 0.05, (1, 2): 0.25, (2, 2): 0.45, (3, 2): 0.65, (0, 3): 0.06, (1, 3): 0.26}
    r = fuse_records(frames, S, arrive, 0.03, 0.01, 0.1)[3]
    assert (r["cars"][2]["age"], r["cars"][3]["age"]) == (0, 2) and r["cars"][3]["status"] == "ok", r
    assert r["cars"][3]["hist"] == [101, 100], r
    assert abs(r["t_use"] - (0.6 + 0.1)) < 1e-12  # car 3's frame-3 message never came: wait the full timeout
    # [0, not arrived]: car 3 has nothing -> masked
    arrive2 = {(f, 2): f * 0.2 + 0.05 for f in range(4)}
    r2 = fuse_records(frames, S, arrive2, 0.03, 0.01, 0.1)[3]
    assert r2["cars"][2]["status"] == "ok" and r2["cars"][3]["status"] == "missing", r2
    # validity: age 5 valid, age 6 expired; validity=None keeps age 6
    fr7 = [{"i": f, "scene": 1, "ts": f, "n": 2, "xy": {1: (0, 0), 2: (1, 0)}} for f in range(8)]
    a7 = {(0, 2): 0.05, (1, 2): 0.25}
    rr = fuse_records(fr7, [[2]] * 8, a7, 0.03, 0.01, 0.1)
    assert rr[6]["cars"][2]["age"] == 5 and rr[6]["cars"][2]["status"] == "ok"
    assert rr[7]["cars"][2]["age"] == 6 and rr[7]["cars"][2]["status"] == "expired"
    assert fuse_records(fr7, [[2]] * 8, a7, 0.03, 0.01, 0.1, validity=None)[7]["cars"][2]["status"] == "ok"
    # a car that is not a sender in frame f is neither waited for nor fused
    S3 = [[2, 3], [2, 3], [2], [2]]
    r3 = fuse_records(frames, S3, arrive2, 0.03, 0.01, 0.1)[3]
    assert list(r3["cars"]) == [2] and abs(r3["t_use"] - 0.65) < 1e-12, r3
    return "toy cases pass"


if __name__ == "__main__":
    print(selftest())
