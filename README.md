# KA-CoP

KA-CoP: fusing information of unequal age with kinematic object tokens for collaborative perception.

Each vehicle runs a two-frame detector (M1) that outputs boxes with velocities and uncertainties; a tracker turns them into
compact kinematic tokens. The receiver (M2-v2) extrapolates every token to the ego capture time with an age-dependent
uncertainty and fuses the tokens through a dense prior branch and a token verification branch. The streaming replay derives
the age of every message from its size, a shared link and the measured compute times.

## Setup

1. Python 3.12 and PyTorch with CUDA, then `pip install -r requirements.txt`.
2. CoAlign is not included (it has its own license). Clone it and apply the KA-CoP changes:
   ```bash
   git clone https://github.com/yifanlu0227/CoAlign
   git -C CoAlign checkout 64d1987
   python tools/patch_coalign.py CoAlign
   ```
3. Data and paths (see `kacop/paths.py`):
   - `KACOP_COALIGN`: the patched CoAlign checkout.
   - `KACOP_V2XSIM`: V2X-Sim 2.0 root with `infos/` (CoAlign's `v2xsim_infos_{train,val,test}.pkl`) and `sweeps/`.
   - `KACOP_OPV2V`: OPV2V converted by `python tools/opv2v_to_infos.py train validate test --src OPV2V_ROOT --dst OUT`.
   - `KACOP_DATA=opv2v` selects OPV2V; unset, the scripts use V2X-Sim 2.0.

## Pipeline

V2X-Sim 2.0 below. For OPV2V, set `KACOP_DATA=opv2v`, use the `opv2v_*` configs and `--dataset opv2v`, and run the tracker
with `--q 9 --r 4 --g 0.15` (`tools/tracker.py --grid --calib --no_vrej` selects these values on val).

```bash
# sender: detector, then the velocity and uncertainty heads; token caches, calibration, tracker
python tools/train_m1.py --config configs/v2xsim_m1_det.yaml --out runs/v2xsim_m1_det
python tools/train_m1.py --config configs/v2xsim_m1.yaml --out runs/v2xsim_m1
for s in train val test; do python tools/eval_m1.py --run runs/v2xsim_m1 --split $s --cache_only; done
python tools/calib.py --run runs/v2xsim_m1
for s in train val test; do python tools/tracker.py --run runs/v2xsim_m1 --split $s --calib --no_vrej --q 16 --r 2 --g 0.15 --save_only; done

# receiver (seeds 0, 1, 2)
python tools/train_m2v2.py --config configs/v2xsim_m2v2.yaml --m1_run runs/v2xsim_m1 --out runs/v2xsim_kacop_s0 --seed 0

# shared ground truth, fixed-delay evaluation and checkpoint selection (best mean AP@0.7 over delays on val)
python tools/dump_gt.py --config configs/v2xsim_gt.yaml --split val --out runs/gt_v2xsim
python tools/eval_m2v2.py --run runs/v2xsim_kacop_s0 --m1_run runs/v2xsim_m1 --gt_dir runs/gt_v2xsim --epochs 30 27 24 21

# streaming replay at 1, 3 and 6 Mbit/s (CKPT = the selected checkpoint)
python tools/stream.py sched --dataset v2xsim --out runs/stream_v2xsim --methods kacop token_merge token_merge_pn
python tools/stream_infer.py --run runs/v2xsim_kacop_s0 --ckpt CKPT --sched runs/stream_v2xsim/sched/kacop_seed0__*.pkl --out runs/stream_v2xsim/dumps
python tools/token_merge_stream.py --dataset v2xsim --run runs/v2xsim_kacop_s0 --out runs/stream_v2xsim
python tools/stream.py score --dataset v2xsim --out runs/stream_v2xsim --gt runs/gt_v2xsim/gt_val_d0.pkl
```

`configs/stream/` holds the method entries (message size, maximum number of fused cars, communication range) and the measured
compute times used by the streaming replay. `tools/token_merge.py` evaluates the token-merge control at fixed delays.

## License

MIT for this repository. CoAlign and OpenCOOD keep their own license.
