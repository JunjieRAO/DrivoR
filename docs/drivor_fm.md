# DrivoR Flow Matching

`agent=drivoR_fm` replaces only the DrivoR trajectory generator. It reuses the
original image encoder, six metric heads, scorer transformer, score loss and
candidate ranking. `agent=drivoR` remains the baseline.

## Dependencies

The generator imports the vendored DiT from
[../navsim/agents/drivoR/layers/flow_drive_dit.py](../navsim/agents/drivoR/layers/flow_drive_dit.py).
No adjacent FlowDrive checkout or installed `flow_drive` package is required.
Diffusers remains a standard Python package dependency:

```bash
python3 -m pip install 'diffusers>=0.36.0'
```

The DiT file is adapted from `flow_drive/model/module/dit.py` at
FlowDrive commit `06f941e3681a6a508b3e0e09ec35e2256ac26771`. It adds navigation
to the projected input tokens, retaining the original parameter names,
initialization and attention-block structure. Its Apache 2.0 license, including the
OpenDriveLab and Yinzhe Shen copyright notices, is included in
[../navsim/agents/drivoR/layers/flow_drive_LICENSE](../navsim/agents/drivoR/layers/flow_drive_LICENSE).
Development used Diffusers 0.39.0. `FlowMatchEulerDiscreteScheduler` is defined in
`diffusers/schedulers/scheduling_flow_match_euler_discrete.py` within the installed
Python package; no scheduler source is copied into this repository.

## Configuration

| Setting | Default |
| --- | --- |
| Cameras | cam_f0, cam_b0, cam_l0, cam_r0; current frame [3] |
| Visual scene tokens | 16 per camera, 64 total, dimension 256 |
| FM Stage 1 (Goal Decoder) | 64 learnable goal queries (`nn.Embedding(64, 256)`), 2 decoder blocks (inter-query SA + visual CA), predicting 4s endpoint `[x_8, y_8, cos(yaw_8), sin(yaw_8)]` |
| FM Stage 2 (Conditional DiT) | Mode-isolated flattened DiT (256 hidden, 8 heads, 3 blocks, MLP ratio 4, dropout 0.1; no cross-candidate SA; adaLN residual visual CA) |
| FM ego conditioning | 8D pose-invariant kinematics (velocity + acceleration) + 4D command MLP |
| Physical initial state | Current local pose, normally [0, 0, 1, 0], used only for encoding/decoding |
| Training time grid / inference steps | 2000 / 8 |
| Candidate count | 64 goal-conditioned candidates per scene |
| Future trajectory | 8 poses over 4 seconds flattened to 32D per candidate (`long_trajectory_additional_poses=-1`) |
| Data prediction | Per-step dx, dy and absolute local cos(yaw), sin(yaw) conditioned on 4s goal pose |
| Future XY normalization | Fixed per-axis z-score shared across all eight displacements |
| Loss | Stage 1 winner goal loss + Stage 2 conditional FM MSE + 0.5 * integrated XY L1 + original weighted score loss |
| Scorer | Unchanged: dimension 256, 1 head, 4 layers, full 11D ego status |
| LoRA | Original DINO LoRA, rank 32; original DINO weights stay frozen |

The four cameras match the current DrivoR configuration. FM heads are configured
by `agent.config.fm.num_heads`, independently of scorer `refiner_num_heads`.
`candidate_chunk_size=0` batches all B*N candidates; a positive value bounds the
number processed together, trading memory for more forward calls.

The FM defaults use 680,872 half-second displacements from the 85,109 scenes
in the Nav1 training split. In the fixed local ego frame, the XY means are
`[2.1488245, 0.1119863]` m and the population standard deviations are
`[1.4607422, 0.5935637]` m. All eight future tokens use the same statistics.
The DiT prefix is [(dt * vx - mean_x) / std_x, (dt * vy - mean_y) / std_y, 1, 0],
using current ego-frame velocity and dt = trajectory_sampling.interval_length
(0.5 seconds by default). It is a motion hint, not a position or a future GT
displacement. It stays noiseless and is excluded from the prediction targets and
Euler state. The separate physical initial pose remains the origin for GT
differencing and predicted-position integration.

The existing navigation MLP maps the four-component driving command to [B, D].
DiT uses preproj(sequence) + pos_emb + navigation[:, None, :] for all nine tokens.
Navigation is absent from the visual memory and its pooled contribution to each
DiT block's AdaLN; the final layer still uses only the time embedding. The
cross-attention block is unchanged in this experiment, including its existing
lack of an input residual.

Future heading is encoded as cosine and sine. Near-zero predicted orientation
vectors fall back to the physical initial heading when decoding.

## Training and Gradients

The image encoder runs once per training batch. The forward pass samples N
candidates from pure noise, then scores their detached trajectories. The loss
pass reuses the visual features for a separate single-step GT-noising branch:

```text
z_clean_xy = (delta_xy - delta_mean) / delta_std
z_sigma = (1 - sigma) * z_clean + sigma * noise
motion_prefix = concat((dt * ego_velocity - delta_mean) / delta_std, [1, 0])
navigation = navigation_encoder(driving_command)
z_pred = DiT([motion_prefix, z_sigma], timestep, visual_conditions, navigation)[:, 1:]
fm_loss = MSE(z_pred, z_clean)
trajectory_loss = L1(initial_xy + cumsum(z_pred_xy * delta_std + delta_mean), GT_xy)
loss = fm_loss + fm.traj_loss_weight * trajectory_loss + final_score_weight * score_loss
```

This is clean-data prediction, not FlowDrive's velocity-MSE objective. For Euler
sampling, velocity is `(z_sigma - z_pred) / sigma`; the model time condition is
`(1 - sigma) * train_timesteps`, consistently used in training and inference.
Scheduler steps with sigma=0 are never evaluated by the network.

Candidate sampling uses no gradients and temporarily disables DiT dropout. GT
supervision still updates the FM network, navigation encoder, image LoRA and
scene tokens. Score loss updates the scorer and shared visual encoder, but not
FM parameters through candidate coordinates. Scorer retains its original ego
state input; FM gets velocity through its motion prefix and navigation through
input addition. Acceleration is not directly supplied to this generator.

Position loss at trajectory point k propagates to displacement points 1..k via
cumsum. No extra detach or causal attention mask is added. This derivative rule
does not make the DiT's internal attention causal.

Original multi-stage best-of-N generator loss and `trajectory_long` are not used.
Enabling long-trajectory supervision or auxiliary detection/map tasks is rejected
by this baseline. The six score loss formulas are unchanged; label conversion
from 0.5 to 0 is non-inplace to support FP32 backward safely.

## Launch

Run from the DrivoR repository in its configured Python environment:

```bash
bash scripts/nav1_train_fm.sh
```

The wrapper uses `run_training.py`, 25 epochs, four GPUs, batch size 16 per GPU,
AdamW with base LR 0.0002, seed 2, mixed precision and no automatic resume.
It launches with nohup and writes logs to `exp/logs`. The default experiment name
is `training_drivoR_FM_Nav1_25epochs`, separate from the baseline.

```bash
bash scripts/nav1_train_fm.sh \
  agent.config.fm.traj_loss_weight=0.5 \
  agent.config.fm.candidate_chunk_size=128

CHECKPOINT_PATH='/absolute/run/lightning_logs/version_0/checkpoints/last.ckpt' \
  bash scripts/nav1_eval_fm.sh
```

FM evaluation uses the default FM checkpoint configured in `scripts/nav1_eval_fm.sh`;
set `CHECKPOINT_PATH` to override it. It runs with nohup. With no
EXPERIMENT_NAME, output is `/absolute/run/nav1_eval`; with EXPERIMENT_NAME set,
the original named-experiment output layout applies. Training and evaluation use
the same candidate/step defaults, and both wrappers accept Hydra overrides.
The configured architecture must match the checkpoint. FM checkpoints store
the displacement mean and standard deviation as model buffers and load both
with the model weights. The motion-prefix/navigation-input change adds no model
parameters or buffers, so earlier FM weights still load strictly. Their
conditioning semantics have changed: use them as a training/fine-tuning
initialization, rather than interpreting old-checkpoint inference as a trained
result for the new design.

## Validation

```bash
python3 -m pytest -q tests/test_drivor_fm.py
python3 -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m pytest -q tests/test_drivor_fm.py -k distributed_training
```

The tests use the real FlowDrive DiT and Diffusers scheduler, a tiny image encoder
and deterministic mock metric scores. They cover conditions, time mapping, fixed
motion prefix, navigation broadcast, physical-origin separation, cross-scene
candidate chunking, integration gradients, score-loss equivalence, gradient isolation and
Lightning training. They are not an end-to-end NAVSIM performance evaluation.