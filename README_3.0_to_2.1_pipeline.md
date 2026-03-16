### OpenPI Dataset v3.0 → v2.1 Pipeline and Real-Robot Inference

This document explains how to:

- **Convert** a LeRobot dataset from **codebase version 3.0 to 2.1**
- **Train** a PI0 / PI05 model on the converted dataset
- **Deploy** a trained checkpoint for **real-robot inference**

All commands assume the project root is `openpi` and that you are using `uv` for environment management.

---

### 1. Converting LeRobot Datasets from v3.0 to v2.1

The script `convert_v3_to_v2.py` converts LeRobot datasets from the new **3.0** layout back to the legacy **2.1** layout that OpenPI’s current training code expects.

#### 1.1. In-place conversion of an existing local v3.0 dataset

If you already have a v3.0 dataset on disk, you can convert it **in-place** (no re-download, same directory):

```bash
uv run convert_v3_to_v2.py --local-root /PATH/TO/YOUR_V3_DATASET
```

- `--local-root` is the **root directory** of the v3.0 dataset (the folder containing `meta/`, `data/`, `videos/`, etc.).
- The script:
  - Checks that `info.json` has `codebase_version = "v3.0"`.
  - Rewrites metadata to the v2.1 schema.
  - Reconstructs per-episode `.parquet` and video files.
  - Rebuilds legacy `episodes.jsonl` / `episodes_stats.jsonl`.
  - Leaves v3.0 data files in place but adds v2.1-style files so the same directory can be used by the training code.

After this step, the dataset directory is compatible with the v2.1 OpenPI training pipeline.

#### 1.2. Converting and downloading from the Hugging Face Hub

If the dataset lives on the Hugging Face Hub, you can download and convert it in one step:

```bash
uv run convert_v3_to_v2.py \
  --repo-id lerobot/YOUR_DATASET_NAME \
  --root /PATH/TO/LOCAL_DATA_ROOT \
  --force-conversion
```

- `--repo-id` is the HF dataset repo, e.g. `lerobot/pusht`.
- `--root` is a local base directory; the dataset will live under `/PATH/TO/LOCAL_DATA_ROOT/lerobot/YOUR_DATASET_NAME`.
- `--force-conversion` forces a fresh download and conversion if a previous snapshot exists.

The script:

- Downloads the v3.0 snapshot into `<root>/<repo-id>`.
- Builds a v2.1 layout in a temporary folder.
- Backs up the original v3.0 snapshot to a `_v3.0` sibling directory.
- Moves the v2.1 layout into the original dataset path.

---

### 2. Training on v2.1 Datasets

Once your LeRobot dataset is in v2.1 format, you can train PI0 / PI05 models using either the **PyTorch** or **JAX** entrypoints.

#### 2.1. PyTorch training (recommended)

The main PyTorch entrypoint is `scripts/train_pytorch.py`. It uses:

- `openpi.training.config` for configuration
- `openpi.training.data_loader` for dataset loading (LeRobot v2.1 layout)
- `openpi.models_pytorch.pi0_pytorch.PI0Pytorch` for the model

**Single-GPU example:**

```bash
uv run scripts/train_pytorch.py pi05_lerobot_datasets0314 \
  --exp_name pi05_lerobot_run1
```

**Multi-GPU (single node) example:**

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  scripts/train_pytorch.py pi05_lerobot_datasets0314 \
  --exp_name pi05_lerobot_run1
```

Key details:

- **`<config_name>`** (e.g. `pi05_lerobot_datasets0314`) must be defined in `openpi.training.config`.
  - It sets dataset paths, batch size, number of steps, learning rate schedule, and `checkpoint_dir`.
- Checkpoints are saved under `config.checkpoint_dir` as numbered step folders:
  - `.../CHECKPOINT_DIR/0`, `.../CHECKPOINT_DIR/1000`, `.../CHECKPOINT_DIR/20000`, etc.
  - Each step folder contains:
    - `model.safetensors` (model parameters)
    - `optimizer.pt`
    - `metadata.pt`
    - Optional normalization stats under `assets/...`

To **resume** from the latest checkpoint:

```bash
uv run scripts/train_pytorch.py pi05_lerobot_datasets0314 \
  --exp_name pi05_lerobot_run1 \
  --resume
```

#### 2.2. JAX training (alternative)

The original JAX training entrypoint is `scripts/train.py`. Usage is similar but runs entirely in JAX/Flax:

```bash
uv run scripts/train.py pi05_lerobot_datasets0314 \
  --exp_name pi05_jax_run1
```

Most fine-tuning workflows in this repo use the PyTorch script; use JAX only if you specifically need the JAX stack.

---

### 3. Deploying a Trained Checkpoint for Real-Robot Inference

After training, you can deploy the model on a real robot via:

- A **policy server** that loads the checkpoint and exposes a WebSocket policy API
- A **robot client/bridge** that connects cameras and robot state to the policy server and streams actions to the controller

#### 3.1. Policy server (checkpoint → WebSocket policy)

The script `scripts/serve_policy_pick_blue_bottle.py` is a concrete example for the “pick blue bottle” task.

Important fields in this script:

- **`CHECKPOINT_DIR`**: hard-coded path to a specific training step directory, e.g.:

  ```python
  CHECKPOINT_DIR = pathlib.Path(
      "/home/wyz/openpi/checkpoints/"
      "pi05_lerobot_datasets0314/"
      "lerobot_datasets0314_finetune/"
      "28000"
  )
  ```

- **`CONFIG_NAME`**: the training config name used to reconstruct the model, e.g.:

  ```python
  CONFIG_NAME = "pi05_lerobot_datasets0314"
  ```

To use **your own trained model**:

1. Set `CHECKPOINT_DIR` to the directory of the desired training step (e.g. `30000`).
2. Ensure `CONFIG_NAME` matches the config you used for training.

Then start the policy server:

```bash
uv run scripts/serve_policy_pick_blue_bottle.py --port 8000
```

This will:

- Load the training config via `openpi.training.config.get_config(CONFIG_NAME)`.
- Create a trained policy using `openpi.policies.policy_config.create_trained_policy(...)`.
- Run a warmup dummy inference to compile the model.
- Start a `WebsocketPolicyServer` on `0.0.0.0:8000`.

The policy expects observations of the form:

- **`"observation/state"`**: e.g. an 8D float32 state vector
- **`"observation/image"`**: main camera image, HWC `uint8`
- **`"observation/wrist_image"`**: wrist camera image, HWC `uint8`
- **`"prompt"`**: task instruction string

and returns:

- **`"actions"`**: a sequence of actions (e.g. `[T, 7]`) to be executed by the robot client.

#### 3.2. Robot client / bridge (real robot loop)

The script `vla_helpers/Openpi_client_policy.py` implements an integrated real-robot client that:

- Receives **video** via WebRTC (`aiowebrtc/gst_py_save_images.py`).
- Receives **joint states and EEF poses** via a WebSocket joint-state server.
- Connects to the **policy server** with `openpi_client.websocket_client_policy.WebsocketClientPolicy`.
- Builds observations with:
  - Resized images (e.g. 224×224 or 256×256) in HWC uint8 format.
  - An 8D state vector from EEF pose + gripper state.
  - A natural language task prompt.
- Requests **action chunks** from the policy server.
- Scales delta actions and sends them back to the robot WebSocket server.

Example command:

```bash
uv run vla_helpers/Openpi_client_policy.py \
  --ws-host <ROBOT_WS_HOST> \
  --ws-port <ROBOT_WS_PORT> \
  --policy-host <POLICY_SERVER_HOST> \
  --policy-port 8000 \
  --task-prompt "Pick up the blue square and move it to the blue plate" \
  --replan-steps 5 \
  --action-rate 5.0
```

- **`--ws-host` / `--ws-port`**: address of the robot’s WebSocket bridge (joint states + action commands).
- **`--policy-host` / `--policy-port`**: address of the policy server from §3.1.
- **`--task-prompt`**: language instruction passed as `"prompt"` to the model.
- **`--replan-steps`**: number of actions from each predicted chunk to execute before requesting a new chunk.
- **`--action-rate`**: frequency (Hz) for sending actions to the robot controller.

When running, the bridge:

- Continuously grabs camera frames and robot state.
- Builds the observation dict expected by the policy.
- Calls `policy_client.infer(...)` to get an action chunk.
- Sends scaled delta EEF + gripper commands to the robot via WebSocket.

---

### 4. End-to-End Summary

- **Convert data (3.0 → 2.1)**: use `convert_v3_to_v2.py` with `--local-root` or `--repo-id/--root`.  
- **Configure and train**: define a `TrainConfig` (e.g. `pi05_lerobot_datasets0314`), then run `scripts/train_pytorch.py <config_name> --exp_name <run_name>`.  
- **Choose a checkpoint**: select a numbered step directory under `config.checkpoint_dir` (e.g. `28000`, `30000`).  
- **Deploy for inference**: set `CHECKPOINT_DIR` in `scripts/serve_policy_pick_blue_bottle.py`, start the policy server, and run `vla_helpers/Openpi_client_policy.py` to execute the trained policy on a real robot.


