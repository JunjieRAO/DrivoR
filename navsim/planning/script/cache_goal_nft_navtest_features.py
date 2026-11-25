"""Cache NAVSIM-v1 frozen visual features in the exact scene batches of the official capture."""
import argparse
import csv
import fcntl
import hashlib
import inspect
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
import torch.distributed as dist

from navsim.agents.drivoR.fm_goal_nft_model import get_native_goals
from navsim.agents.drivoR.fm_nft_runtime import SceneLocation, load_agent, scene_features_batch
from navsim.common.dataclasses import AgentInput


RUN = Path("/mnt/workspace/roa7sgh/DrivoR/exp/ke/training_drivoR_FM_Goal_Nav1_25epochs/11.23_13.45")
DATA = Path("/mnt/workspace/hru4sgh/NAVSIM/dataset")
SCHEMA = "official-navtest-visual-batches-v1"
MAX_PART = 12 << 20


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_bytes(values):
    return (json.dumps(values, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def json_hash(values):
    return hashlib.sha256(json_bytes(values)).hexdigest()


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, value):
    atomic(path, lambda f: f.write(json_bytes(value)))


def read_json(path):
    return json.loads(Path(path).read_text())


def data_index(args, report):
    if (not report["verified"] or report["valid_scenes"] != 12146 or report["duplicate_rows"]
            or sha_file(report["official_csv"]) != report["official_csv_sha256"]):
        raise ValueError("Invalid or incomplete official NAVSIM v1 baseline certification")
    with open(report["official_csv"], newline="") as f:
        official = {r["token"] for r in csv.DictReader(f) if r["token"] != "average"}
    log_csv = args.verified.parent / "goal_rerank/per_scene.csv"
    with log_csv.open(newline="") as f:
        table = [(row["token"], row["log"]) for row in csv.DictReader(f)]
    if len(table) != len(official) or len(official) != 12146 or {t for t, _ in table} != official:
        raise ValueError("Raw log manifest differs from the certified navtest scene set")
    logs = {log for _, log in table}
    root = args.data_root.resolve()
    history = 4
    paths = {log: SceneLocation(root / "navsim_logs/test" / (log + ".pkl"), root / "sensor_blobs/test", history)
             for log in logs}
    if not (root / "sensor_blobs/test").is_dir() or any(not loc.log_path.is_file() for loc in paths.values()):
        raise ValueError("Raw navtest logs or sensor_blobs/test unavailable")
    return {tok: paths[name] for tok, name in table}, sha_file(log_csv)


def weight_hash(agent):
    h = hashlib.sha256()
    model = agent._drivor_model
    count = 0
    for key, weight in sorted(model.state_dict().items()):
        if key.split(".", 1)[0] in {"image_backbone", "lidar_backbone", "scene_embeds", "lidar_scene_embeds"}:
            h.update(json_bytes([key, str(weight.dtype), list(weight.shape)]))
            h.update(memoryview(weight.detach().cpu().contiguous().numpy()).cast("B"))
            count += 1
    if not count:
        raise ValueError("Empty frozen visual encoder state")
    return h.hexdigest()


def source_paths(agent):
    model = agent._drivor_model
    objects = [scene_features_batch, AgentInput, model.encode_visual_scene, type(model), get_native_goals,
               type(model.fm_generator)]
    if model.num_cams:
        objects.append(type(model.image_backbone))
    if model.num_lidar:
        objects.append(type(model.lidar_backbone))
    objects.extend(type(b) for b in agent.get_feature_builders())
    return {str(p): sha_file(p) for p in sorted({Path(inspect.getfile(obj)).resolve() for obj in objects})}


def check_part(file, part):
    if (not file.is_file() or file.stat().st_size != part["bytes"] or file.stat().st_size > 16 << 20
            or sha_file(file) != part["sha256"]):
        raise ValueError(f"Broken feature cache part: {file}")


def shard_info(root, key):
    return root / (key + ".json")


def input_hashes(features):
    vals = [(k, np.ascontiguousarray(v.numpy())) for k, v in sorted(features.items())]
    headers = [json_bytes([k, str(v.dtype), list(v.shape[1:])]) for k, v in vals]
    hashes = []
    for row in range(len(vals[0][1])):
        h = hashlib.sha256()
        for head, (_, tensor) in zip(headers, vals):
            h.update(head)
            h.update(memoryview(tensor[row]).cast("B"))
        hashes.append(h.hexdigest())
    return hashes


@torch.inference_mode()
def prepare_shard(agent, index, device, capture, key, root, identity, report):
    meta_path = shard_info(root, key)
    source = capture / (key + ".npz")
    capture_sha = sha_file(source)
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta["identity"] != identity or meta["capture_sha256"] != capture_sha:
            raise ValueError(f"Conflicting completed cache shard {key}")
        for part in meta["parts"]:
            check_part(meta_path.parent / part["name"], part)
        return
    with np.load(source, allow_pickle=False) as batch:
        tokens = batch["tokens"].tolist()
        if (str(batch["checkpoint_path"]) != report["checkpoint"]["path"]
                or int(batch["checkpoint_size"]) != report["checkpoint"]["size"]
                or int(batch["checkpoint_mtime_ns"]) != report["checkpoint"]["mtime_ns"]):
            raise ValueError(f"Mismatch of checkpoint provenance in {source}")
        goals = batch["goals"].copy()
        if (f"rank_{int(batch['rank']):03d}/batch_{int(batch['batch_idx']):06d}" != key
                or len(tokens) != len(set(tokens)) or not 1 <= len(tokens) <= 16
                or goals.shape != (len(tokens), 64, 4)):
            raise ValueError(f"Invalid source row ordering or shapes at {key}")
    inputs = scene_features_batch(agent, index, tokens, torch.device("cpu"))
    input_ids = input_hashes(inputs)
    features = {k: v.to(device) for k, v in inputs.items()}
    scene = agent._drivor_model.encode_visual_scene(features)
    history = features["ego_status"]
    native = get_native_goals(agent._drivor_model.fm_generator, scene, history[:, -1])
    ref = torch.from_numpy(goals).to(device)
    delta = (native - ref).abs()
    if not (torch.isfinite(scene).all() and torch.isfinite(history).all() and torch.isfinite(native).all()):
        raise ValueError(f"Nonfinite model output at {key}")
    try:
        torch.testing.assert_close(native.float(), ref.float(), rtol=2e-4, atol=.005)
    except AssertionError as e:
        idx = int(delta.flatten(1).amax(1).argmax())
        raise ValueError(f"Original-batch goal mismatch at {key}, scene {tokens[idx]}") from e
    scene_np = scene.float().cpu().numpy()
    history_np = inputs["ego_status"].float().numpy()
    own_goal_np = native.float().cpu().numpy()
    per_row = sum(x[0].nbytes for x in (scene_np, history_np, own_goal_np)) + 1024
    rows_per_part = max(1, (MAX_PART - 32768) // per_row)
    parts = []
    for part_idx, lo in enumerate(range(0, len(tokens), rows_per_part)):
        hi = min(lo + rows_per_part, len(tokens))
        dst = meta_path.with_name(f"{meta_path.stem}_part_{part_idx:03d}.npz")
        def write(f):
            np.savez(f, identity=identity, row_indices=np.arange(lo, hi, dtype=np.int32),
                     tokens=np.asarray(tokens[lo:hi]), scene=scene_np[lo:hi], history=history_np[lo:hi],
                     native_goals=own_goal_np[lo:hi], input_sha256=np.array(input_ids[lo:hi]))
            if f.tell() >= 16 << 20:
                raise ValueError(f"Cache part exceeds per-file limit: {dst}")
        atomic(dst, write)
        parts.append(dict(name=dst.name, start=lo, end=hi, bytes=dst.stat().st_size, sha256=sha_file(dst)))
    save_json(meta_path, dict(identity=identity, capture_sha256=capture_sha, tokens=tokens, parts=parts,
                              rows=len(tokens), max_goal_abs_error=float(delta.max()),
                              max_goal_xy_error_m=float(torch.linalg.vector_norm((native - ref)[..., :2], dim=-1).max())))


def finalize(root, keys, identity, index, report, *, partial=False):
    tokens, digests = set(), {}
    rows, max_xy, max_abs, bytes_written = 0, 0., 0., 0
    for key in keys:
        path = shard_info(root, key)
        m = read_json(path)
        if m["identity"] != identity or tokens.intersection(m["tokens"]):
            raise ValueError(f"Repeated scene or wrong feature identity at {key}")
        tokens.update(m["tokens"])
        rows += m["rows"]
        digests[key] = sha_file(path)
        max_xy = max(max_xy, m["max_goal_xy_error_m"])
        max_abs = max(max_abs, m["max_goal_abs_error"])
        bytes_written += sum(part["bytes"] for part in m["parts"])
    if len(tokens) != rows or not tokens.issubset(index):
        raise ValueError("Repeated or unidentified scene in output")
    if not partial and (rows != report["valid_scenes"] or index.keys() != tokens):
        raise ValueError("Cache output coverage differs from complete official navtest")
    save_json(root / ("pilot_ready.json" if partial else "ready.json"),
              dict(identity=identity, shard_metadata_sha256=digests, scenes=rows,
                                        max_goal_xy_error_m=max_xy, max_goal_abs_error=max_abs,
                                        encoded_bytes=bytes_written))
    print(f"Complete: {rows} scenes, {len(keys)} official capture batches, {bytes_written} bytes, "
          f"max goal XY error {max_xy:.7g} m", flush=True)


class OfficialFeatureCache:
    def __init__(self, root, verified, config, data_root, *, allow_partial=False):
        self.root = Path(root).resolve()
        self.report = verified if isinstance(verified, dict) else read_json(verified)
        self.capture = Path(self.report["capture_dir"]).resolve()
        manifest = read_json(self.root / "manifest.json")
        self.identity = json_hash(manifest)
        full = (self.root / "ready.json").is_file()
        ready = read_json(self.root / ("ready.json" if full or not allow_partial else "pilot_ready.json"))
        if (manifest["schema"] != SCHEMA or manifest["source_checkpoint_sha256"] != self.report["checkpoint"]["sha256"]
                or manifest["verified_sha256"] != json_hash(self.report) or manifest["config_sha256"] != sha_file(config)
                or manifest["data_root"] != str(Path(data_root).resolve()) or ready["identity"] != self.identity
                or (full and (ready["scenes"] != self.report["valid_scenes"]
                              or len(ready["shard_metadata_sha256"]) != self.report["shards"]))):
            raise ValueError(f"Official feature cache is incompatible or incomplete: {root}")
        self.shards = ready["shard_metadata_sha256"]

    @lru_cache(maxsize=16)
    def _meta(self, key):
        path = shard_info(self.root, key)
        if sha_file(path) != self.shards[key]:
            raise ValueError(f"Feature metadata checksum mismatch: {key}")
        return read_json(path)

    @lru_cache(maxsize=8)
    def _part(self, key, number):
        meta = self._meta(key)
        part = meta["parts"][number]
        path = shard_info(self.root, key).parent / part["name"]
        check_part(path, part)
        with np.load(path, allow_pickle=False) as z:
            lo, hi = part["start"], part["end"]
            scene, history = z["scene"], z["history"]
            if (str(z["identity"]) != self.identity or z["tokens"].tolist() != meta["tokens"][lo:hi]
                    or not np.array_equal(z["row_indices"], np.arange(lo, hi))
                    or scene.shape[0] != hi - lo or history.shape[0] != hi - lo):
                raise ValueError(f"Misaligned feature content at {path}")
        return scene, history

    def batch(self, tokens, loc, device):
        scenes, histories = [], []
        for token in tokens:
            path, row = loc[token]
            key = Path(path).relative_to(self.capture).with_suffix("").as_posix()
            meta = self._meta(key)
            if not 0 <= row < len(meta["tokens"]) or meta["tokens"][row] != token:
                raise ValueError(f"Feature slot {key}[{row}] is not {token}")
            number, spec = next((i, p) for i, p in enumerate(meta["parts"]) if p["start"] <= row < p["end"])
            scene, history = self._part(key, number)
            scenes.append(scene[row - spec["start"]])
            histories.append(history[row - spec["start"]])
        return torch.from_numpy(np.stack(scenes)).to(device), torch.from_numpy(np.stack(histories)).to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=RUN / "code/hydra/config.yaml")
    parser.add_argument("--verified", type=Path, default=RUN / "goal_navtest_workflow/baseline_verified.json")
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--only-shards", nargs="+", help="Prepare just these official rank_NNN/batch_NNNNNN shards")
    args = parser.parse_args()
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    report = read_json(args.verified)
    index, log_csv_sha = data_index(args, report)
    base = Path(report["checkpoint"]["path"])
    if sha_file(base) != report["checkpoint"]["sha256"]:
        raise ValueError("Frozen source checkpoint SHA-256 differs from the certified baseline")
    capture = Path(report["capture_dir"]).resolve()
    keys = sorted(p.relative_to(capture).with_suffix("").as_posix() for p in capture.glob("rank_*/batch_*.npz"))
    if len(keys) != report["shards"]:
        raise ValueError("Incomplete official capture")
    chosen = set(args.only_shards or keys)
    if chosen - set(keys):
        raise ValueError(f"Unknown official source batches: {chosen - set(keys)}")
    agent = load_agent(args.config, base, device)
    logs = sorted({l.log_path for l in index.values()})
    manifest = dict(schema=SCHEMA, source_checkpoint_sha256=report["checkpoint"]["sha256"],
                    visual_weights_sha256=weight_hash(agent), config_sha256=sha_file(args.config),
                    encoder_and_builder_files=source_paths(agent), extractor_sha256=sha_file(__file__),
                    verified_sha256=json_hash(report), capture_dir=str(capture), data_root=str(args.data_root.resolve()),
                    official_csv_sha256=report["official_csv_sha256"], source_log_table_sha256=log_csv_sha,
                    source_logs_sha256=json_hash([[str(path), path.stat().st_size, path.stat().st_mtime_ns] for path in logs]),
                    source_history_frames=4, scene_count=len(index), num_shards=len(keys),
                    torch_version=str(torch.__version__), torch_cuda=torch.version.cuda, gpu_model=torch.cuda.get_device_name(device),
                    dtype="float32", batch_order="original capture rank, batch, row, including tail batches")
    identity = json_hash(manifest)
    with (root / "manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "manifest.json"
        if path.exists() and read_json(path) != manifest:
            raise ValueError("Existing output contains a different feature cache manifest")
        if not path.exists():
            save_json(path, manifest)
    work = [k for k in keys if k in chosen and int(k.split("/")[0].split("_")[1]) % world == rank]
    for i, key in enumerate(work):
        prepare_shard(agent, index, device, capture, key, root, identity, report)
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(work):
            print(f"rank={rank} original batches {i+1}/{len(work)}, {key}", flush=True)
    if world > 1:
        dist.barrier()
    if rank == 0:
        finalize(root, sorted(chosen), identity, index, report, partial=chosen != set(keys))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
