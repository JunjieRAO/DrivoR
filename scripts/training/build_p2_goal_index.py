"""Build a token-indexed P2 bank from existing navtrain simulations; no simulator is run."""
import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from navsim.planning.training.p2_goal_dataset import SCHEMA


FIVE = ("nc", "dac", "ddc", "ttc", "comfort")
EGO, SLOW, FAST = 7, 0, 14    # Source slots. Output slots are (human, slow, fast).


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode_pose(pose):
    x, y, yaw = pose
    return x, y, np.cos(yaw), np.sin(yaw)


def build(full, partial, output):
    with (full / "index.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    records.sort(key=lambda r: r["token"])
    tokens = np.asarray([r["token"] for r in records])
    n = len(tokens)
    if n != 103288 or len(np.unique(tokens)) != n:
        raise ValueError("Expected 103,288 distinct official navtrain metric tokens")
    index = {t: i for i, t in enumerate(tokens)}
    poses = np.zeros((n, 3, 4), np.float32)
    valid = np.zeros((n, 3), bool)
    fm_valid = np.zeros(n, bool)
    by_log = defaultdict(list)
    missing_full = set()
    for r in records:
        if r["status"] == "ok":
            by_log[r["log_name"]].append((int(r["row_index"]), r["token"]))
        else:
            missing_full.add(r["token"])

    def read_full(item):
        name, rows = item
        rows.sort()
        token_list = [r[1] for r in rows]
        if [r[0] for r in rows] != list(range(len(rows))):
            raise ValueError(f"Invalid row index for {name}")
        with np.load(full / "shards" / (name + ".npz"), allow_pickle=False) as src:
            if src["tokens"].tolist() != token_list:
                raise ValueError(f"Shard token mismatch at {name}")
            both = [SLOW, FAST]
            hard = np.logical_and.reduce([src[k][:, both] == 1 for k in FIVE])
            if not np.array_equal(hard, src["hard_qualified"][:, both]):
                raise ValueError(f"Qualification disagrees with component labels at {name}")
            values = np.stack((src["goals"][:, EGO], *src["sim_goals"][:, both].transpose(1, 0, 2)), axis=1)
            return [index[t] for t in token_list], values, hard

    with ThreadPoolExecutor(max_workers=4) as pool:
        for ids, values, hard in pool.map(read_full, by_log.items()):
            poses[ids] = values
            valid[ids, 0] = fm_valid[ids] = True
            valid[ids, 1:] = hard

    windows_path, slow_path = partial / "partial_windows.json", partial / "partial_slow_details.json"
    windows = json.loads(windows_path.read_text())
    slow = json.loads(slow_path.read_text())
    if {r["token"] for r in windows} != missing_full or len(windows) != len(missing_full):
        raise ValueError("Partial windows do not cover the gaps in the full shards")
    if not {r["token"] for r in slow} <= missing_full or len({r["token"] for r in slow}) != len(slow):
        raise ValueError("Partial slow simulations do not match missing shard tokens")
    for r in windows:
        i = index[r["token"]]
        j = r["timed_4s_index"]
        if j is not None:
            if not 1 <= j <= len(r["rel_future"]) or abs(r["offsets_us"][j] - 4_000_000) > 16_000:
                raise ValueError(f"Bad timestamp-aligned expert for {r['token']}")
            poses[i, 0] = encode_pose(r["rel_future"][j - 1])
            valid[i, 0] = True
        fm_valid[i] = r["first_gap_step"] > 8
    # Each source is qualified independently. Absence of a recorded slow simulation
    # is an unavailable alternative, never an instruction that the mode is unsafe.
    for r in slow:
        i = index[r["token"]]
        passed = all(r["five_scores"][k] == 1 for k in FIVE)
        if passed != r["hard"]:
            raise ValueError(f"Partial slow qualification mismatch at {r['token']}")
        if valid[i, 0]:
            np.testing.assert_allclose(poses[i, 0, :2], r["expert_xy"], atol=2e-6, rtol=1e-6)
        poses[i, 1] = encode_pose(r["simulated_pose"])
        valid[i, 1] = passed

    poses[~valid] = 0
    if (not np.isfinite(poses).all() or (fm_valid & ~valid[:, 0]).any() or
            not np.allclose(np.linalg.norm(poses[valid][:, 2:], axis=1), 1, rtol=0, atol=2e-5)):
        raise ValueError("Invalid P2 pose or heading")
    counts = valid.sum(axis=0).tolist()
    if counts != [103209, 97022, 88203] or int(fm_valid.sum()) != 102608:
        raise ValueError(f"Unexpected production bank coverage: {counts}, FM={fm_valid.sum()}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        name = stream.name
        try:
            np.savez_compressed(stream, schema=SCHEMA, tokens=tokens, poses=poses, valid=valid,
                                fm_valid=fm_valid)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            os.unlink(name)
            raise
    os.replace(name, output)
    stats = dict(schema=SCHEMA, token_count=n, hard_qualified=FIVE, minimum_spacing_m=0,
                 source_columns={"human_4s": EGO, "slow_3s": SLOW, "fast_5s": FAST},
                 n_human=counts[0], n_slow=counts[1], n_fast=counts[2], fm_valid=int(fm_valid.sum()),
                 labels_per_scene=np.bincount(valid.sum(1), minlength=4).tolist(),
                 expert_absent_with_slow=int((~valid[:, 0] & valid[:, 1]).sum()),
                 expert_absent_with_fast=int((~valid[:, 0] & valid[:, 2]).sum()),
                 full_index_sha256=hash_file(full / "index.csv"), full_manifest_sha256=hash_file(full / "manifest.json"),
                 partial_windows_sha256=hash_file(windows_path), partial_slow_sha256=hash_file(slow_path),
                 archive_sha256=hash_file(output))
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--partial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.full, args.partial, args.output)
