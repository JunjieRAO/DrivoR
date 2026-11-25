"""Write a progress record each minute until this evaluation process exits."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pid", type=int, required=True)
    args = parser.parse_args()
    root = args.output
    offset = 0
    ranks = {}
    feature_ranks = {}
    stage = "initializing"
    last_message = ""
    last_error = ""
    deadline = time.monotonic()
    while True:
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        status_file = root / "run_status.tsv"
        status = status_file.read_text().strip().split("\t") if status_file.exists() else []
        log = root / "paired_evaluation.log"
        if log.exists():
            with log.open("rb") as f:
                f.seek(offset)
                lines = f.read().decode("utf-8", errors="replace").splitlines()
                offset = f.tell()
            for line in lines:
                if line.strip():
                    last_message = line[-400:]
                if "stage=official_features action=prepare" in line:
                    stage = "official_features"
                if "stage=official_features action=ready" in line:
                    stage = "official_features_ready"
                if "stage=paired_groups" in line:
                    stage = "paired_groups"
                if "stage=deployment" in line:
                    stage = "deployment"
                cache_progress = re.search(r"rank=(\d+) original batches (\d+)/(\d+)", line)
                if cache_progress:
                    rank, complete, total = map(int, cache_progress.groups())
                    feature_ranks[str(rank)] = [complete, total]
                match = re.search(r"start navtest round=(\d+)", line)
                if match:
                    stage = "round_" + match.group(1).zfill(3)
                progress = re.search(r"round=(\d+) rank=(\d+) complete=(\d+)/(\d+) resumed=(\d+)", line)
                if progress:
                    rnd, rank, done, total, resumed = map(int, progress.groups())
                    ranks.setdefault(str(rnd), {})[str(rank)] = [done+resumed, total+resumed]
                if re.search(r"AssertionError|ValueError:|RuntimeError:|ChildFailedError:|OSError:|KeyError:|No space left on device|CUDA out of memory", line):
                    if "ChildFailedError" not in line or not last_error:
                        last_error = line[-500:]
        owner_alive = Path(f"/proc/{args.pid}").exists()
        terminal = ((len(status) == 3 and status[1] != "started") or not owner_alive)
        scene_files = {}
        for path in sorted(root.glob("round_[0-9][0-9][0-9]/scenes")):
            with os.scandir(path) as entries:
                scene_files[path.parent.name] = sum(1 for entry in entries if entry.name.endswith(".npz"))
        record = dict(observed=now, pid=args.pid, owner_alive=owner_alive, terminal=terminal,
                      status=status, stage=stage, scenes=scene_files, rank_progress=ranks,
                      feature_progress=feature_ranks,
                      feature_shards=sum(1 for _ in (root / "official_features").glob("rank_*/batch_*.json")) if stage == "official_features" else None,
                      error=last_error, last_message=last_message)
        payload = json.dumps(record, ensure_ascii=False)
        with (root / "minute_status.jsonl").open("a") as f:
            f.write(payload+"\n")
        tmp = root / f".minute_status.{args.pid}.tmp"
        tmp.write_text(payload+"\n")
        os.replace(tmp, root/"minute_status.json")
        if terminal:
            return
        deadline = max(deadline+60, time.monotonic())
        time.sleep(max(0, deadline-time.monotonic()))


if __name__ == "__main__":
    main()
