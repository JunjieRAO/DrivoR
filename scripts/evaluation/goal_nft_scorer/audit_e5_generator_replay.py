"""Measure the E5 training replay at saved checkpoints before scoring its archived navtest bank."""
import argparse
import json
from pathlib import Path

import torch


DIT = "agent._drivor_model.fm_generator.dit."


def compare_tensors(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("E5 replay model keys differ")
    changed = []
    size = 0
    changed_elements = 0
    max_abs = 0.0
    for key, before in reference.items():
        after = candidate[key]
        if before.shape != after.shape or before.dtype != after.dtype:
            raise ValueError(f"E5 replay architecture differs at {key}")
        size += before.numel()
        if torch.equal(before, after):
            continue
        changed.append(key)
        changed_elements += int(torch.count_nonzero(before != after))
        difference = (after.double() - before.double()).abs().max()
        if not torch.isfinite(difference):
            raise ValueError(f"Nonfinite E5 replay difference at {key}")
        max_abs = max(max_abs, float(difference))
    return {"tensors": len(reference), "elements": size, "changed_tensors": len(changed),
            "changed_elements": changed_elements, "max_abs": max_abs, "changed_names": changed}


def audit_round(reference, candidate, round_id):
    filename = f"round_{round_id:03}.ckpt"
    archive, replay = [torch.load(path / filename, map_location="cpu", weights_only=False, mmap=True)
                       for path in (reference, candidate)]
    if any(data["global_step"] != round_id for data in (archive, replay)):
        raise ValueError("Wrong E5 replay round")
    current_old = []
    frozen = []
    rngs = []
    for data in (archive, replay):
        state = data["state_dict"]
        current_old.append(({k: t for k, t in state.items() if k.startswith(DIT)},
                            data["nft_training_state"]["old_state_dict"]))
        frozen.append({k: t for k, t in state.items() if not k.startswith(DIT)})
        rngs.append(data["nft_training_state"]["rng_by_rank"])
    if not current_old[0][0] or not frozen[0] or len(rngs[0]) != 4 or len(rngs[1]) != 4:
        raise ValueError("Missing E5 FM, frozen tensors, or four-rank RNG state")
    rng_equal = {}
    for rank, (a, b) in enumerate(zip(*rngs, strict=True)):
        if a.keys() != b.keys():
            raise ValueError(f"E5 rank {rank} RNG formats differ")
        rng_equal[str(rank)] = {k: (torch.equal(a[k], b[k]) if isinstance(a[k], torch.Tensor) else a[k] == b[k])
                                for k in a}
    return {"dit": compare_tensors(current_old[0][0], current_old[1][0]),
            "frozen_native_model": compare_tensors(*frozen),
            "old_generator": compare_tensors(current_old[0][1], current_old[1][1]),
            "rng_equal_by_rank": rng_equal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "candidate", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--rounds", nargs="+", type=int, default=(25, 50, 100))
    args = parser.parse_args()
    if args.reference.resolve() == args.candidate.resolve():
        parser.error("The E5 archive and replay must be distinct directories")
    records = {str(r): audit_round(args.reference, args.candidate, r) for r in args.rounds}
    for paths in records.values():
        print({key: paths[key]["max_abs"] for key in ("dit", "frozen_native_model", "old_generator")}, flush=True)
    args.output.write_text(json.dumps({"reference": str(args.reference.resolve()),
                                      "candidate": str(args.candidate.resolve()), "rounds": records},
                                     indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if any(record["frozen_native_model"]["changed_tensors"] for record in records.values()):
        raise RuntimeError("E5 frozen tensors changed; inspect the replay audit before evaluating the scorer")


if __name__ == "__main__":
    main()
