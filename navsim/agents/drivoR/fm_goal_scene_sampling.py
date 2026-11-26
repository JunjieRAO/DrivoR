"""Deterministic navtrain bucket sampling and the scene-level NFT activity journal."""
import random


def bucket_batches(pool, quota, rng):
    """Draw one quota at a time. Each complete pass visits every scene exactly once."""
    if quota < 0 or quota > len(pool):
        raise ValueError("The scene quota must fit in its bucket")
    order = []
    cursor = 0
    while True:
        batch = order[cursor:cursor + quota]
        cursor += len(batch)
        need = quota - len(batch)
        if need:
            order = list(pool)
            rng.shuffle(order)
            if batch:
                # A round can straddle two passes. Reserve its old suffix, draw fresh
                # tokens for the new prefix, and return the reserved ones to this pass.
                reserved = set(batch)
                prefix = [token for token in order if token not in reserved][:need]
                chosen = set(prefix)
                remainder = [token for token in order if token not in chosen]
                rng.shuffle(remainder)
                order = prefix + remainder
            batch.extend(order[:need])
            cursor = need
        yield batch


def shuffled_scene_rounds(pools, groups, quotas, seed, *, completed=0):
    """Replay completed permutations without consuming any training random numbers."""
    if completed < 0:
        raise ValueError("completed must be nonnegative")
    buckets = [(group, bucket_batches(pools[group], quota, random.Random(
        f"drivor-goal-nft-shuffled-cycles-v1/{seed}/bucket/{group}")))
               for group, quota in zip(groups, quotas, strict=True)]
    round_id = 0
    while True:
        round_id += 1
        selected = [(token, group) for group, batches in buckets for token in next(batches)]
        if round_id > completed:
            rng = random.Random(f"drivor-goal-nft-shuffled-cycles-v1/{seed}/round/{round_id}")
            rng.shuffle(selected)
            yield selected


def scene_token_record(selected, rank_active, group_counts):
    """Link post-rescue NFT rows to exact scheduled scene IDs and verify DDP ownership."""
    scheduled = {token for token, _ in selected}
    if len(scheduled) != len(selected):
        raise RuntimeError("A scene was scheduled twice in one round")
    active = set()
    for rank, tokens in enumerate(rank_active):
        shard = {token for token, _ in selected[rank::len(rank_active)]}
        if len(tokens) != len(set(tokens)) or not set(tokens) <= shard:
            raise RuntimeError(f"Unexpected or repeated active scene on rank {rank}")
        active.update(tokens)
    record = {group: {"scheduled": [], "active": []} for group in group_counts}
    for token, group in selected:
        record[group]["scheduled"].append(token)
        if token in active:
            record[group]["active"].append(token)
    for group, counts in group_counts.items():
        if (len(record[group]["scheduled"]) != counts["scenes"]
                or len(record[group]["active"]) != counts["active_scenes"]):
            raise RuntimeError(f"Scene identities disagree with NFT activity counters in {group}")
    return record
