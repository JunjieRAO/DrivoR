"""Round-boundary state for resuming distributed FM1 NFT training."""

import random

import numpy as np
import torch
import torch.distributed as dist


_GENERATOR_PREFIX = "agent._drivor_model.fm_generator."
_FORMAT_VERSION = 1
# Only the requested stopping point, checkpoint schedule and file locations
# may change between stages. All settings affecting training are compared.
_STAGE_FIELDS = {"rounds", "epochs", "save_rounds", "output_dir", "resume_from", "round"}


def gather_rng_states(device):
    """Capture the process RNGs on each rank, returning them in rank order on rank zero."""
    device = torch.device(device)
    name, keys, position, has_gauss, cached_gauss = np.random.get_state()
    local = {
        "python": random.getstate(),
        # Built-in types also allow weights_only readers of the evaluation checkpoint.
        "numpy": (name, keys.tolist(), position, has_gauss, cached_gauss),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [local]
    gathered = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(local, gathered, dst=0)
    return gathered


def training_state(old, optimizer, rng_states):
    """Add this payload to the native evaluation checkpoint before its atomic save."""
    return {
        "format_version": _FORMAT_VERSION,
        "old_state_dict": {k: value.detach().cpu() for k, value in old.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_by_rank": rng_states,
    }


def load_training_checkpoint(path, metadata):
    """Read and validate an entire completed round before restoring model state."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    state = checkpoint.get("nft_training_state")
    if not isinstance(state, dict) or state.get("format_version") != _FORMAT_VERSION:
        raise ValueError(f"{path} has no supported full NFT training state for resumption")
    missing = {"old_state_dict", "optimizer_state_dict", "rng_by_rank"} - state.keys()
    if missing:
        raise ValueError(f"Incomplete NFT training checkpoint: missing {sorted(missing)}")
    saved = checkpoint["nft"]
    mismatched = sorted(
        key for key in (saved.keys() | metadata.keys()) - _STAGE_FIELDS
        if key not in saved or key not in metadata or saved[key] != metadata[key]
    )
    if mismatched:
        raise ValueError(f"Incompatible NFT training configuration for resume: {', '.join(mismatched)}")
    completed = checkpoint["global_step"]
    if (not isinstance(completed, int) or completed < 1 or saved["round"] != completed
            or checkpoint["epoch"] != (completed - 1) // saved["rounds_per_epoch"]):
        raise ValueError("NFT checkpoint has inconsistent completed round or epoch")
    if len(state["rng_by_rank"]) != saved["world_size"]:
        raise ValueError("NFT checkpoint RNG state count differs from the saved world size")
    return checkpoint


def restore_training_checkpoint(checkpoint, current, old, optimizer, device, rank):
    """Restore parameters, AdamW state and process-local RNGs; return the completed round."""
    device = torch.device(device)
    state = checkpoint["nft_training_state"]
    rng = state["rng_by_rank"][rank]
    if (rng["torch_cuda"] is not None) != (device.type == "cuda"):
        raise ValueError("NFT checkpoint RNG device type differs from the training device")
    current.load_state_dict({
        key[len(_GENERATOR_PREFIX):]: value
        for key, value in checkpoint["state_dict"].items() if key.startswith(_GENERATOR_PREFIX)
    })
    old.load_state_dict(state["old_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])

    random.setstate(rng["python"])
    name, keys, position, has_gauss, cached_gauss = rng["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(rng["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["torch_cuda"], device=device)
    return checkpoint["global_step"]
