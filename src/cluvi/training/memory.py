"""Batch-one supervised loss and memory diagnostics."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..core.coordinates import image_sizes


def describe(batch, processor):
    sizes = image_sizes(batch, processor)
    merge = processor.image_processor.merge_size
    visual = int((batch["image_grid_thw"].prod(-1) // merge**2).sum())
    length = batch["input_ids"].shape[1]
    return dict(image_count=len(sizes), processed_wh=sizes, visual_tokens=visual,
                text_tokens=length - visual, sequence_length=length,
                supervised_tokens=int((batch["labels"][:, 1:] != -100).sum()))


def chunked_loss(head, hidden, targets, chunk):
    def part(x, y):
        return F.cross_entropy(head(x).float(), y, reduction="sum")

    return sum(checkpoint(part, x, y, use_reentrant=False)
               for x, y in zip(hidden.split(chunk), targets.split(chunk))) / targets.numel()


def offload_hidden(width):
    # Only offload large residual activations, never model weights.
    def pack(x):
        if x.is_cuda and x.ndim == 3 and x.shape[-1] == width and not x.is_leaf:
            return x.device, x.cpu()
        return None, x.detach()

    def unpack(pair):
        device, x = pair
        return x.to(device) if device else x

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def retry_caps(max_pixels, minimum, attempts, factor):
    if attempts < 1 or not 0 < minimum <= max_pixels or not 0 < factor < 1:
        raise ValueError("Invalid adaptive retry settings")
    caps = []
    for _ in range(attempts):
        if max_pixels <= minimum:
            break
        max_pixels = max(minimum, int(max_pixels * factor))
        caps.append(max_pixels)
    return caps


def guarded_update(update, batch, event, optimizer):
    """Return None only for a recoverable CUDA OOM before optimizer mutation."""
    import gc
    optimizer.zero_grad(set_to_none=True)
    try:
        return update(batch, event)
    except torch.cuda.OutOfMemoryError as exc:
        event["error"] = str(exc)
        event["fatal"] = event.get("phase") not in {"transfer", "forward", "loss", "backward", "clip"}
    finally:
        optimizer.zero_grad(set_to_none=True)
    # The exception traceback (and its graph) must be gone before collecting.
    gc.collect()
    torch.cuda.empty_cache()
    return None


def smaller_batches(item, original, caps, minimum, collator, processor, skipped):
    previous = original
    for cap in caps:
        batch = collator([item], pixels={"min_pixels": minimum, "max_pixels": cap})
        info = describe(batch, processor)
        if info["image_count"] != original["image_count"]:
            raise RuntimeError("Adaptive retry changed image count")
        if (info["visual_tokens"] >= previous["visual_tokens"]
                or info["processed_wh"] == previous["processed_wh"]):
            skipped.append(dict(cap=cap, **info))
            continue
        yield cap, batch, info
        previous = info
