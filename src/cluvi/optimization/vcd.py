import math

import torch
from transformers import LogitsProcessor


class VCDProcessor(LogitsProcessor):
    def __init__(self, alpha=0.25, beta=0.1):
        if alpha < 0:
            raise ValueError("alpha must be nonnegative")

        if not 0 < beta <= 1:
            raise ValueError("beta must be in (0, 1]")

        self.alpha = alpha
        self.beta = beta

        self.steps = 0
        self.changed_tokens = 0
        self.first_logit_delta = None

    def __call__(self, input_ids, scores):
        if scores.shape[0] != 2:
            raise RuntimeError("VCD requires exactly two branches")

        if not torch.equal(input_ids[0], input_ids[1]):
            raise RuntimeError("VCD generation prefixes diverged")

        original = scores[0].float()
        distorted = scores[1].float()

        finite = torch.isfinite(original) & torch.isfinite(distorted)

        if self.steps == 0:
            self.first_logit_delta = (
                (original[finite] - distorted[finite])
                .abs().mean().item()
            )

        if self.alpha == 0:
            combined = original.clone()

        else:
            cutoff = original.max() + math.log(self.beta)

            allowed = (
                torch.isfinite(original)
                & (original >= cutoff)
            )

            if not torch.isfinite(distorted[allowed]).all():
                raise RuntimeError("Inconsistent branch logit masks")

            combined = torch.full_like(original, -torch.inf)

            combined[allowed] = (
                (1 + self.alpha) * original[allowed]
                - self.alpha * distorted[allowed]
            )

        self.changed_tokens += int(
            combined.argmax().item() != original.argmax().item()
        )

        self.steps += 1

        # Both branches must generate the same next token.
        return combined.unsqueeze(0).expand(2, -1).clone()

    def stats(self):
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "steps": self.steps,
            "changed_tokens": self.changed_tokens,
            "first_logit_delta": self.first_logit_delta,
        }


def combine_inputs(original, distorted):
    if set(original.keys()) != set(distorted.keys()):
        raise RuntimeError("VCD branch input keys differ")

    supported = {
        "input_ids",
        "attention_mask",
        "mm_token_type_ids",
        "token_type_ids",
        "pixel_values",
        "image_grid_thw",
    }

    if set(original.keys()) - supported:
        raise RuntimeError(
            f"Unexpected inputs: {set(original.keys()) - supported}"
        )

    result = {}

    for key in original:
        a, b = original[key], distorted[key]

        if a.shape != b.shape:
            raise RuntimeError(f"Branch shape mismatch: {key}")

        if key != "pixel_values" and not torch.equal(a, b):
            raise RuntimeError(f"Branch input mismatch: {key}")

        result[key] = torch.cat([a, b], dim=0)

    return result
