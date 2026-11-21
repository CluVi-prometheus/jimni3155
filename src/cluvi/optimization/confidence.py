import math
import re

import torch


FIELDS = (
    "part_scope",
    "part",
    "group6",
    "defect",
    "visibility",
)


def field_confidence(tokenizer, token_ids, scores):
    ids = token_ids.tolist()

    if len(ids) != len(scores):
        raise RuntimeError("Generation score length mismatch")

    def decode(tokens):
        return tokenizer.decode(
            tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

    text = decode(ids)
    boundaries = [0]

    for i in range(1, len(ids) + 1):
        prefix = decode(ids[:i])

        if not text.startswith(prefix):
            return {}

        boundaries.append(len(prefix))

    result = {}

    for field in FIELDS:
        pattern = rf'"{field}"\s*:\s*"([^"]*)"'
        match = re.search(pattern, text)

        if match is None:
            continue

        start, end = match.span(1)

        positions = [
            i for i in range(len(ids))
            if boundaries[i] < end
            and boundaries[i + 1] > start
            and boundaries[i + 1] > boundaries[i]
        ]

        if not positions:
            continue

        log_probs = []
        entropies = []
        margins = []

        for i in positions:
            logits = scores[i][0].float()
            log_p = torch.log_softmax(logits, dim=-1)
            p = log_p.exp()

            entropy = -torch.special.xlogy(p, p).sum()
            top2 = logits.topk(2).values

            log_probs.append(log_p[ids[i]].item())
            entropies.append(entropy.item())
            margins.append((top2[0] - top2[1]).item())

        n = len(positions)
        mean_logp = sum(log_probs) / n

        result[field] = {
            "value": match.group(1),
            "n_tokens": n,
            "mean_logprob": mean_logp,
            "geometric_mean_prob": math.exp(mean_logp),
            "min_prob": math.exp(min(log_probs)),
            "mean_entropy": sum(entropies) / n,
            "mean_margin": sum(margins) / n,
        }

    return result
