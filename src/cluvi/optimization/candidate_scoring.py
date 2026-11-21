import json

import torch

from ..core.common import GROUP_DEFECTS


def build_candidates(tokenizer):
    candidates = []

    for group, defects in GROUP_DEFECTS.items():
        for defect in defects:
            pair = json.dumps(
                {"group6": group, "defect": defect},
                ensure_ascii=False,
                separators=(",", ":"),
            )

            # Score the classification prefix including its delimiter.
            text = pair[:-1] + ","

            ids = tokenizer.encode(
                text,
                add_special_tokens=False,
            )

            candidates.append({
                "group6": group,
                "defect": defect,
                "token_ids": ids,
            })

    shared = 0

    for tokens in zip(*(c["token_ids"] for c in candidates)):
        if len(set(tokens)) != 1:
            break
        shared += 1

    return candidates, shared


def append_candidate(inputs, candidate_ids):
    result = dict(inputs)
    device = inputs["input_ids"].device

    ids = torch.tensor(
        [candidate_ids],
        dtype=torch.long,
        device=device,
    )

    result["input_ids"] = torch.cat(
        [inputs["input_ids"], ids],
        dim=1,
    )

    count = len(candidate_ids)

    for key in (
        "attention_mask",
        "mm_token_type_ids",
        "token_type_ids",
    ):
        if key not in inputs:
            continue

        original = inputs[key]

        fill = original.new_full(
            (original.shape[0], count),
            1 if key == "attention_mask" else 0,
        )

        result[key] = torch.cat(
            [original, fill],
            dim=1,
        )

    return result


@torch.inference_mode()
def score_candidates(model, inputs, candidates, shared):
    prompt_length = inputs["input_ids"].shape[1]
    device = inputs["input_ids"].device

    scores = []

    for candidate in candidates:
        token_ids = candidate["token_ids"]

        batch = append_candidate(
            inputs,
            token_ids,
        )

        positions = torch.arange(
            prompt_length + shared - 1,
            prompt_length + len(token_ids) - 1,
            device=device,
        )

        targets = torch.tensor(
            token_ids[shared:],
            dtype=torch.long,
            device=device,
        )

        output = model(
            **batch,
            use_cache=False,
            logits_to_keep=positions,
        )

        logits = output.logits[0].float()

        if logits.shape[0] != targets.numel():
            raise RuntimeError("Candidate score alignment failed")

        log_probs = torch.log_softmax(logits, dim=-1)

        selected = log_probs.gather(
            1, targets[:, None]
        ).squeeze(1)

        scores.append({
            "group6": candidate["group6"],
            "defect": candidate["defect"],
            "sum_logprob": selected.sum().item(),
            "mean_logprob": selected.mean().item(),
            "n_tokens": targets.numel(),
        })

        del output, logits, log_probs, selected, batch

    return sorted(
        scores,
        key=lambda x: x["sum_logprob"],
        reverse=True,
    )
