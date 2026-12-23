import hashlib

import torch
import hawk.pruning as pruning

from .hawk import HawkOptimizer


class RandomOptimizer(HawkOptimizer):
    def __init__(self, model, keep_ratio, seed=42):
        super().__init__(model, keep_ratio)

        self.seed = seed
        self.row_seed = None
        self.original_selector = pruning.select_keep_indices
        pruning.select_keep_indices = self.select_keep_indices

    def prepare(self, row_id):
        key = f"{self.seed}:{row_id}".encode()
        digest = hashlib.sha256(key).digest()

        self.row_seed = int.from_bytes(
            digest[:8], "little"
        ) % (2**63)

        super().prepare()

    def select_keep_indices(
        self,
        visual_indices,
        visual_scores,
        sequence_length,
        keep_ratio,
        min_visual_tokens=1,
    ):
        if self.row_seed is None:
            raise RuntimeError("Random seed was not initialized")

        generator = torch.Generator(
            device=visual_indices.device
        )
        generator.manual_seed(self.row_seed)

        scores = torch.randperm(
            visual_indices.numel(),
            generator=generator,
            device=visual_indices.device,
        )

        return self.original_selector(
            visual_indices,
            scores,
            sequence_length,
            keep_ratio,
            min_visual_tokens,
        )
