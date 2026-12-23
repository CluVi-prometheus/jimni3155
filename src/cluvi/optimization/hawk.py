from hawk import HawkConfig, configure_model, get_last_pruning_stats


class HawkOptimizer:
    def __init__(self, model, keep_ratio):
        if not 0 < keep_ratio <= 1:
            raise ValueError("keep_ratio must be in (0, 1]")

        self.model = (
            model.get_base_model()
            if hasattr(model, "get_base_model")
            else model
        )
        self.config = HawkConfig(
            keep_ratio=keep_ratio,
            score_normalization="l2",
        )

    def prepare(self):
        configure_model(self.model, self.config)

    def stats(self, input_tokens, visual_tokens):
        stats = get_last_pruning_stats(self.model)

        if not isinstance(stats, dict):
            raise RuntimeError("Missing HAWK pruning statistics")

        original = stats["original_visual_tokens"]
        kept = stats["kept_visual_tokens"]
        removed = stats["removed_visual_tokens"]

        if original != visual_tokens:
            raise RuntimeError("Original visual token mismatch")

        if stats["original_total_tokens"] != input_tokens:
            raise RuntimeError("Original input token mismatch")

        if not 0 < kept <= original:
            raise RuntimeError("Invalid retained token count")

        if removed != original - kept:
            raise RuntimeError("Removed token mismatch")

        if stats["kept_total_tokens"] != input_tokens - removed:
            raise RuntimeError("Retained prompt length mismatch")

        if stats["keep_ratio_requested"] != self.config.keep_ratio:
            raise RuntimeError("Requested keep ratio mismatch")

        if abs(stats["keep_ratio_actual"] - kept / original) > 1e-9:
            raise RuntimeError("Actual keep ratio mismatch")

        if self.config.keep_ratio < 1 and original > 1:
            if not stats["applied"] or kept >= original:
                raise RuntimeError("HAWK pruning was not applied")

        return dict(stats)
