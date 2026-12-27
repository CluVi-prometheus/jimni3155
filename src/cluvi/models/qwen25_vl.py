import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration


def build_processor(config):
    m = config["model"]
    return AutoProcessor.from_pretrained(m["id"], revision=m.get("revision", "main"),
                                         min_pixels=m["min_pixels"], max_pixels=m["max_pixels"])


def build_model(config, training=False):
    m = config["model"]
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if m.get("precision") == "bf16" and dtype != torch.bfloat16:
        raise RuntimeError("This configuration requires BF16 support")
    quant = None
    if m["quantization"] == "4bit":
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        m["id"], revision=m.get("revision", "main"), torch_dtype=dtype, quantization_config=quant, device_map={"": 0},
        attn_implementation="sdpa",
    )
    if training:
        model.config.use_cache = False
    return model
