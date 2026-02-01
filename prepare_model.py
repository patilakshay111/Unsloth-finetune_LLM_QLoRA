"""Load the quantized base model and attach LoRA adapters."""

import torch
from unsloth import FastLanguageModel

from config import CONFIG, Config


def get_device() -> str:
    """Return the device the pipeline will run on."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_base_model(cfg: Config = CONFIG):
    """Load the 4-bit quantized Llama model and its tokenizer."""
    if cfg.load_in_4bit and not torch.cuda.is_available():
        print(
            "WARNING: 4-bit quantization (bitsandbytes) needs a CUDA GPU. "
            "Falling back to load_in_4bit=False; this needs roughly 12 GB of RAM "
            "and will be very slow on CPU."
        )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model_name,
        max_seq_length=cfg.max_seq_length,
        dtype=cfg.dtype,
        load_in_4bit=cfg.load_in_4bit and torch.cuda.is_available(),
    )
    return model, tokenizer


def attach_lora(model, cfg: Config = CONFIG):
    """Attach QLoRA adapters to the model."""
    return FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        target_modules=list(cfg.target_modules),
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias=cfg.lora_bias,
        use_gradient_checkpointing=cfg.use_gradient_checkpointing,
        random_state=cfg.random_state,
        use_rslora=cfg.use_rslora,
        loftq_config=cfg.loftq_config,
    )
