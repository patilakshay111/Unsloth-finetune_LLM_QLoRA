"""Single source of truth for the fine-tuning pipeline.

Every hyperparameter, prompt and path used by the pipeline lives here.
Override any field by editing this file or by constructing your own Config.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


R1_PROMPT = """You are a reflective assistant engaging in thorough, iterative reasoning, mimicking human stream-of-consciousness thinking. Your approach emphasizes exploration, self-doubt, and continuous refinement before coming up with an answer.
<problem>
{}
</problem>

{}
{}
"""

SYSTEM_PROMPT = """You are a reflective assistant engaging in thorough, iterative reasoning, mimicking human stream-of-consciousness thinking. Your approach emphasizes exploration, self-doubt, and continuous refinement before coming up with an answer.
<problem>
{}
</problem>
"""

DEFAULT_QUESTION = "How many 'r's are present in 'strawberry'?"


@dataclass
class Config:
    # Base model -----------------------------------------------------------
    model_name: str = "unsloth/Llama-3.2-3B-Instruct"
    max_seq_length: int = 2048
    dtype: Optional[str] = None  # None = auto-detect (float16 on T4/V100, bf16 on Ampere+)
    load_in_4bit: bool = True

    # LoRA adapters --------------------------------------------------------
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_bias: str = "none"
    target_modules: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    )
    use_gradient_checkpointing: str = "unsloth"
    random_state: int = 3407
    use_rslora: bool = False
    loftq_config: Optional[object] = None

    # Dataset --------------------------------------------------------------
    dataset_name: str = "ServiceNow-AI/R1-Distill-SFT"
    dataset_config: str = "v0"
    dataset_split: str = "train"
    dataset_num_proc: int = 2
    packing: bool = False

    # Trainer / training arguments -----------------------------------------
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 5
    max_steps: int = 60
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    lr_scheduler_type: str = "linear"
    seed: int = 3407
    output_dir: str = "outputs"
    report_to: str = "none"
    logging_steps: int = 1

    # Generation -----------------------------------------------------------
    max_new_tokens: int = 1024
    temperature: float = 1.5
    min_p: float = 0.1
    chat_template: str = "llama-3.1"

    # Export paths ---------------------------------------------------------
    model_output_dir: str = "Akshay-004-3B"
    gguf_output_dir: str = "Akshay-004-3B-GGUF"
    ollama_model_name: str = "unsloth_model"


CONFIG = Config()
