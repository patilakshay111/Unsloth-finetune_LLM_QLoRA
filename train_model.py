"""Build the SFTTrainer and run training."""

import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from unsloth import is_bfloat16_supported

from config import CONFIG, Config


def build_trainer(model, tokenizer, dataset, cfg: Config = CONFIG) -> SFTTrainer:
    cuda = torch.cuda.is_available()

    return SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=cfg.max_seq_length,
        dataset_num_proc=cfg.dataset_num_proc,
        packing=cfg.packing,
        args=TrainingArguments(
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            warmup_steps=cfg.warmup_steps,
            max_steps=cfg.max_steps,
            learning_rate=cfg.learning_rate,
            fp16=cuda and not is_bfloat16_supported(),
            bf16=cuda and is_bfloat16_supported(),
            logging_steps=cfg.logging_steps,
            optim="adamw_8bit" if cuda else "adamw_torch",
            weight_decay=cfg.weight_decay,
            lr_scheduler_type=cfg.lr_scheduler_type,
            seed=cfg.seed,
            output_dir=cfg.output_dir,
            report_to=cfg.report_to,
        ),
    )


def train(model, tokenizer, dataset, cfg: Config = CONFIG):
    trainer = build_trainer(model, tokenizer, dataset, cfg)
    stats = trainer.train()
    return trainer, stats
