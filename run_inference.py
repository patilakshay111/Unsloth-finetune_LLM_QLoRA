"""Generate a response from the fine-tuned model."""

import argparse

import torch
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

from config import CONFIG, DEFAULT_QUESTION, SYSTEM_PROMPT, Config
from prepare_model import get_device


def generate(model, tokenizer, question: str = DEFAULT_QUESTION, cfg: Config = CONFIG) -> str:
    """Run one prompt through the (already fine-tuned) model."""
    tokenizer = get_chat_template(tokenizer, chat_template=cfg.chat_template)
    FastLanguageModel.for_inference(model)

    message = SYSTEM_PROMPT.format(question)
    messages = [{"role": "user", "content": message}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(get_device())

    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=cfg.max_new_tokens,
        use_cache=True,
        temperature=cfg.temperature,
        min_p=cfg.min_p,
    )
    return tokenizer.batch_decode(outputs)[0]


def load_saved_model(model_dir: str, cfg: Config = CONFIG):
    """Load a model saved with `save_pretrained` (base weights + LoRA adapter)."""
    return FastLanguageModel.from_pretrained(
        model_name=model_dir,
        max_seq_length=cfg.max_seq_length,
        dtype=cfg.dtype,
        load_in_4bit=cfg.load_in_4bit and torch.cuda.is_available(),
    )


def main():
    parser = argparse.ArgumentParser(description="Run inference with the fine-tuned model")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument(
        "--model-dir",
        default=CONFIG.model_output_dir,
        help="Directory created by `save_pretrained`",
    )
    opts = parser.parse_args()

    model, tokenizer = load_saved_model(opts.model_dir)
    print(generate(model, tokenizer, opts.question))


if __name__ == "__main__":
    main()
