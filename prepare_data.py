"""Load and format the ServiceNow R1-Distill-SFT dataset."""

from datasets import load_dataset

from config import CONFIG, R1_PROMPT, Config


def formatting_prompts_func(examples, eos_token: str):
    """Turn dataset rows into the R1-style training text."""
    problems = examples["problem"]
    thoughts = examples["reannotated_assistant_content"]
    solutions = examples["solution"]
    texts = []

    for problem, thought, solution in zip(problems, thoughts, solutions):
        texts.append(R1_PROMPT.format(problem, thought, solution) + eos_token)

    return {"text": texts}


def load_training_dataset(tokenizer, cfg: Config = CONFIG):
    """Download the dataset and add the formatted `text` column."""
    dataset = load_dataset(
        cfg.dataset_name,
        cfg.dataset_config,
        split=cfg.dataset_split,
    )
    print("Dataset preview:", dataset[:2])

    eos_token = tokenizer.eos_token

    def _format(examples):
        return formatting_prompts_func(examples, eos_token)

    return dataset.map(_format, batched=True)
