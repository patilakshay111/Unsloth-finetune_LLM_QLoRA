"""Command-line entry point for the local Unsloth fine-tuning pipeline.

Examples (run from this folder):

    python main.py check
    python main.py install
    python main.py train
    python main.py infer --question "Why is the sky blue?"
    python main.py export --gguf
    python main.py all
"""

import argparse

from config import CONFIG


def cmd_check():
    try:
        import torch
    except ImportError:
        print("torch is not installed yet. Run: python main.py install")
        return

    print("Python torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    else:
        print("No CUDA GPU found. Training a 3B model on CPU is impractical.")
    print("Output dir:", CONFIG.model_output_dir)


def cmd_install(nightly: bool = False):
    from install_dependencies import main as install_main
    import sys

    old_argv = sys.argv
    sys.argv = ["install_dependencies.py"] + (["--nightly"] if nightly else [])
    try:
        install_main()
    finally:
        sys.argv = old_argv


def run_training():
    from prepare_data import load_training_dataset
    from prepare_model import attach_lora, load_base_model
    from train_model import train
    from export_model import save_local

    model, tokenizer = load_base_model()
    model = attach_lora(model)
    dataset = load_training_dataset(tokenizer)
    trainer, _ = train(model, tokenizer, dataset)
    save_local(model, tokenizer)
    return model, tokenizer, trainer


def cmd_train():
    run_training()


def cmd_infer(question: str):
    from run_inference import generate, load_saved_model

    model, tokenizer = load_saved_model(CONFIG.model_output_dir)
    print(generate(model, tokenizer, question))


def cmd_export(gguf: bool, ollama: bool):
    from export_model import save_gguf, save_local, setup_ollama
    from run_inference import load_saved_model

    model, tokenizer = load_saved_model(CONFIG.model_output_dir)
    if gguf:
        save_gguf(model, tokenizer)
    if ollama:
        setup_ollama()
    if not (gguf or ollama):
        save_local(model, tokenizer)


def cmd_all(gguf: bool, ollama: bool, question: str):
    from export_model import save_gguf, setup_ollama
    from run_inference import generate

    model, tokenizer, _ = run_training()
    print("\n--- Sample inference ---")
    print(generate(model, tokenizer, question))
    if gguf:
        save_gguf(model, tokenizer)
    if ollama:
        setup_ollama()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="Show CUDA/GPU information")

    install = sub.add_parser("install", help="Install dependencies")
    install.add_argument("--nightly", action="store_true")

    sub.add_parser("train", help="Fine-tune and save the model")

    infer = sub.add_parser("infer", help="Generate from the saved model")
    infer.add_argument("--question", default="How many 'r's are present in 'strawberry'?")

    export = sub.add_parser("export", help="Save / export the saved model")
    export.add_argument("--gguf", action="store_true")
    export.add_argument("--ollama", action="store_true")

    all_cmd = sub.add_parser("all", help="Train, infer and optionally export")
    all_cmd.add_argument("--gguf", action="store_true")
    all_cmd.add_argument("--ollama", action="store_true")
    all_cmd.add_argument("--question", default="How many 'r's are present in 'strawberry'?")

    return parser


def main():
    opts = build_parser().parse_args()

    if opts.command == "check":
        cmd_check()
    elif opts.command == "install":
        cmd_install(opts.nightly)
    elif opts.command == "train":
        cmd_train()
    elif opts.command == "infer":
        cmd_infer(opts.question)
    elif opts.command == "export":
        cmd_export(opts.gguf, opts.ollama)
    elif opts.command == "all":
        cmd_all(opts.gguf, opts.ollama, opts.question)


if __name__ == "__main__":
    main()
