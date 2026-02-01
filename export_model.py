"""Save the model locally and (optionally) register it with Ollama."""

import argparse
import os
import platform
import subprocess
import time

from config import CONFIG, Config


def save_local(model, tokenizer, cfg: Config = CONFIG) -> None:
    print("Saving model + tokenizer to", cfg.model_output_dir)
    model.save_pretrained(cfg.model_output_dir)
    tokenizer.save_pretrained(cfg.model_output_dir)


def save_gguf(model, tokenizer, cfg: Config = CONFIG) -> None:
    print("Exporting GGUF to", cfg.gguf_output_dir)
    model.save_pretrained_gguf(cfg.gguf_output_dir, tokenizer)


def print_modelfile(tokenizer) -> None:
    """Show the generated Ollama Modelfile."""
    print(tokenizer._ollama_modelfile)


def install_ollama() -> None:
    """Install Ollama using the official shell installer on Linux/macOS."""
    if platform.system() == "Windows":
        print(
            "Ollama has no shell installer on Windows. "
            "Download it from https://ollama.com/download/win and run the installer."
        )
        return
    subprocess.run("curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)


def setup_ollama(cfg: Config = CONFIG, start_server: bool = True) -> None:
    """Serve Ollama and create the model from the exported GGUF."""
    modelfile = os.path.join(cfg.gguf_output_dir, "Modelfile")
    if not os.path.isfile(modelfile):
        raise FileNotFoundError(
            f"{modelfile} not found. Run the GGUF export first."
        )

    if start_server:
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            time.sleep(3)
        except FileNotFoundError:
            raise RuntimeError("`ollama` executable not found. Install Ollama first.")

    subprocess.run(
        ["ollama", "create", cfg.ollama_model_name, "-f", modelfile],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Export the fine-tuned model")
    parser.add_argument("--install-ollama", action="store_true")
    parser.add_argument("--create-ollama", action="store_true")
    opts = parser.parse_args()

    if opts.install_ollama:
        install_ollama()
    if opts.create_ollama:
        setup_ollama()
    if not (opts.install_ollama or opts.create_ollama):
        parser.print_help()


if __name__ == "__main__":
    main()
