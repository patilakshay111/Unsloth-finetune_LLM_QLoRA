# Fine-tuning Llama 3.2 3B with Unsloth 

Fine-tune `unsloth/Llama-3.2-3B-Instruct` on the
[ServiceNow-AI/R1-Distill-SFT](https://huggingface.co/datasets/ServiceNow-AI/R1-Distill-SFT)
dataset to give the model DeepSeek-R1-style "thinking" behaviour.

Run the pipeline from `main.py`, or step through `unsloth_finetuning.ipynb`
interactively. Both read the same settings from `config.py`.

## Files

| File | Purpose |
| --- | --- |
| `config.py` | Every hyperparameter, path and prompt template |
| `install_dependencies.py` | Install the training dependencies |
| `prepare_model.py` | Load 4-bit base model and attach QLoRA adapters |
| `prepare_data.py` | Load and format the dataset |
| `train_model.py` | Build `SFTTrainer` and train |
| `run_inference.py` | Chat template and generation |
| `export_model.py` | Save HF model, GGUF export, Ollama setup |
| `main.py` | CLI that ties it all together |
| `unsloth_finetuning.ipynb` | Interactive version of the same pipeline |

## Requirements

- Python 3.10+
- An NVIDIA GPU with CUDA is strongly recommended (T4-class or better); 3B in
  4-bit needs roughly 6-8 GB of VRAM. CPU training works but is very slow and
  automatically disables 4-bit quantization and 8-bit Adam.
- On Windows, install a CUDA-enabled PyTorch build from <https://pytorch.org> before
  installing the rest.

## Setup

```powershell
python main.py check
python main.py install
```

Or install the nightly Unsloth build:

```powershell
python main.py install --nightly
```

## Usage

```powershell
# Fine-tune and save to Akshay-004-3B/
python main.py train

# Ask the saved model a question
python main.py infer --question "How many 'r's are present in 'strawberry'?"

# Export to GGUF, then register with Ollama
python main.py export --gguf
python main.py export --ollama

# Or do everything in one run
python main.py all --gguf --ollama
```

Ollama on Windows: download the installer from <https://ollama.com/download/win>
instead of running the shell installer. The `--ollama` step expects `ollama` on
your PATH and a `Modelfile` inside the GGUF output directory.

All paths, model names, LoRA settings and training arguments live in `config.py`.

# Training Loss Decreasing:

<img width="1919" height="822" alt="image" src="https://github.com/user-attachments/assets/ad7c3cec-e684-4579-95f7-150c52acd7ed" />

# Model saved

<img width="1919" height="784" alt="image" src="https://github.com/user-attachments/assets/e6cde184-b940-4f48-bcab-9095bf030ffd" />

# Working as Expected

<img width="1905" height="713" alt="image" src="https://github.com/user-attachments/assets/f0d57da8-2090-490f-b587-a9f4d2d24e91" />


