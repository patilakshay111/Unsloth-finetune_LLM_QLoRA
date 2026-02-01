"""Install the training dependencies with pip."""

import argparse
import subprocess
import sys


def pip_install(args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *args])


def main():
    parser = argparse.ArgumentParser(description="Install fine-tuning dependencies")
    parser.add_argument(
        "--nightly",
        action="store_true",
        help="Also force-reinstall Unsloth from the GitHub main branch",
    )
    opts = parser.parse_args()

    print("Installing Unsloth and pinned requirements...")
    pip_install(["-q", "-r", "requirements.txt"])
    pip_install(["-q", "unsloth"])

    if opts.nightly:
        print("Installing the latest nightly Unsloth from GitHub...")
        pip_install([
            "-q", "--force-reinstall", "--no-cache-dir", "--no-deps",
            "git+https://github.com/unslothai/unsloth.git",
        ])

    import torch
    print("torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
