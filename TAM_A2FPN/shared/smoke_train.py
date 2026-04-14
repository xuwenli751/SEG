import argparse
import subprocess
import sys
from pathlib import Path


def parse_args(argv=None, default_config=None, default_train_script=None):
    parser = argparse.ArgumentParser(description="Run a short smoke training job for a TAM_A2FPN experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        required=default_config is None,
        help="Path to the experiment config file.",
    )
    parser.add_argument(
        "--train-script",
        type=Path,
        default=default_train_script,
        required=default_train_script is None,
        help="Training entry script to invoke.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device for the smoke run.")
    parser.add_argument("--train-batches", type=int, default=2, help="Number of train batches to run.")
    parser.add_argument("--val-batches", type=int, default=1, help="Number of val batches to run.")
    return parser.parse_args(args=argv)


def main(argv=None, default_config=None, default_train_script=None):
    args = parse_args(argv=argv, default_config=default_config, default_train_script=default_train_script)
    command = [
        sys.executable,
        str(args.train_script),
        "--config",
        str(args.config),
        "--device",
        args.device,
        "--epochs-override",
        "1",
        "--max-train-batches",
        str(args.train_batches),
        "--max-val-batches",
        str(args.val_batches),
        "--skip-test",
        "--print-freq",
        "1",
    ]
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
