import argparse
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Run a short smoke training job for the Potsdam A2FPN R34 experiment.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_r34_rgb.py",
        help="Path to the ResNet-34 config file.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device for the smoke run.")
    parser.add_argument("--train-batches", type=int, default=2, help="Number of train batches to run.")
    parser.add_argument("--val-batches", type=int, default=1, help="Number of val batches to run.")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume from.")
    return parser.parse_args()


def main():
    args = parse_args()
    train_script = Path(__file__).resolve().with_name("train.py")
    command = [
        sys.executable,
        str(train_script),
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
    if args.resume is not None:
        command.extend(["--resume", str(args.resume)])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
