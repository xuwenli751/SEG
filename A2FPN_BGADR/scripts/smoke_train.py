import subprocess
import sys
from pathlib import Path


TRAIN_SCRIPT = Path(__file__).resolve().with_name("train.py")


def main():
    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--epochs-override",
        "1",
        "--max-train-batches",
        "2",
        "--max-val-batches",
        "1",
        "--skip-test",
        "--print-freq",
        "1",
    ]
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
