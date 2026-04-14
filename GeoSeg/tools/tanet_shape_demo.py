"""Print TANet module input/output shapes with dummy tensors.

Usage:
    python tools/tanet_shape_demo.py --batch-size 2 --input-size 512 --num-classes 6
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _ensure_reasonable_thread_env() -> None:
    """Avoid broken thread env values in some shared training environments."""
    for env_name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        value = os.environ.get(env_name)
        if value is None or not value.isdigit() or int(value) <= 0:
            os.environ[env_name] = "1"


_ensure_reasonable_thread_env()

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geoseg.models.TANet import AFEM, TANet, TAPP, ThresholdAttentionMechanism


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a TANet shape demonstration with dummy tensors.")
    parser.add_argument("--batch-size", type=int, default=2, help="Dummy batch size.")
    parser.add_argument("--input-size", type=int, default=512, help="Square image size used for the TANet demo.")
    parser.add_argument("--num-classes", type=int, default=6, help="Number of segmentation classes.")
    return parser.parse_args()


def _shape_str(tensor: torch.Tensor) -> str:
    return str(list(tensor.shape))


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)

    batch_size = args.batch_size
    input_size = args.input_size
    num_classes = args.num_classes

    with torch.no_grad():
        tam = ThresholdAttentionMechanism(in_channels=256, num_levels=200)
        tam_input = torch.randn(batch_size, 256, 64, 64)
        tam_output = tam(tam_input)
        print("TAM")
        print(f"  input : {_shape_str(tam_input)}")
        print(f"  output: {_shape_str(tam_output)}")

        afem = AFEM(in_channels=256, num_levels=200, reduction=16)
        afem_input = torch.randn(batch_size, 256, 64, 64)
        afem_output = afem(afem_input)
        print("AFEM")
        print(f"  input : {_shape_str(afem_input)}")
        print(f"  output: {_shape_str(afem_output)}")

        tapp = TAPP(in_channels=2048, out_channels=256, num_levels=200, dilations=(4, 6, 8))
        tapp_input = torch.randn(batch_size, 2048, 64, 64)
        tapp_output = tapp(tapp_input)
        print("TAPP")
        print(f"  input : {_shape_str(tapp_input)}")
        print(f"  output: {_shape_str(tapp_output)}")

        tanet = TANet(
            num_classes=num_classes,
            backbone_pretrained=False,
            afem_levels=200,
            tapp_levels=200,
            tapp_out_channels=256,
            use_aux=True,
        )
        tanet.train()
        tanet_input = torch.randn(batch_size, 3, input_size, input_size)
        tanet_main, tanet_aux = tanet(tanet_input)
        print("TANet")
        print(f"  input : {_shape_str(tanet_input)}")
        print(f"  main  : {_shape_str(tanet_main)}")
        print(f"  aux   : {_shape_str(tanet_aux)}")


if __name__ == "__main__":
    main()
