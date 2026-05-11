import importlib.util
import sys
from pathlib import Path

import torch


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_building_enhance_c2c3_1024_overlap768.py"
R34_TRAIN = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/scripts/train.py")


def _ensure_default_config_arg():
    if "--config" not in sys.argv:
        sys.argv.extend(["--config", str(DEFAULT_CONFIG)])


def _load_r34_train_module():
    spec = importlib.util.spec_from_file_location("a2fpn_r34_train_reused", R34_TRAIN)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _weighted_building_loss(logits, targets, valid_mask, config):
    bce = module.masked_binary_cross_entropy_with_logits(logits, targets, valid_mask)
    dice = module.soft_dice_loss_with_logits(logits, targets, valid_mask)
    bce_weight = float(getattr(config, "building_bce_weight", 0.1))
    dice_weight = float(getattr(config, "building_dice_weight", 0.2))
    return dice_weight * dice + bce_weight * bce


module = _load_r34_train_module()
module.compute_auxiliary_building_loss = _weighted_building_loss


if __name__ == "__main__":
    _ensure_default_config_arg()
    module.main()
