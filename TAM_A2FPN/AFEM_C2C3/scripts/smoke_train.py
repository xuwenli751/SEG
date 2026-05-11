import sys
from pathlib import Path


SEG_ROOT = Path(__file__).resolve().parents[3]
if str(SEG_ROOT) not in sys.path:
    sys.path.insert(0, str(SEG_ROOT))

from TAM_A2FPN.shared.smoke_train import main


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR.parent / "configs" / "potsdam_a2fpn_afem_c2c3.py"
DEFAULT_TRAIN_SCRIPT = SCRIPT_DIR / "train.py"


if __name__ == "__main__":
    main(default_config=DEFAULT_CONFIG, default_train_script=DEFAULT_TRAIN_SCRIPT)
