import sys
from pathlib import Path


SEG_ROOT = Path(__file__).resolve().parents[3]
if str(SEG_ROOT) not in sys.path:
    sys.path.insert(0, str(SEG_ROOT))

from TAM_A2FPN.shared.generate_report import main


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_afem_c2c3.py"


if __name__ == "__main__":
    main(default_config=DEFAULT_CONFIG)
