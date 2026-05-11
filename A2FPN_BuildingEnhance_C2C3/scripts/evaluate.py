import importlib.util
import sys
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "potsdam_a2fpn_building_enhance_c2c3_1024_overlap768.py"
BASELINE_EVALUATE = Path("/root/autodl-tmp/SEG/A2FPN_Potsdam_Baseline/scripts/evaluate.py")


def _ensure_default_config_arg():
    if "--config" not in sys.argv:
        sys.argv.extend(["--config", str(DEFAULT_CONFIG)])


def _load_baseline_evaluate_module():
    baseline_scripts = BASELINE_EVALUATE.parent
    if str(baseline_scripts) not in sys.path:
        sys.path.insert(0, str(baseline_scripts))
    spec = importlib.util.spec_from_file_location("a2fpn_baseline_evaluate_reused", BASELINE_EVALUATE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    _ensure_default_config_arg()
    _load_baseline_evaluate_module().main()
