# A2FPN + TAPP@c5

This experiment keeps the original A2FPN FPN path intact, switches the backbone to `ResNet-34`, and inserts `TAPP` only after encoder feature `c5`:

`c5 -> TAPP(512 -> 512) -> original conv1 -> original A2FPN FPN/segmentation head`

Default evaluation behavior:
- backbone: `ResNet-34`
- test-time augmentation: enabled by default via config `use_tta = True`

Entry points:
- `scripts/train.py`
- `scripts/smoke_train.py`
- `scripts/evaluate.py`
- `scripts/prepare_dataset.py`
- `scripts/plot_curves.py`
- `scripts/generate_report.py`

Model/config:
- `models/a2fpn_tapp_c5.py`
- `configs/potsdam_a2fpn_tapp_c5.py`
