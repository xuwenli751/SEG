# TAM_A2FPN

`SEG/TAM_A2FPN/` is the isolated workspace for A2FPN module-extension experiments.

Current implementation:
- `TAPP_C5/`: runnable `A2FPN + TAPP@c5` experiment package
- `shared/`: reusable training, evaluation, plotting, dataset, and module utilities

Reserved folders for future ablations:
- `TAPP_C2/`, `TAPP_C3/`, `TAPP_C4/`
- `TAM_C2/`, `TAM_C3/`, `TAM_C4/`, `TAM_C5/`
- `AFEM_C2/`, `AFEM_C3/`, `AFEM_C4/`, `AFEM_C5/`

This package does not modify:
- `SEG/A2-FPN/A2FPN.py`
- `SEG/A2FPN_Potsdam_Baseline/`
- any existing experiment outputs
