# Calibration (clean test)

Mean predicted probability vs. actual positive rate; ratio < 1 means underprediction. Mean ± std over seeds.

| split | model | actual rate | mean predicted | predicted / actual | Brier | ECE |
|---|---|---|---|---|---|---|
| random | LogReg | 0.113 | 0.112 ± 0.000 | 1.00 | 0.078 ± 0.000 | 0.014 ± 0.000 |
| random | XGBoost | 0.113 | 0.112 ± 0.000 | 1.00 | 0.076 ± 0.000 | 0.011 ± 0.001 |
| random | MLP | 0.113 | 0.117 ± 0.015 | 1.04 | 0.076 ± 0.000 | 0.018 ± 0.007 |
| random | FT-Transformer | 0.113 | 0.103 ± 0.005 | 0.91 | 0.075 ± 0.000 | 0.012 ± 0.004 |
| chronological | LogReg | 0.385 | 0.158 ± 0.000 | 0.41 | 0.291 ± 0.000 | 0.227 ± 0.000 |
| chronological | XGBoost | 0.385 | 0.185 ± 0.016 | 0.48 | 0.284 ± 0.006 | 0.205 ± 0.014 |
| chronological | MLP | 0.385 | 0.195 ± 0.036 | 0.51 | 0.266 ± 0.013 | 0.198 ± 0.029 |
| chronological | FT-Transformer | 0.385 | 0.186 ± 0.028 | 0.48 | 0.288 ± 0.015 | 0.235 ± 0.032 |
