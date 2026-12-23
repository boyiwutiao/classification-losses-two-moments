# Classification Losses under First Two Moments: Sharp Bounds and Limitations

This repository reproduces Figure 1, Supplementary Table 2 and the supplementary figure. It compares five input distributions at mean zero and variance one. The risk gap is the sharp upper bound minus the expected loss.

[View Figure 1](risk_comparison.pdf) · [View the supplementary figure](fixed_moment_gap_demo.pdf) · [Inspect the numerical results](risk_data.json)

## Run the analysis

Use Python 3.11 or later in a fresh virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python numerical_checks.py
python make_figures.py
```

The first script should report `PASSED: 34/34 numerical checks`. The second creates both figures as PDF and PNG files. The scripts overwrite their outputs in this directory. No external datasets or manuscript files are needed.

## Check a result

Among the five inputs, the uniform distribution has the smallest logistic gap and the largest hinge gap. The table shows the reversal relative to the standardized chi-square input.

| Input | Logistic gap | Hinge gap |
| --- | ---: | ---: |
| Uniform | 0.00335 | 0.12976 |
| Standardized χ² with 4 degrees of freedom | 0.01256 | 0.08114 |

## Files

| File | Contents |
| --- | --- |
| [numerical_checks.py](numerical_checks.py) | Computes bounds, risks and gaps and checks numerical examples. |
| [make_figures.py](make_figures.py) | Reads `risk_data.json` and renders the figures. |
| [risk_data.json](risk_data.json) | Input definitions, five bounds, 25 risks and 25 gaps. |
| [verification_results.json](verification_results.json) | Numerical checks, errors and parameters for the examples. |
| [requirements.txt](requirements.txt) | NumPy and Matplotlib versions used for the reference results. |
| [REPRODUCIBILITY.txt](REPRODUCIBILITY.txt) | Calculation details and instructions for comparing outputs. |
| [risk_comparison.pdf](risk_comparison.pdf) | Figure 1. All five squared-loss gaps are zero and are omitted. |
| [fixed_moment_gap_demo.pdf](fixed_moment_gap_demo.pdf) | Supplementary figure showing how gaps vary in a three-point family. |

The Python code is available under the [MIT License](LICENSE).

Repository maintainer [@boyiwutiao](https://github.com/boyiwutiao).
