# Graded dynamic soft sets for multi-criteria ranking under temporal uncertainty: evolution rules and computable stability certificates

Code, analysis plan and reference results for the paper of the same title by Muhammad Saeed, Dramane Thiombiano, Imrozia Shaheen, Sidra Saeed and Zeeshan Aslam Khan (submitted to *Annals of Operations Research*).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bintsaeed831/graded-dynamic-soft-mcdm/blob/main/notebooks/DSS_graded_preregistered.ipynb)

## What is here

| Path | Contents |
|---|---|
| `notebooks/DSS_graded_preregistered.ipynb` | The complete experiment pipeline: synthetic data, TTPA and MTTE evolution rules (crisp and graded), all methods, perturbations, stability and accuracy metrics, the stability certificates (Theorems 1–2, Corollary 2), hypothesis tests, sensitivity and robustness analyses, figures |
| `scripts/run_experiments.py` | The same pipeline as a command-line script, generated from the notebook's code cells |
| `scripts/verify_against_reference.py` | Compares a fresh run with `reference_results/` |
| `scripts/make_paper_figures.py` | Redraws Figs. 1–3 of the paper from the result tables, at the journal's page width |
| `analysis_plan/PREREGISTRATION.md` | The analysis plan, written and hashed before the experiment code was implemented |
| `analysis_plan/PREREGISTRATION.sha256` | SHA-256 hash of the plan and the time it was recorded |
| `analysis_plan/DEVIATIONS.md` | Every deviation from the plan, with its reason and effect |
| `reference_results/` | The run reported in the paper (Google Colab): all result tables (CSV), the notebook's figures, the configuration and package versions |
| `paper_figures/` | Figs. 1–3 as they appear in the paper (PDF and PNG) |

No result is typed into the code; every number comes from the simulations, which use fixed random seeds.

## Reproducing the results

**Google Colab:** click the badge above, then `Runtime → Run all`. A CPU runtime is enough; the run downloads `results_D.zip` at the end. Nothing needs installing.

**Locally:**

```bash
python -m pip install -r requirements.txt
python scripts/run_experiments.py                # writes results_D/ and results_D.zip
python scripts/verify_against_reference.py       # compares results_D/ with reference_results/
python scripts/make_paper_figures.py results_D   # optional: Figs. 1-3 of the paper from the new run
```

The numbers in the paper come from `reference_results/`, produced in Google Colab with Python 3.13, NumPy 2.4.6, SciPy 1.16.3, pandas 2.2.3 and Matplotlib 3.10.0 (`reference_results/environment_versions.json`).

The verification script reports one of three outcomes:

- **EXACT MATCH**: every number agrees (the CPU-time column is skipped because it depends on the machine).
- **MATCH (TIES)**: everything agrees except a few Kendall's τ values for simple temporal averaging (STA) with crisp memberships, and the averages and test statistics computed from them. STA averages 0/1 values, so some alternatives get mathematically equal scores; with other NumPy or SciPy builds two such scores can differ in the last floating-point digit and are then ordered differently. In an independent run with NumPy 2.5.3 and SciPy 1.18.1, 10 of the 1000 τ values changed by at most 0.013. Every hypothesis decision and every stability and certificate result was identical, as the paper states in Section 5.1.
- **MISMATCH**: anything else; the script lists the tables and columns that differ.

## Analysis plan

The hypotheses, methods, metrics, settings and robustness checks were written down and hashed before the experiment code was implemented (`analysis_plan/`). The plan also discloses which hypotheses were informed by an earlier exploratory run. Deviations are listed in `analysis_plan/DEVIATIONS.md`: one floating-point tie-tolerance fix, which changes no setting or hypothesis, and one validity check of Corollary 2 added after the plan was frozen and labelled as such in the notebook.

## Citation

See [`CITATION.cff`](CITATION.cff). The citation will be updated with the journal reference when the paper is published.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
