# Deviations from PREREGISTRATION.md

## 1. Bug fix: floating-point tie tolerance

- **Found:** in the first full run (2026-11-25), when the check "certified pairs preserved" returned values below 100% (minimum 70.5%) while the Theorem 1 bound itself had zero violations. Theorem 1 makes that combination impossible, so the analysis code was at fault.
- **Cause:** with crisp memberships, many alternatives have mathematically equal scores. The scores were computed as floating-point sums in different orders, so they differed by about 10⁻¹⁶. Those pairs were treated as strictly ordered, and the rounding direction could differ between the unperturbed and perturbed scores. That produced spurious "reversals", including in pairs the certificate had marked as safe.
- **Fix:** score differences below `TIE_TOL` = 10⁻⁹ are treated as ties, both in the pairwise-order comparison (the RS metric) and in the certificate condition.
- **Effect:**
  - The certified-and-preserved share is now 100% everywhere, as the theory requires.
  - Crisp RS values change by at most 0.12 percentage points.
  - Crisp certificate coverage falls by 0.1–8.2 points.
  - Graded results are unchanged.
  - No hypothesis test changed its outcome.
- **Unchanged:** every setting, method, metric and hypothesis.

The results of the first run are not used anywhere.

## 2. Added check (not a hypothesis test)

Section 10 of the notebook, the a priori certificate check for Corollary 2, was added after the plan was frozen, to validate the new corollary. It is labelled as such in the notebook. It tests no hypothesis.

## Note: platform-dependent tie ordering in Kendall's τ (not a deviation)

The results reported in the paper come from the authors' run in Google Colab (`reference_results/`). An independent run with newer library versions (NumPy 2.5.3, SciPy 1.18.1) reproduced every hypothesis decision and every stability and certificate result exactly. Ten of the 1000 Kendall's τ values, all for STA with crisp memberships, differed by at most 0.013: STA averages 0/1 values, so some alternatives have mathematically equal scores, and on a different build two such scores can differ in the last floating-point digit and are then ordered differently. The τ computation was not changed, because that would alter the analysis code after the plan was frozen; `scripts/verify_against_reference.py` recognizes and reports these differences.
