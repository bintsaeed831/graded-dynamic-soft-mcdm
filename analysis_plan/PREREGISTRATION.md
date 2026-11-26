# Pre-registered analysis plan: graded dynamic soft-set MCDM with stability certificates

Frozen on 2026-11-25 (Asia/Karachi), **before** the code implementing it was written or run. The SHA-256 of this file is recorded in `PREREGISTRATION.sha256`. Any later change to settings, hypotheses or analyses is reported as a deviation in the paper; results are reported for every analysis listed here, whatever their direction.

**Disclosure.** An exploratory run of an earlier crisp (binary-indicator) version of this benchmark was seen before this plan was written. It showed that (i) temporal aggregation beat a last-epoch snapshot; (ii) entropy-based criterion weights reduced both stability and accuracy; (iii) decay weighting (ρ < 1) improved accuracy against current need and reduced it against sustained need. Hypotheses H1, H3 and H5 are therefore informed by that run. H2 (graded vs crisp indicators) and H4 (certificate validity and coverage) were not examined.

## 1. Data-generating process (unchanged from the exploratory run)

- n = 20 alternatives, m = 8 criteria, K = 10 epochs, 50 seeds (seed s uses `numpy.random.default_rng([2026, s, r])`, with r = 0 for TTPA and r = 1 for MTTE).
- Latent evaluations v_ij^(t) ∈ [0,1]: AR(1) with φ = 0.8 and innovation SD 0.12, around a node-specific level drawn from Beta(2,2). With probability 0.05 per epoch the level is redrawn (a regime shift). Values are clipped to [0,1].
- Urgency signals σ_j^(t) ∈ [0,1]: AR(1) with coefficient 0.7 and SD 0.15, around a level drawn from U(0.2, 0.6).
- Observed evaluations: ṽ = v + N(0, OBS_NOISE²), with OBS_NOISE = 0.15.
- Ground truth: "current need" T_cur(x_i) = mean_j v_ij^(K); "sustained need" T_sus(x_i) = mean over t and j of v_ij^(t).

## 2. Evolution rules

- Membership ramp with half-width h: μ = clip((ṽ − τ_F + h)/(2h), 0, 1) for h > 0, and μ = 1[ṽ ≥ τ_F] for h = 0 (crisp). τ_F = 0.5.
  - **Crisp: h = 0. Graded: h = 0.5**, which gives μ = clip(ṽ, 0, 1).
- **TTPA:** A_t = {e_j : σ_j^(t) ≥ τ}, with τ = 0.35 (if A_t is empty, the most urgent criterion is activated); μ_t = ramp(ṽ_t).
- **MTTE:**
  - Activation follows a two-state Markov chain with P_j[1,0] ~ U(0.2, 0.4) and P_j[1,1] ~ U(0.75, 0.95), and A_1 as in TTPA.
  - Let p_{t+1} = sigmoid(γ(2μ_t − 1) + κ(ṽ_{t+1} − τ_F)), with γ = 1.5 and κ = 6.
  - Graded: μ_{t+1} = p_{t+1} (mean-field form).
  - Crisp: μ_{t+1} = 1[U_{t+1} < p_{t+1}], where the uniform draws U are stored and reused under perturbation (common random numbers).

## 3. Methods

All methods use fixed criterion weights: **uniform over A_t** (w_tj = 1/|A_t|), except the secondary entropy variant.

| Method | Temporal weights | Notes |
|---|---|---|
| Snapshot (Static Soft MCDM) | last epoch only | baseline |
| STA | uniform λ_t = 1/K | baseline |
| **DSS-decay (primary)** | λ_t ∝ ρ^(K−t), ρ = 0.9 | proposed |
| DSS-decay-entropy (secondary) | as DSS-decay | entropy criterion weights, recomputed on the perturbed data |
| No-PE | as DSS-decay | A_t = A_1 and μ_t = μ_1 for all t |

Each method is run with crisp and with graded membership, under TTPA and under MTTE.

## 4. Perturbation

- **Primary:** re-measurement noise. ṽ′ = ṽ + N(0, 0.10²), after which memberships are re-derived by the same rule. A_t is held fixed (the setting of Theorem 1). There are 20 perturbations per seed, and every method sees the same perturbation draws.
- **Activation perturbation (Theorem 2 check):** the urgency signals are additionally perturbed, σ′ = σ + N(0, 0.05²), and A_t is re-derived (TTPA).

## 5. Metrics

- **RS:** % of pairs whose order (ties included) is unchanged under perturbation. RR = 100 − RS is not reported as a separate metric.
- **SS:** mean |S − Ŝ|.
- **Accuracy:** Kendall τ_b between S (unperturbed) and T_cur (**primary accuracy metric**: allocation responds to current need) and T_sus (secondary).
- **Certificates** (fixed-weight methods), computed per perturbation:
  - D_i = Σ_t λ_t Σ_j w_tj |μ − μ̂|.
  - A pair is certified if |S_i − S_k| > D_i + D_k.
  - Report the % of pairs certified, and the % of certified pairs whose order is preserved (Theorem 1 predicts 100%).
  - Also report the % of pairs with |S_i − S_k| > 2ε, where ε = max |μ − μ̂|.
- **Bound checks:**
  - The number of alternatives with |S − Ŝ| > D_i (Theorem 1 predicts 0).
  - Under activation perturbation, the number with |S − Ŝ| > D_i′ + ½ Σ_t λ_t ‖W_t − Ŵ_t‖₁ (Theorem 2 predicts 0).

## 6. Hypotheses and tests

All tests are two-sided Wilcoxon signed-rank tests over the 50 seeds (paired), at α = 0.01, with Holm correction within each hypothesis family. Effect sizes (mean paired difference) are reported alongside the p-values.

- **H1, temporal aggregation:** STA and DSS-decay have higher RS and higher τ_sus than Snapshot. Family: {STA, DSS-decay} × {RS, τ_sus} × {crisp, graded} × {TTPA, MTTE}.
- **H2, graded vs crisp:** for DSS-decay, graded membership gives higher RS and higher τ_cur than crisp. Family: {RS, τ_cur} × {TTPA, MTTE}.
- **H3, decay trade-off:** DSS-decay vs STA has higher τ_cur and lower τ_sus. Family: {τ_cur, τ_sus} × {crisp, graded} × {TTPA, MTTE}.
- **H4, certificate validity:** zero violations of the Theorem 1 and Theorem 2 bounds, and 100% of certified pairs preserved. This is a deterministic check, with no test.
- **H5, entropy weights (secondary):** DSS-decay-entropy has lower RS and lower τ_cur than DSS-decay. Family: {RS, τ_cur} × {crisp, graded} × {TTPA, MTTE}.
- **H6, parameter evolution:** No-PE has lower τ_cur than DSS-decay (TTPA, crisp and graded).

## 7. Sensitivity and robustness (all reported, none selected)

- ρ ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 1.0} and h ∈ {0, 0.1, 0.25, 0.5}: DSS-decay under TTPA.
- OBS_NOISE ∈ {0.05, 0.15, 0.30}; re-measurement SD ∈ {0.05, 0.10, 0.20}; a variant where 3 of the 8 criteria are uninformative (latent values replaced by U(0,1) noise). In each, H1–H3 and H5 are re-evaluated with the primary methods under TTPA.

## 8. Primary claim, stated in advance

The paper's primary empirical claim will be whatever H1–H3 show for the primary configuration (graded, TTPA and MTTE, ρ = 0.9, uniform weights), reported with effect sizes. The certificate result (H4) will be reported as coverage: the share of pairs certified, not just validity.
