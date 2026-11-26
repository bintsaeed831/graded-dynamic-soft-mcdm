#!/usr/bin/env python3
"""Command-line version of notebooks/DSS_graded_preregistered.ipynb.

Generated from the notebook's code cells, unchanged except that tables are printed
instead of displayed and figures are saved without being shown.

Usage:  python scripts/run_experiments.py          (writes results_D/ and results_D.zip)
Then:   python scripts/verify_against_reference.py
"""
import matplotlib
matplotlib.use("Agg")
import pandas as _pd
def display(obj):
    with _pd.option_context("display.width", 200, "display.max_columns", 50, "display.max_rows", 200):
        print(obj)

import os, json, time, platform, hashlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
OUT = "results_D"; os.makedirs(OUT, exist_ok=True)
json.dump({"python": platform.python_version(), "numpy": np.__version__,
           "scipy": __import__("scipy").__version__, "pandas": pd.__version__,
           "matplotlib": __import__("matplotlib").__version__},
          open(f"{OUT}/environment_versions.json", "w"), indent=2)

# ---------------------------------------------------------------------------

N_SEEDS, N_ALT, M_CRIT, K = 50, 20, 8, 10
TAU, TAU_F = 0.35, 0.5
OBS_NOISE = 0.15              # observation noise SD
REMEASURE_SD = 0.10           # primary perturbation: re-measurement noise SD
SIGMA_PERTURB_SD = 0.05       # activation perturbation (Theorem 2 check)
N_PERTURB = 20
RHO = 0.9
H_CRISP, H_GRADED = 0.0, 0.5
MTTE_GAMMA, MTTE_KAPPA = 1.5, 6.0
ALPHA = 0.01
RHO_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
H_GRID = [0.0, 0.1, 0.25, 0.5]
ROBUST = {"OBS_NOISE": [0.05, 0.15, 0.30], "REMEASURE_SD": [0.05, 0.10, 0.20], "noise_criteria": [3]}
CONFIG = {k: v for k, v in globals().items() if k.isupper() and k != "OUT"}
json.dump(CONFIG, open(f"{OUT}/config.json", "w"), indent=2)

# ---------------------------------------------------------------------------

def generate_latent(rng, n=N_ALT, m=M_CRIT, K=K):
    level = rng.beta(2, 2, size=(n, m))
    x = level + rng.normal(0, 0.12, size=(n, m))
    v = np.empty((K, n, m))
    for t in range(K):
        jump = rng.random((n, m)) < 0.05
        level = np.where(jump, rng.beta(2, 2, size=(n, m)), level)
        x = level + 0.8 * (x - level) + rng.normal(0, 0.12, size=(n, m))
        v[t] = np.clip(x, 0, 1)
    s_level = rng.uniform(0.2, 0.6, size=m)
    s = s_level + rng.normal(0, 0.15, size=m)
    sigma = np.empty((K, m))
    for t in range(K):
        s = s_level + 0.7 * (s - s_level) + rng.normal(0, 0.15, size=m)
        sigma[t] = np.clip(s, 0, 1)
    return v, sigma

def ground_truth(v):
    return {"cur": v[-1].mean(axis=1), "sus": v.mean(axis=(0, 2))}

def make_problem(seed, rule, obs_noise=OBS_NOISE, noise_criteria=0):
    """One seed: latent values, urgency signals, observations and the MTTE randomness (drawn once)."""
    rng = np.random.default_rng([2026, seed, 0 if rule == "TTPA" else 1])
    v, sigma = generate_latent(rng)
    truth = ground_truth(v)                                     # truth always from the informative latent values
    if noise_criteria:
        v = v.copy(); v[:, :, M_CRIT - noise_criteria:] = rng.random(v[:, :, M_CRIT - noise_criteria:].shape)
    obs = v + rng.normal(0, obs_noise, size=v.shape)
    aux = {}
    if rule == "MTTE":
        p_on_off, p_on_on = rng.uniform(0.2, 0.4, M_CRIT), rng.uniform(0.75, 0.95, M_CRIT)
        A = np.empty((K, M_CRIT), bool); A[0] = activate_ttpa(sigma[0])
        for t in range(1, K):
            p = np.where(A[t - 1], p_on_on, p_on_off)
            a = rng.random(M_CRIT) < p
            if not a.any(): a[np.argmax(p)] = True
            A[t] = a
        aux = {"A": A, "U": rng.random((K, N_ALT, M_CRIT))}
    return {"v": v, "sigma": sigma, "obs": obs, "truth": truth, "aux": aux}

# ---------------------------------------------------------------------------

def ramp(z, h):
    if h == 0: return (z >= TAU_F).astype(float)
    return np.clip((z - TAU_F + h) / (2 * h), 0, 1)

def activate_ttpa(sig_t):
    a = sig_t >= TAU
    if not a.any(): a = a.copy(); a[np.argmax(sig_t)] = True
    return a

def sigmoid(z): return 1 / (1 + np.exp(-z))

def build(rule, obs, sigma, h, aux):
    """Return memberships mu[t,i,j] in [0,1] and active sets A[t,j]."""
    if rule == "TTPA":
        return ramp(obs, h), np.stack([activate_ttpa(s) for s in sigma])
    mu = np.empty_like(obs); mu[0] = ramp(obs[0], h)
    for t in range(1, K):
        p = sigmoid(MTTE_GAMMA * (2 * mu[t - 1] - 1) + MTTE_KAPPA * (obs[t] - TAU_F))
        mu[t] = p if h > 0 else (aux["U"][t] < p).astype(float)
    return mu, aux["A"].copy()

# ---------------------------------------------------------------------------

def w_uniform(mu_t, A_t):
    return A_t / A_t.sum()

def w_entropy(mu_t, A_t):
    n = mu_t.shape[0]
    if np.all((mu_t == 0) | (mu_t == 1)):                       # crisp: binary entropy of the column share
        p = mu_t.mean(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            H = -(np.where(p > 0, p * np.log2(p), 0) + np.where(p < 1, (1 - p) * np.log2(1 - p), 0))
    else:                                                       # graded: standard entropy-weight method
        col = mu_t.sum(0)
        P = np.where(col > 0, mu_t / np.where(col > 0, col, 1), 1 / n)
        with np.errstate(divide="ignore", invalid="ignore"):
            H = -np.where(P > 0, P * np.log(P), 0).sum(0) / np.log(n)
    d = np.where(A_t, 1 - H, 0.0)
    return d / d.sum() if d.sum() > 1e-12 else A_t / A_t.sum()

def temporal(kind, rho=RHO):
    if kind == "last": lam = np.zeros(K); lam[-1] = 1; return lam
    if kind == "uniform": return np.full(K, 1 / K)
    lam = rho ** (K - 1 - np.arange(K)); return lam / lam.sum()

def weights(mu, A, kind):
    f = w_uniform if kind == "uniform" else w_entropy
    return np.stack([f(mu[t], A[t]) for t in range(K)])

def score(mu, W, lam):
    return lam @ np.einsum("tij,tj->ti", mu, W)

METHODS = {  # name: (temporal weights, criterion weights, freeze parameters)
    "Snapshot": ("last", "uniform", False),
    "STA": ("uniform", "uniform", False),
    "DSS-decay": ("decay", "uniform", False),
    "DSS-decay-entropy": ("decay", "entropy", False),
    "No-PE": ("decay", "uniform", True),
}

# ---------------------------------------------------------------------------

IU = np.triu_indices(N_ALT, 1)
TIE_TOL = 1e-9   # deviation 1 (bug fix): treat score differences below 1e-9 as ties (floating-point rounding)
def signs(S): return np.sign(np.where(np.abs(S[:, None] - S[None, :]) < TIE_TOL, 0.0, S[:, None] - S[None, :]))[IU]

def freeze(mu, A):
    return np.broadcast_to(mu[0], mu.shape).copy(), np.broadcast_to(A[0], A.shape).copy()

def evaluate_problem(P, rule, h, methods=METHODS, remeasure_sd=REMEASURE_SD, rho=RHO, seed=0):
    """All metrics for one problem, one membership type, all methods; same perturbation draws for all."""
    prng = np.random.default_rng([2026, seed, 7, 0 if rule == "TTPA" else 1])
    noises = [prng.normal(0, remeasure_sd, size=P["obs"].shape) for _ in range(N_PERTURB)]
    mu, A = build(rule, P["obs"], P["sigma"], h, P["aux"])
    pert = [build(rule, P["obs"] + e, P["sigma"], h, P["aux"]) for e in noises]
    rows = []
    for name, (tk, wk, frz) in methods.items():
        lam = temporal(tk, rho)
        m0, a0 = freeze(mu, A) if frz else (mu, A)
        W = weights(m0, a0, wk); S = score(m0, W, lam); sg = signs(S)
        t0 = time.perf_counter(); score(m0, weights(m0, a0, wk), lam); cpu = (time.perf_counter() - t0) * 1e3
        rs, ss, cert, cert_ok, cert2e, viol = [], [], [], [], [], 0
        for mp, _ in pert:
            mp = np.broadcast_to(mp[0], mp.shape).copy() if frz else mp
            Wp = weights(mp, a0, wk) if wk == "entropy" else W
            Sp = score(mp, Wp, lam)
            same = signs(Sp) == sg
            rs.append(100 * same.mean()); ss.append(np.abs(S - Sp).mean())
            if wk == "uniform":                                    # certificates apply to admissible weights
                D = np.einsum("t,tij,tj->i", lam, np.abs(m0 - mp), W)
                viol += int(np.sum(np.abs(S - Sp) > D + 1e-12))
                gap = np.abs(S[:, None] - S[None, :])[IU]
                c = gap > (D[:, None] + D[None, :])[IU] + TIE_TOL
                active_mask = np.broadcast_to(a0[:, None, :], m0.shape) & (lam[:, None, None] > 0)
                eps = np.abs(m0 - mp)[active_mask].max()
                cert.append(100 * c.mean()); cert_ok.append(100 * same[c].mean() if c.any() else np.nan)
                cert2e.append(100 * np.mean(gap > 2 * eps))
        rows.append({"rule": rule, "membership": "graded" if h > 0 else "crisp", "h": h, "method": name,
                     "RS": np.mean(rs), "SS": np.mean(ss),
                     "tau_cur": stats.kendalltau(S, P["truth"]["cur"]).statistic,
                     "tau_sus": stats.kendalltau(S, P["truth"]["sus"]).statistic,
                     "CPU_ms": cpu,
                     "certified_pct": np.mean(cert) if cert else np.nan,
                     "certified_preserved_pct": np.nanmean(cert_ok) if cert_ok and not np.all(np.isnan(cert_ok)) else np.nan,
                     "certified_2eps_pct": np.mean(cert2e) if cert2e else np.nan,
                     "thm1_violations": viol if wk == "uniform" else np.nan})
    return rows

# ---------------------------------------------------------------------------

rows = []
for seed in range(N_SEEDS):
    for rule in ("TTPA", "MTTE"):
        P = make_problem(seed, rule)
        for h in (H_CRISP, H_GRADED):
            for r in evaluate_problem(P, rule, h, seed=seed):
                rows.append({"seed": seed, **r})
main = pd.DataFrame(rows)
main.to_csv(f"{OUT}/main_per_seed.csv", index=False)

COLS = ["RS", "SS", "tau_cur", "tau_sus", "certified_pct", "certified_preserved_pct", "certified_2eps_pct", "CPU_ms"]
summary = main.groupby(["rule", "membership", "method"], sort=False)[COLS].agg(["mean", "std"]).round(3)
summary.to_csv(f"{OUT}/main_summary.csv")
pretty = main.groupby(["rule", "membership", "method"], sort=False)[COLS].mean().round(3)
display(pretty)
print("Theorem 1 violations (must be 0):", int(main["thm1_violations"].sum(skipna=True)))

# ---------------------------------------------------------------------------

def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1, run)
    return adj

def paired(df, a, b, metric, **filt):
    d = df
    for k, v in filt.items(): d = d[d[k] == v]
    x = d[d.method == a].sort_values("seed")[metric].to_numpy()
    y = d[d.method == b].sort_values("seed")[metric].to_numpy()
    diff = x - y
    p = 1.0 if np.allclose(diff, 0) else stats.wilcoxon(x, y).pvalue
    return diff.mean(), p

def family(name, specs, df):
    """specs: list of (label, method_a, method_b, metric, predicted_sign, filters)."""
    out = []
    for lab, a, b, mtr, sign, filt in specs:
        md, p = paired(df, a, b, mtr, **filt); out.append([name, lab, f"{a} − {b}", mtr, md, p, sign])
    t = pd.DataFrame(out, columns=["family", "condition", "contrast", "metric", "mean_diff", "p", "predicted"])
    t["p_holm"] = holm(t.p)
    t["supported"] = (t.p_holm < ALPHA) & (np.sign(t.mean_diff) == t.predicted)
    return t

def specs_grid(pairs, metrics, signs_, rules=("TTPA", "MTTE"), mems=("crisp", "graded")):
    s = []
    for (a, b) in pairs:
        for mtr, sg in zip(metrics, signs_):
            for r in rules:
                for mm in mems:
                    s.append((f"{r}/{mm}", a, b, mtr, sg, {"rule": r, "membership": mm}))
    return s

def h2_specs():
    s = []
    for r in ("TTPA", "MTTE"):
        for mtr in ("RS", "tau_cur"):
            s.append((r, "graded", "crisp", mtr, 1, {"rule": r}))
    return s

H = []
H.append(family("H1 temporal aggregation", specs_grid([("STA", "Snapshot"), ("DSS-decay", "Snapshot")], ["RS", "tau_sus"], [1, 1]), main))
# H2 compares memberships for the same method: reshape so 'method' holds the membership
h2df = main[main.method == "DSS-decay"].assign(method=lambda d: d.membership, membership="-")
H.append(family("H2 graded vs crisp (DSS-decay)", h2_specs(), h2df))
H.append(family("H3 decay trade-off", specs_grid([("DSS-decay", "STA")], ["tau_cur", "tau_sus"], [1, -1]), main))
H.append(family("H5 entropy weights", specs_grid([("DSS-decay-entropy", "DSS-decay")], ["RS", "tau_cur"], [-1, -1]), main))
H.append(family("H6 parameter evolution", specs_grid([("No-PE", "DSS-decay")], ["tau_cur"], [-1], rules=("TTPA",)), main))
hyp = pd.concat(H, ignore_index=True)
hyp.to_csv(f"{OUT}/hypothesis_tests.csv", index=False)
with pd.option_context("display.width", 200, "display.max_rows", 100):
    print(hyp.to_string(formatters={"mean_diff": "{:+.3f}".format, "p": "{:.2e}".format, "p_holm": "{:.2e}".format}))

h4 = {"Theorem 1 violations": int(main.thm1_violations.sum(skipna=True)),
      "certified pairs preserved (%) — min over runs": float(main.certified_preserved_pct.min(skipna=True))}
print("H4 (part 1):", h4)

# ---------------------------------------------------------------------------

viol2, rows2 = 0, []
for seed in range(N_SEEDS):
    P = make_problem(seed, "TTPA")
    prng = np.random.default_rng([2026, seed, 11])
    for h in (H_CRISP, H_GRADED):
        mu, A = build("TTPA", P["obs"], P["sigma"], h, P["aux"])
        lam = temporal("decay"); W = weights(mu, A, "uniform"); S = score(mu, W, lam)
        for _ in range(N_PERTURB):
            obs_p = P["obs"] + prng.normal(0, REMEASURE_SD, size=P["obs"].shape)
            sig_p = np.clip(P["sigma"] + prng.normal(0, SIGMA_PERTURB_SD, size=P["sigma"].shape), 0, 1)
            mp, Ap = build("TTPA", obs_p, sig_p, h, P["aux"])
            Wp = weights(mp, Ap, "uniform"); Sp = score(mp, Wp, lam)
            D = np.einsum("t,tij,tj->i", lam, np.abs(mu - mp), Wp)
            act = 0.5 * lam @ np.abs(W - Wp).sum(1)
            viol2 += int(np.sum(np.abs(S - Sp) > D + act + 1e-12))
            rows2.append({"seed": seed, "membership": "graded" if h else "crisp",
                          "activation_term": act, "mean_D": D.mean(), "share_epochs_A_changed": np.mean((A != Ap).any(1)),
                          "RS": 100 * np.mean(signs(Sp) == signs(S))})
thm2 = pd.DataFrame(rows2)
thm2.to_csv(f"{OUT}/theorem2_check.csv", index=False)
display(thm2.groupby("membership")[["activation_term", "mean_D", "share_epochs_A_changed", "RS"]].mean().round(4))
print("Theorem 2 violations (must be 0):", viol2)

# ---------------------------------------------------------------------------

rows = []
only = {"DSS-decay": METHODS["DSS-decay"]}
for seed in range(N_SEEDS):
    P = make_problem(seed, "TTPA")
    for rho in RHO_GRID:
        for r in evaluate_problem(P, "TTPA", H_GRADED, only, rho=rho, seed=seed):
            rows.append({"seed": seed, "rho": rho, **r})
    for h in H_GRID:
        for r in evaluate_problem(P, "TTPA", h, only, seed=seed):
            rows.append({"seed": seed, "rho": None, "h_grid": h, **r})
sens = pd.DataFrame(rows)
sens.to_csv(f"{OUT}/sensitivity_per_seed.csv", index=False)
sens_rho = sens[sens.rho.notna()].groupby("rho")[["RS", "tau_cur", "tau_sus", "certified_pct"]].agg(["mean", "std"]).round(3)
sens_h = sens[sens.rho.isna()].groupby("h_grid")[["RS", "tau_cur", "tau_sus", "certified_pct"]].agg(["mean", "std"]).round(3)
display(sens_rho); display(sens_h)
sens_rho.to_csv(f"{OUT}/sensitivity_rho.csv"); sens_h.to_csv(f"{OUT}/sensitivity_h.csv")

# ---------------------------------------------------------------------------

prim = {k: METHODS[k] for k in ("Snapshot", "STA", "DSS-decay", "DSS-decay-entropy")}
rob_tests, rob_means = [], []
variants = [("OBS_NOISE", x) for x in ROBUST["OBS_NOISE"]] + [("REMEASURE_SD", x) for x in ROBUST["REMEASURE_SD"]] \
           + [("noise_criteria", x) for x in ROBUST["noise_criteria"]]
for key, val in variants:
    rows = []
    for seed in range(N_SEEDS):
        P = make_problem(seed, "TTPA", obs_noise=val if key == "OBS_NOISE" else OBS_NOISE,
                         noise_criteria=val if key == "noise_criteria" else 0)
        for h in (H_CRISP, H_GRADED):
            for r in evaluate_problem(P, "TTPA", h, prim, seed=seed,
                                      remeasure_sd=val if key == "REMEASURE_SD" else REMEASURE_SD):
                rows.append({"seed": seed, **r})
    d = pd.DataFrame(rows); tag = f"{key}={val}"
    rob_means.append(d.groupby(["membership", "method"])[["RS", "tau_cur", "tau_sus"]].mean().round(3).assign(variant=tag))
    fams = [family("H1", specs_grid([("STA", "Snapshot"), ("DSS-decay", "Snapshot")], ["RS", "tau_sus"], [1, 1], rules=("TTPA",)), d),
            family("H2", [("TTPA", "graded", "crisp", m, 1, {"rule": "TTPA"}) for m in ("RS", "tau_cur")],
                   d[d.method == "DSS-decay"].assign(method=lambda x: x.membership, membership="-")),
            family("H3", specs_grid([("DSS-decay", "STA")], ["tau_cur", "tau_sus"], [1, -1], rules=("TTPA",)), d),
            family("H5", specs_grid([("DSS-decay-entropy", "DSS-decay")], ["RS", "tau_cur"], [-1, -1], rules=("TTPA",)), d)]
    rob_tests.append(pd.concat(fams).assign(variant=tag))
robust_tests = pd.concat(rob_tests, ignore_index=True); robust_means = pd.concat(rob_means)
robust_tests.to_csv(f"{OUT}/robustness_tests.csv", index=False); robust_means.to_csv(f"{OUT}/robustness_means.csv")
display(robust_tests.groupby(["variant", "family"]).supported.agg(["sum", "count"]).unstack())

# ---------------------------------------------------------------------------

e = 0.1; bad = {"TTPA eps": 0, "MTTE eps": 0, "a priori pairs reversed": 0}; covered = []
for seed in range(N_SEEDS):
    for rule in ("TTPA", "MTTE"):
        P = make_problem(seed, rule); prng = np.random.default_rng([2026, seed, 13])
        mu, A = build(rule, P["obs"], P["sigma"], H_GRADED, P["aux"])
        lam = temporal("decay"); W = weights(mu, A, "uniform"); S = score(mu, W, lam)
        for _ in range(N_PERTURB):
            mp, _ = build(rule, P["obs"] + prng.uniform(-e, e, P["obs"].shape), P["sigma"], H_GRADED, P["aux"])
            d = np.abs(mu - mp).max(axis=(1, 2))
            if rule == "TTPA":
                bad["TTPA eps"] += int(np.any(d > e / (2 * H_GRADED) + 1e-12)); bound_eps = e / (2 * H_GRADED)
            else:
                b = e / (2 * H_GRADED)
                for t in range(K):
                    if t > 0: b = MTTE_GAMMA / 2 * b + MTTE_KAPPA / 4 * e
                    bad["MTTE eps"] += int(d[t] > b + 1e-12)
                bound_eps = max(e / (2 * H_GRADED), MTTE_KAPPA * e / (2 * (2 - MTTE_GAMMA)))
            Sp = score(mp, W, lam)
            gap = (S[:, None] - S[None, :])[IU]; certified = np.abs(gap) > 2 * bound_eps + TIE_TOL
            bad["a priori pairs reversed"] += int(np.sum((signs(Sp) != signs(S))[certified]))
            covered.append({"rule": rule, "a_priori_certified_pct": 100 * certified.mean()})
print("Violations (all must be 0):", bad)
display(pd.DataFrame(covered).groupby("rule").mean().round(2))

# ---------------------------------------------------------------------------

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); plt.show()

order = ["Snapshot", "STA", "DSS-decay", "DSS-decay-entropy", "No-PE"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
for r, rule in enumerate(("TTPA", "MTTE")):
    for c, (mtr, lab) in enumerate([("RS", "Ranking stability RS (%)"), ("tau_cur", r"Kendall $\tau$ vs current need"),
                                     ("tau_sus", r"Kendall $\tau$ vs sustained need")]):
        ax = axes[r, c]; x = np.arange(len(order)); w = 0.38
        for k, mem in enumerate(("crisp", "graded")):
            g = main[(main.rule == rule) & (main.membership == mem)].groupby("method")[mtr]
            ax.bar(x + (k - .5) * w, [g.mean()[o] for o in order], w, yerr=[g.std()[o] for o in order], capsize=2,
                   label=mem, edgecolor="black", linewidth=0.4)
        ax.set_title(f"{rule}: {lab}", fontsize=9); ax.grid(axis="y", ls="--", alpha=.4); ax.set_axisbelow(True)
        ax.set_xticks(x, order, rotation=25, fontsize=8)
axes[0, 0].legend(frameon=False)
fig.tight_layout(); save(fig, "fig_main_results")

fig, ax = plt.subplots(figsize=(6.5, 3.4))
g = main[main.method.isin(["Snapshot", "STA", "DSS-decay", "No-PE"])].groupby(["rule", "membership", "method"]).certified_pct.mean().unstack()
g.plot.bar(ax=ax, edgecolor="black", linewidth=0.4); ax.set_ylabel("Pairs certified (%)"); ax.grid(axis="y", ls="--", alpha=.4)
ax.set_xlabel(""); ax.legend(frameon=False, fontsize=8); fig.tight_layout(); save(fig, "fig_certificate_coverage")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, (d, key, lab) in zip(axes, [(sens[sens.rho.notna()], "rho", r"Decay parameter $\rho$"),
                                    (sens[sens.rho.isna()], "h_grid", "Membership half-width $h$")]):
    gg = d.groupby(key)
    ax.errorbar(gg.RS.mean().index, gg.RS.mean() / 100, yerr=gg.RS.std() / 100, marker="o", capsize=3, label="RS / 100")
    ax.errorbar(gg.tau_cur.mean().index, gg.tau_cur.mean(), yerr=gg.tau_cur.std(), marker="^", capsize=3, label=r"$\tau$ current")
    ax.errorbar(gg.tau_sus.mean().index, gg.tau_sus.mean(), yerr=gg.tau_sus.std(), marker="s", capsize=3, label=r"$\tau$ sustained")
    ax.set_xlabel(lab); ax.grid(ls="--", alpha=.4)
axes[0].legend(frameon=False, fontsize=8); fig.tight_layout(); save(fig, "fig_sensitivity")

# ---------------------------------------------------------------------------

import shutil
shutil.make_archive("results_D", "zip", OUT)
print(sorted(os.listdir(OUT)))
try:
    from google.colab import files; files.download("results_D.zip")
except ImportError:
    pass
