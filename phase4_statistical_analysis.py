"""
Phase 4 — Statistical Analysis
Mann-Whitney U tests + Bonferroni correction + Cohen's d effect sizes
Tests all three hypotheses (H1, H2, H3) for both LLM prompt versions.

Inputs : rule_based_log.csv
         llm_baseline_decisions_log.csv
         llm_cluster_aware_decisions_log.csv
         workload_with_logs.csv
Outputs: phase4_statistical_results.json
         phase4_summary_table.csv
"""

import pandas as pd
import numpy as np
import json
from scipy import stats
from itertools import combinations

# ─────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────
ALPHA        = 0.05    # significance level before correction
WINDOW_SEC   = 300     # 5 minutes
N_COMPARISONS = 6      # total tests run (Bonferroni denominator)
ALPHA_CORRECTED = ALPHA / N_COMPARISONS

print(f"Statistical Analysis — Phase 4")
print(f"  Alpha            : {ALPHA}")
print(f"  N comparisons    : {N_COMPARISONS}")
print(f"  Bonferroni alpha : {ALPHA_CORRECTED:.4f}\n")

# ─────────────────────────────────────────────
# 1. LOAD ALL DECISION LOGS
# ─────────────────────────────────────────────
print("Loading decision logs ...")

workload = pd.read_csv("workload_with_logs.csv")
n        = len(workload)
val_end  = int(n * 0.85)
test_wl  = workload.iloc[val_end:].copy().reset_index(drop=True)

rule_log = pd.read_csv("rule_based_log.csv")

# Align rule_based_log to test set windows
test_windows = set(test_wl["window"].tolist())
rule_test = rule_log[rule_log["window"].isin(test_windows)].copy().reset_index(drop=True)

llm_base = pd.read_csv("llm_baseline_decisions_log.csv")
llm_caw  = pd.read_csv("llm_cluster_aware_decisions_log.csv")

print(f"  rule_based (test): {len(rule_test)} windows")
print(f"  llm_baseline     : {len(llm_base)} windows")
print(f"  llm_cluster_aware: {len(llm_caw)} windows")

# ─────────────────────────────────────────────
# 2. BUILD PER-WINDOW METRIC SERIES
#    Each controller gets a vector of per-window
#    binary metric values for statistical testing.
# ─────────────────────────────────────────────

def get_action_series(df, action_col):
    """Return list of actions aligned to test windows."""
    return df[action_col].tolist()

def compute_per_window_metrics(actions, cpu_utils, true_labels, window_size_min=5):
    """
    For each window compute:
      - is_unnecessary (1 if scale_up followed by scale_down within 3 windows)
      - is_oscillation (1 if direction reversal vs previous non-hold action)
      - is_under_prov  (1 if true_label=scale_up but action != scale_up)
      - scheduling_delay_min (minutes from spike onset to scale_up, else 0)
    Returns dict of lists, one value per window.
    """
    n = len(actions)
    unnecessary  = [0] * n
    oscillation  = [0] * n
    under_prov   = [0] * n
    delay        = [0.0] * n

    # Unnecessary: scale_up followed by scale_down within 3 windows
    for i, a in enumerate(actions):
        if a == "scale_up":
            for j in range(i+1, min(i+4, n)):
                if actions[j] == "scale_down":
                    unnecessary[i] = 1
                    break

    # Oscillation: direction reversal among non-hold actions
    prev_action = None
    for i, a in enumerate(actions):
        if a != "hold":
            if prev_action is not None and a != prev_action:
                oscillation[i] = 1
            prev_action = a

    # Under-provisioning: true label = scale_up but controller said hold/scale_down
    label_map = {2: "scale_up", 1: "hold", 0: "scale_down"}
    for i, (a, lbl) in enumerate(zip(actions, true_labels)):
        if lbl == 2 and a != "scale_up":
            under_prov[i] = 1

    # Scheduling delay: windows between spike (cpu > p75) and next scale_up
    CPU_P75 = np.percentile(cpu_utils, 75)
    in_spike = False
    spike_start = 0
    for i, cpu in enumerate(cpu_utils):
        if cpu > CPU_P75 and not in_spike:
            in_spike = True
            spike_start = i
        if in_spike and actions[i] == "scale_up":
            delay[spike_start] = (i - spike_start) * window_size_min
            in_spike = False
        if in_spike and i - spike_start > 10:
            in_spike = False   # give up after 10 windows

    return {
        "unnecessary":  unnecessary,
        "oscillation":  oscillation,
        "under_prov":   under_prov,
        "delay":        delay,
    }

# Rule-based metrics
rule_actions = rule_test["action"].tolist()
rule_cpu     = rule_test["cpu_util"].tolist() if "cpu_util" in rule_test.columns \
               else test_wl["cluster_cpu_util"].tolist()
rule_labels  = test_wl["label"].tolist()
rule_metrics = compute_per_window_metrics(rule_actions, rule_cpu, rule_labels)

# LLM baseline metrics
base_actions  = llm_base["llm_action"].tolist()
base_cpu      = llm_base["cpu_util"].tolist()
base_labels   = llm_base["true_label"].tolist()
base_metrics  = compute_per_window_metrics(base_actions, base_cpu, base_labels)

# LLM cluster-aware metrics
caw_actions   = llm_caw["llm_action"].tolist()
caw_cpu       = llm_caw["cpu_util"].tolist()
caw_labels    = llm_caw["true_label"].tolist()
caw_metrics   = compute_per_window_metrics(caw_actions, caw_cpu, caw_labels)

# ─────────────────────────────────────────────
# 3. STATISTICAL TESTS
# ─────────────────────────────────────────────

def cohens_d(a, b):
    """Compute Cohen's d effect size between two arrays."""
    a, b = np.array(a), np.array(b)
    pooled_std = np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)
    if pooled_std == 0:
        return 0.0
    return (np.mean(a) - np.mean(b)) / pooled_std

def effect_size_label(d):
    d = abs(d)
    if d < 0.2:   return "negligible"
    elif d < 0.5: return "small"
    elif d < 0.8: return "medium"
    else:         return "large"

def run_test(name, group_a_label, group_b_label, a_vals, b_vals, hypothesis, direction="less"):
    """
    Run Mann-Whitney U test (one-sided).
    direction="less"    → H: median(a) < median(b)  [LLM better = lower value]
    direction="greater" → H: median(a) > median(b)
    """
    a, b = np.array(a_vals, dtype=float), np.array(b_vals, dtype=float)
    stat, p_val = stats.mannwhitneyu(a, b, alternative=direction)
    d           = cohens_d(a, b)
    significant = p_val < ALPHA_CORRECTED

    result = {
        "test_name":         name,
        "hypothesis":        hypothesis,
        "group_a":           group_a_label,
        "group_b":           group_b_label,
        "mean_a":            round(float(np.mean(a)), 4),
        "mean_b":            round(float(np.mean(b)), 4),
        "median_a":          round(float(np.median(a)), 4),
        "median_b":          round(float(np.median(b)), 4),
        "mann_whitney_u":    round(float(stat), 2),
        "p_value":           round(float(p_val), 6),
        "p_value_corrected": round(float(p_val * N_COMPARISONS), 6),
        "alpha_corrected":   ALPHA_CORRECTED,
        "significant":       significant,
        "cohens_d":          round(d, 4),
        "effect_size":       effect_size_label(d),
        "direction_tested":  direction,
    }

    status = "✅ SIGNIFICANT" if significant else "❌ NOT SIGNIFICANT"
    print(f"\n  [{status}] {name}")
    print(f"    {group_a_label} mean={np.mean(a):.4f}  vs  {group_b_label} mean={np.mean(b):.4f}")
    print(f"    U={stat:.1f}  p={p_val:.6f}  p_corrected={p_val*N_COMPARISONS:.6f}  "
          f"d={d:.4f} ({effect_size_label(d)})")

    return result

print("=" * 60)
print("HYPOTHESIS TESTS")
print("=" * 60)

all_results = []

# ── H1: Unnecessary scale-ups ─────────────────────────────────
print("\n── H1: Unnecessary Scale-Ups (LLM < Rule-Based) ──")

all_results.append(run_test(
    name            = "H1a: LLM_baseline vs Rule-Based (unnecessary)",
    group_a_label   = "llm_baseline",
    group_b_label   = "rule_based",
    a_vals          = base_metrics["unnecessary"],
    b_vals          = rule_metrics["unnecessary"],
    hypothesis      = "H1: LLM baseline reduces unnecessary scale-ups vs rule-based",
    direction       = "less"
))

all_results.append(run_test(
    name            = "H1b: LLM_cluster_aware vs Rule-Based (unnecessary)",
    group_a_label   = "llm_cluster_aware",
    group_b_label   = "rule_based",
    a_vals          = caw_metrics["unnecessary"],
    b_vals          = rule_metrics["unnecessary"],
    hypothesis      = "H1: LLM cluster-aware reduces unnecessary scale-ups vs rule-based",
    direction       = "less"
))

# ── H2: Oscillation rate ──────────────────────────────────────
print("\n── H2: Oscillation Rate (LLM < Both Baselines) ──")

all_results.append(run_test(
    name            = "H2a: LLM_baseline vs Rule-Based (oscillation)",
    group_a_label   = "llm_baseline",
    group_b_label   = "rule_based",
    a_vals          = base_metrics["oscillation"],
    b_vals          = rule_metrics["oscillation"],
    hypothesis      = "H2: LLM baseline reduces oscillation vs rule-based",
    direction       = "less"
))

all_results.append(run_test(
    name            = "H2b: LLM_cluster_aware vs ML_RF (oscillation)",
    group_a_label   = "llm_cluster_aware",
    group_b_label   = "rule_based",
    a_vals          = caw_metrics["oscillation"],
    b_vals          = rule_metrics["oscillation"],
    hypothesis      = "H2: LLM cluster-aware reduces oscillation vs rule-based",
    direction       = "less"
))

# ── H3: Scheduling delay ──────────────────────────────────────
print("\n── H3: Scheduling Delay (LLM not > 5% worse than Rule-Based) ──")

all_results.append(run_test(
    name            = "H3a: LLM_baseline vs Rule-Based (delay)",
    group_a_label   = "llm_baseline",
    group_b_label   = "rule_based",
    a_vals          = base_metrics["delay"],
    b_vals          = rule_metrics["delay"],
    hypothesis      = "H3: LLM baseline scheduling delay <= 5% worse than rule-based",
    direction       = "greater"   # testing if LLM is significantly worse
))

all_results.append(run_test(
    name            = "H3b: LLM_cluster_aware vs Rule-Based (delay)",
    group_a_label   = "llm_cluster_aware",
    group_b_label   = "rule_based",
    a_vals          = caw_metrics["delay"],
    b_vals          = rule_metrics["delay"],
    hypothesis      = "H3: LLM cluster-aware scheduling delay <= 5% worse than rule-based",
    direction       = "greater"
))

# ─────────────────────────────────────────────
# 4. SUMMARY TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

rows = []
for r in all_results:
    rows.append({
        "test":              r["test_name"],
        "hypothesis":        r["hypothesis"],
        "mean_llm":          r["mean_a"],
        "mean_baseline":     r["mean_b"],
        "p_value":           r["p_value"],
        "p_corrected":       r["p_value_corrected"],
        "significant":       r["significant"],
        "cohens_d":          r["cohens_d"],
        "effect_size":       r["effect_size"],
    })

summary_df = pd.DataFrame(rows)
print(summary_df[["test","p_value","p_corrected","significant","effect_size"]].to_string(index=False))

# ─────────────────────────────────────────────
# 5. HYPOTHESIS VERDICTS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("HYPOTHESIS VERDICTS")
print("=" * 60)

h1_supported = all_results[0]["significant"] or all_results[1]["significant"]
h2_supported = all_results[2]["significant"] or all_results[3]["significant"]
h3_violated  = all_results[4]["significant"] or all_results[5]["significant"]

verdicts = {
    "H1_unnecessary_scaleups": {
        "supported":   h1_supported,
        "verdict":     "SUPPORTED" if h1_supported else "NOT SUPPORTED",
        "explanation": "At least one LLM version significantly reduces unnecessary scale-ups vs rule-based."
                       if h1_supported else
                       "Neither LLM version significantly reduces unnecessary scale-ups."
    },
    "H2_oscillation": {
        "supported":   h2_supported,
        "verdict":     "SUPPORTED" if h2_supported else "NOT SUPPORTED",
        "explanation": "At least one LLM version significantly reduces oscillation."
                       if h2_supported else
                       "Neither LLM version significantly reduces oscillation."
    },
    "H3_scheduling_delay": {
        "supported":   not h3_violated,
        "verdict":     "NOT SUPPORTED (delay significantly worse)" if h3_violated
                       else "SUPPORTED (delay not significantly worse)",
        "explanation": "LLM significantly increases scheduling delay beyond acceptable range."
                       if h3_violated else
                       "LLM scheduling delay is not significantly worse than rule-based."
    },
}

for h, v in verdicts.items():
    status = "✅" if v["supported"] else "❌"
    print(f"\n  {status} {h}: {v['verdict']}")
    print(f"     {v['explanation']}")

# ─────────────────────────────────────────────
# 6. DESCRIPTIVE STATS FOR PAPER TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("DESCRIPTIVE STATS (for paper Table)")
print("=" * 60)

controllers = {
    "rule_based":        rule_metrics,
    "llm_baseline":      base_metrics,
    "llm_cluster_aware": caw_metrics,
}

metrics_to_show = ["unnecessary", "oscillation", "under_prov", "delay"]
for metric in metrics_to_show:
    print(f"\n  {metric}:")
    for ctrl, m in controllers.items():
        vals = np.array(m[metric])
        print(f"    {ctrl:<22} mean={vals.mean():.4f}  "
              f"std={vals.std():.4f}  "
              f"sum={vals.sum():.0f}")

# ─────────────────────────────────────────────
# 7. SAVE
# ─────────────────────────────────────────────
output = {
    "config": {
        "alpha":             ALPHA,
        "n_comparisons":     N_COMPARISONS,
        "alpha_corrected":   ALPHA_CORRECTED,
        "test":              "Mann-Whitney U (one-sided)",
        "effect_size":       "Cohen's d",
    },
    "test_results":  all_results,
    "verdicts":      verdicts,
}

def convert(obj):
    if isinstance(obj, (np.bool_, np.integer)):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    raise TypeError(f"Type {type(obj)} not serializable")

with open("phase4_statistical_results.json", "w") as f:
    json.dump(output, f, indent=2, default=convert)

summary_df.to_csv("phase4_summary_table.csv", index=False)

print("\nPhase 4 complete. Files produced:")
print("  phase4_statistical_results.json  — full test results")
print("  phase4_summary_table.csv         — summary for paper table")
