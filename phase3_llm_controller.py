"""
Phase 3 — LLM Log-Aware Auto-Scaling Controller (OpenAI GPT-4o)
Two prompt modes:
  PROMPT_MODE = "baseline"        — original prompt (cpu_util driven)
  PROMPT_MODE = "cluster_aware"   — improved prompt (total_cpu_req driven,
                                    cluster-specific thresholds)

Inputs : workload_with_logs.csv, feature_list.json  (from Phase 2)
         phase1_metrics.json, phase2_metrics.json    (baselines)
Outputs: llm_decisions_log_{mode}.csv
         phase3_metrics_{mode}.json
         comparison_report_{mode}.json
"""

import pandas as pd
import numpy as np
import json
import time
from openai import OpenAI

# ─────────────────────────────────────────────
# 0. CONFIG — only change things in this block
# ─────────────────────────────────────────────
from dotenv import load_dotenv
import os

load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env file")
# "baseline" or "cluster_aware"
PROMPT_MODE = "baseline"     

# PROMPT_MODE = "cluster_aware"

MODEL      = "gpt-4o"
TEMP       = 0
MAX_TOKENS = 150
QUICK_TEST = False

# Cluster-specific constants (from Phase 1 output)
CLUSTER_CPU_MEAN    = 36.6    # mean cluster_cpu_util across all windows
CLUSTER_CPU_P75     = 43.5    # 75th percentile
CLUSTER_CPU_P90     = 50.3    # 90th percentile
CPU_REQ_SCALE_UP    = 703480  # 80th percentile of total_cpu_req → scale_up label
CPU_REQ_SCALE_DOWN  = 291345  # 20th percentile of total_cpu_req → scale_down label
CPU_REQ_MAX         = 375778  # max total_cpu_req (for normalisation display)

WINDOW_SEC = 300
# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print(f"Loading Phase 2 outputs ... [PROMPT_MODE = {PROMPT_MODE}]")
workload = pd.read_csv("workload_with_logs.csv")
with open("feature_list.json") as f:
    FEATURES = json.load(f)

print(f"  Total windows : {len(workload)}")

n       = len(workload)
val_end = int(n * 0.85)
test_set = workload.iloc[val_end:].copy().reset_index(drop=True)
print(f"  Test windows  : {len(test_set)}")

if QUICK_TEST:
    low  = test_set[test_set["cluster_cpu_util"] < 35].head(7)
    mid  = test_set[(test_set["cluster_cpu_util"] >= 35) &
                    (test_set["cluster_cpu_util"] < 50)].head(6)
    high = test_set[test_set["cluster_cpu_util"] >= 50].head(7)
    test_set = pd.concat([low, mid, high]).reset_index(drop=True)
    print(f"  QUICK TEST: low={len(low)} mid={len(mid)} high={len(high)} → {len(test_set)} windows")

# ─────────────────────────────────────────────
# 2. HISTORY BUFFER
# ─────────────────────────────────────────────
history_buffer = []

def format_history(history):
    if not history:
        return "  No prior actions."
    return "\n".join([
        f"  t-{len(history)-i}: {h['action']} "
        f"(cpu_util={h['cpu']:.1f}%  cpu_req={h['cpu_req']:.0f}  class={h['class']})"
        for i, h in enumerate(history)
    ])

# ─────────────────────────────────────────────
# 3A. BASELINE PROMPT
#     Original: uses cpu_util percentage thresholds,
#     general cloud knowledge, no cluster context.
# ─────────────────────────────────────────────
def build_prompt_baseline(row, history):
    cpu_util    = row.get("cluster_cpu_util", 0)
    mem_util    = row.get("cluster_mem_util", 0)
    cpu_req     = row.get("total_cpu_req", 0)
    mem_req     = row.get("total_mem_req", 0)
    new_tasks   = row.get("new_tasks", 0)
    instances   = row.get("total_instances", 0)
    cpu_trend   = row.get("cpu_trend", 0)
    log_class   = row.get("interval_class", "normal")
    log_pattern = row.get("log_pattern", "INFO Heartbeat received")
    window      = row.get("window", 0)
    time_hr     = row.get("time_sec", 0) / 3600
    hist_lines  = format_history(history)

    return f"""You are an intelligent cloud auto-scaling controller.
Your job is to decide whether to scale_up, scale_down, or hold for the current 5-minute window.

--- CURRENT WINDOW ---
Time        : {time_hr:.1f} hrs into trace (window {window})
CPU util    : {cpu_util:.1f}%
Mem util    : {mem_util:.1f}%
CPU demand  : {cpu_req:.0f} units requested
Mem demand  : {mem_req:.1f} units requested
New tasks   : {new_tasks:.0f}
Instances   : {instances:.0f} active
CPU trend   : {"rising" if cpu_trend > 0 else "falling" if cpu_trend < 0 else "stable"} ({cpu_trend:+.2f})

--- LOG PATTERN (last 5-min interval) ---
Severity class : {log_class.upper()}
Log events     : {log_pattern}

--- RECENT SCALING HISTORY ---
{hist_lines}

--- DECISION RULES (follow in order) ---
1. SCALE_UP if BOTH conditions are true:
   - cpu_util > 60% OR new_tasks is high relative to recent windows
   - trend is rising OR log class is SPIKE_ONSET or ANOMALOUS with repeated events
   Do NOT scale_up if logs show a single isolated GC pause AND cpu_util < 65%.

2. SCALE_DOWN if ALL conditions are true:
   - cpu_util < 25% AND trend is flat or falling
   - new_tasks is low
   - log class is NORMAL (no WARN or ERROR patterns present)
   - last action was NOT scale_up (wait at least 2 windows after scaling up)

3. HOLD in all other cases — when signals are mixed or ambiguous.

4. TARGET distribution: roughly 25% scale_up, 25% scale_down, 50% hold.
   Avoid defaulting entirely to hold or entirely to scale_up.

Respond in EXACTLY this format (no extra text):
DECISION: <scale_up|scale_down|hold>
REASON: <one sentence referencing both metrics and log signals>"""


# ─────────────────────────────────────────────
# 3B. CLUSTER-AWARE PROMPT
#     Improved: uses total_cpu_req as primary signal
#     with exact cluster percentile thresholds.
#     Explains WHY cpu_util alone is not enough.
# ─────────────────────────────────────────────
def build_prompt_cluster_aware(row, history):
    cpu_util    = row.get("cluster_cpu_util", 0)
    mem_util    = row.get("cluster_mem_util", 0)
    cpu_req     = row.get("total_cpu_req", 0)
    mem_req     = row.get("total_mem_req", 0)
    new_tasks   = row.get("new_tasks", 0)
    instances   = row.get("total_instances", 0)
    cpu_trend   = row.get("cpu_trend", 0)
    log_class   = row.get("interval_class", "normal")
    log_pattern = row.get("log_pattern", "INFO Heartbeat received")
    window      = row.get("window", 0)
    time_hr     = row.get("time_sec", 0) / 3600
    hist_lines  = format_history(history)

    # Compute demand tier label for clarity
    if cpu_req >= CPU_REQ_SCALE_UP:
        demand_tier = f"HIGH (>= {CPU_REQ_SCALE_UP:,} = top 20% of this cluster)"
    elif cpu_req <= CPU_REQ_SCALE_DOWN:
        demand_tier = f"LOW  (<= {CPU_REQ_SCALE_DOWN:,} = bottom 20% of this cluster)"
    else:
        demand_tier = f"MEDIUM (between p20 and p80 of this cluster)"

    # Compute cpu_util tier
    if cpu_util >= CLUSTER_CPU_P90:
        util_tier = f"VERY HIGH (>= cluster p90 of {CLUSTER_CPU_P90}%)"
    elif cpu_util >= CLUSTER_CPU_P75:
        util_tier = f"HIGH (>= cluster p75 of {CLUSTER_CPU_P75}%)"
    elif cpu_util >= CLUSTER_CPU_MEAN:
        util_tier = f"MODERATE (>= cluster mean of {CLUSTER_CPU_MEAN}%)"
    else:
        util_tier = f"LOW (< cluster mean of {CLUSTER_CPU_MEAN}%)"

    return f"""You are an intelligent cloud auto-scaling controller for an Alibaba production cluster.
Your job is to decide whether to scale_up, scale_down, or hold for the current 5-minute window.

--- CLUSTER CONTEXT (read carefully) ---
This cluster deliberately runs at moderate CPU utilization (mean={CLUSTER_CPU_MEAN}%, max=~78%).
Do NOT use general cloud knowledge about CPU thresholds (e.g. "80% = scale_up").
Instead, use THIS cluster's percentile thresholds defined below.
The PRIMARY scaling signal is total_cpu_req (batch job demand), NOT cpu_util percentage.

--- CURRENT WINDOW ---
Time            : {time_hr:.1f} hrs into trace (window {window})
total_cpu_req   : {cpu_req:,.0f} units  → Demand tier: {demand_tier}
total_mem_req   : {mem_req:.1f} units
new_tasks       : {new_tasks:.0f}
active_instances: {instances:.0f}
cpu_util        : {cpu_util:.1f}%  → Util tier: {util_tier}
mem_util        : {mem_util:.1f}%
cpu_trend       : {"rising" if cpu_trend > 0 else "falling" if cpu_trend < 0 else "stable"} ({cpu_trend:+.2f})

--- LOG PATTERN (last 5-min interval) ---
Severity class : {log_class.upper()}
Log events     : {log_pattern}

--- RECENT SCALING HISTORY ---
{hist_lines}

--- DECISION RULES (follow in strict order) ---
1. SCALE_UP if:
   - total_cpu_req >= {CPU_REQ_SCALE_UP:,} (top 20% demand for this cluster)
   - AND log class is NOT showing a single isolated transient event
     (repeated WARN/ERROR = real pressure; single GC pause = transient, still scale_up
      if cpu_req is in HIGH tier)
   - Log class SPIKE_ONSET or ANOMALOUS with HIGH demand tier = strong scale_up signal.

2. SCALE_DOWN if ALL of:
   - total_cpu_req <= {CPU_REQ_SCALE_DOWN:,} (bottom 20% demand for this cluster)
   - AND cpu_util < {CLUSTER_CPU_MEAN:.0f}% (below cluster mean)
   - AND log class is NORMAL
   - AND last action was NOT scale_up

3. HOLD if:
   - total_cpu_req is in MEDIUM tier (between p20 and p80), OR
   - signals are conflicting (e.g. high demand but NORMAL logs, or low demand but WARN logs)

4. ANTI-OSCILLATION: never scale_down within 2 windows of a scale_up.

5. IMPORTANT: cpu_util percentage alone is NOT sufficient to trigger scale_up in this cluster.
   A window with cpu_util=44% but total_cpu_req={CPU_REQ_SCALE_UP:,} SHOULD be scaled up.

Respond in EXACTLY this format (no extra text):
DECISION: <scale_up|scale_down|hold>
REASON: <one sentence citing total_cpu_req tier, cpu_util tier, and log class>"""


# ─────────────────────────────────────────────
# 4. LLM CALL WITH RETRY
# ─────────────────────────────────────────────
client = OpenAI(api_key=API_KEY)

def call_llm(prompt, retries=3):
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=TEMP,
                max_tokens=MAX_TOKENS,
                messages=[
                    {"role": "system", "content":
                     "You are a cloud auto-scaling controller for a specific production cluster. "
                     "Always respond with DECISION and REASON exactly as instructed. "
                     "Never add extra text before or after."},
                    {"role": "user", "content": prompt}
                ]
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"  API error (attempt {attempt+1}): {e}")
            time.sleep(2 ** attempt)
    return "DECISION: hold\nREASON: API unavailable, defaulting to hold."

# ─────────────────────────────────────────────
# 5. PARSE LLM RESPONSE
# ─────────────────────────────────────────────
def parse_response(text):
    action = "hold"
    reason = ""
    for line in text.strip().splitlines():
        line = line.strip()
        if line.upper().startswith("DECISION:"):
            raw = line.split(":", 1)[1].strip().lower()
            if "scale_up" in raw or "up" in raw:
                action = "scale_up"
            elif "scale_down" in raw or "down" in raw:
                action = "scale_down"
            else:
                action = "hold"
        elif line.upper().startswith("REASON:"):
            reason = line.split(":", 1)[1].strip()
    return action, reason

# ─────────────────────────────────────────────
# 6. SELECT PROMPT FUNCTION
# ─────────────────────────────────────────────
if PROMPT_MODE == "cluster_aware":
    build_prompt = build_prompt_cluster_aware
    print("  Using CLUSTER-AWARE prompt (total_cpu_req primary signal)")
else:
    build_prompt = build_prompt_baseline
    print("  Using BASELINE prompt (cpu_util primary signal)")

# ─────────────────────────────────────────────
# 7. RUN CONTROLLER
# ─────────────────────────────────────────────
print(f"\nRunning LLM controller on {len(test_set)} windows ...\n")

results        = []
total_cost_est = 0.0

for i, (_, row) in enumerate(test_set.iterrows()):
    prompt             = build_prompt(row, history_buffer[-3:])
    raw_resp           = call_llm(prompt)
    action, reason     = parse_response(raw_resp)

    history_buffer.append({
        "action":  action,
        "cpu":     row.get("cluster_cpu_util", 0),
        "cpu_req": row.get("total_cpu_req", 0),
        "class":   row.get("interval_class", "normal"),
    })

    total_cost_est += (300 * 0.000005) + (50 * 0.000015)

    results.append({
        "window":         row["window"],
        "time_sec":       row["time_sec"],
        "cpu_util":       row.get("cluster_cpu_util", 0),
        "total_cpu_req":  row.get("total_cpu_req", 0),
        "interval_class": row.get("interval_class", "normal"),
        "true_label":     row.get("label", 1),
        "prompt_mode":    PROMPT_MODE,
        "llm_action":     action,
        "llm_reason":     reason,
        "raw_response":   raw_resp,
    })

    if (i + 1) % 25 == 0 or i == 0:
        print(f"  [{i+1:>3}/{len(test_set)}] "
              f"cpu_req={row.get('total_cpu_req',0):>9,.0f}  "
              f"cpu_util={row.get('cluster_cpu_util',0):>5.1f}%  "
              f"class={row.get('interval_class','?'):<12}  "
              f"→ {action}")

    time.sleep(0.3)

print(f"\n  Done. Estimated API cost: ${total_cost_est:.3f}")

# ─────────────────────────────────────────────
# 8. METRICS
# ─────────────────────────────────────────────
print("\nComputing metrics ...")

res_df = pd.DataFrame(results)
out_prefix = f"llm_{PROMPT_MODE}"
res_df.to_csv(f"{out_prefix}_decisions_log.csv", index=False)
print(f"  Saved → {out_prefix}_decisions_log.csv")

label_to_action = {2: "scale_up", 1: "hold", 0: "scale_down"}
res_df["true_action"] = res_df["true_label"].map(label_to_action)

correct      = (res_df["llm_action"] == res_df["true_action"]).sum()
accuracy     = correct / len(res_df)

non_hold     = res_df[res_df["llm_action"] != "hold"]
action_seq   = non_hold["llm_action"].tolist()
oscillations = sum(1 for i in range(1, len(action_seq))
                   if action_seq[i] != action_seq[i-1])
test_hours       = len(res_df) * 5 / 60
oscillation_rate = oscillations / max(test_hours, 1)

total_actions = len(non_hold)
unnecessary   = 0
for idx in res_df[res_df["llm_action"] == "scale_up"].index:
    nearby = res_df.loc[(res_df.index > idx) &
                        (res_df.index <= idx + 3) &
                        (res_df["llm_action"] == "scale_down")]
    if len(nearby) > 0:
        unnecessary += 1

spike_idx = res_df[res_df["cpu_util"] > CLUSTER_CPU_P75].index.tolist()
delays = []
for idx in spike_idx:
    resp = res_df.loc[(res_df.index >= idx) & (res_df["llm_action"] == "scale_up")]
    if len(resp) > 0:
        delays.append((resp.index[0] - idx) * 5)
avg_delay = float(np.mean(delays)) if delays else 0.0

# Under-provisioning: true=scale_up but LLM said hold/scale_down
under_prov = res_df[(res_df["true_label"] == 2) &
                    (res_df["llm_action"] != "scale_up")]
under_prov_pct = round(100 * len(under_prov) / max(len(res_df), 1), 2)

action_counts = res_df["llm_action"].value_counts().to_dict()

print("\n  Decisions by interval class:")
class_action = res_df.groupby(["interval_class","llm_action"]).size().unstack(fill_value=0)
print(class_action.to_string())

metrics_llm = {
    "controller":               f"llm_gpt4o_{PROMPT_MODE}",
    "prompt_mode":              PROMPT_MODE,
    "test_windows":             len(res_df),
    "accuracy_vs_oracle":       round(accuracy, 4),
    "total_actions":            int(total_actions),
    "action_counts":            action_counts,
    "unnecessary_scaleups":     int(unnecessary),
    "unnecessary_pct":          round(100 * unnecessary / max(int(total_actions), 1), 2),
    "under_provisioning_count": int(len(under_prov)),
    "under_provisioning_pct":   under_prov_pct,
    "oscillation_count":        int(oscillations),
    "oscillation_rate_per_hr":  round(oscillation_rate, 4),
    "avg_scheduling_delay_min": round(avg_delay, 3),
    "estimated_api_cost_usd":   round(total_cost_est, 3),
}
print("\n" + json.dumps(metrics_llm, indent=2))

with open(f"phase3_metrics_{PROMPT_MODE}.json", "w") as f:
    json.dump(metrics_llm, f, indent=2)
print(f"  Saved → phase3_metrics_{PROMPT_MODE}.json")

# ─────────────────────────────────────────────
# 9. FOUR-WAY COMPARISON REPORT
#    rule_based | ml_rf | llm_baseline | llm_cluster_aware
# ─────────────────────────────────────────────
print("\nGenerating comparison report ...")

with open("phase1_metrics.json") as f: m1 = json.load(f)
with open("phase2_metrics.json") as f: m2 = json.load(f)

# Load other LLM mode if it exists
other_mode = "baseline" if PROMPT_MODE == "cluster_aware" else "cluster_aware"
other_metrics_file = f"phase3_metrics_{other_mode}.json"
try:
    with open(other_metrics_file) as f:
        m_other = json.load(f)
    print(f"  Found {other_metrics_file} — including in report")
except FileNotFoundError:
    m_other = None
    print(f"  {other_metrics_file} not found — run the other mode to complete the comparison")

def pct_change(baseline, new):
    if baseline is None or new is None or baseline == 0:
        return "N/A"
    return f"{((new - baseline) / baseline * 100):+.1f}%"

metrics_row = ["total_actions","unnecessary_scaleups","unnecessary_pct",
               "oscillation_rate_per_hr","avg_scheduling_delay_min",
               "under_provisioning_pct"]

report = {
    "prompt_modes_run": [PROMPT_MODE] + ([other_mode] if m_other else []),
    "comparison": {
        "metric":          metrics_row,
        "rule_based":      [m1.get(k) for k in metrics_row],
        "ml_rf":           [m2.get(k) for k in metrics_row],
        f"llm_{PROMPT_MODE}": [metrics_llm.get(k) for k in metrics_row],
    },
    "hypothesis_check": {
        "H1_unnecessary_vs_rule":   pct_change(m1.get("unnecessary_pct"), metrics_llm.get("unnecessary_pct")),
        "H2_oscillation_vs_rule":   pct_change(m1.get("oscillation_rate_per_hr"), metrics_llm.get("oscillation_rate_per_hr")),
        "H2_oscillation_vs_ml":     pct_change(m2.get("oscillation_rate_per_hr"), metrics_llm.get("oscillation_rate_per_hr")),
        "H3_delay_vs_rule":         pct_change(m1.get("avg_scheduling_delay_min"), metrics_llm.get("avg_scheduling_delay_min")),
        "H1_target": ">=15% reduction in unnecessary scale-ups vs rule-based",
        "H2_target": ">=20% reduction in oscillation vs both baselines",
        "H3_target": "<=5% increase in scheduling delay vs rule-based",
    }
}

if m_other:
    report["comparison"][f"llm_{other_mode}"] = [m_other.get(k) for k in metrics_row]
    report["prompt_ablation"] = {
        "unnecessary_pct_delta":          pct_change(
            m_other.get("unnecessary_pct"), metrics_llm.get("unnecessary_pct")),
        "oscillation_rate_delta":         pct_change(
            m_other.get("oscillation_rate_per_hr"), metrics_llm.get("oscillation_rate_per_hr")),
        "under_provisioning_pct_delta":   pct_change(
            m_other.get("under_provisioning_pct"), metrics_llm.get("under_provisioning_pct")),
        "accuracy_delta":                 pct_change(
            m_other.get("accuracy_vs_oracle"), metrics_llm.get("accuracy_vs_oracle")),
    }

print("\n── COMPARISON TABLE ──")
col_w = 14
header = f"  {'metric':<35}" + "".join(f"{k:<{col_w}}" for k in report["comparison"] if k != "metric")
print(header)
for i, metric in enumerate(metrics_row):
    row_str = f"  {metric:<35}"
    for k, v in report["comparison"].items():
        if k == "metric":
            continue
        val = v[i]
        row_str += f"{str(val):<{col_w}}"
    print(row_str)

print("\n── HYPOTHESIS CHECK ──")
for k, v in report["hypothesis_check"].items():
    if not k.endswith("target"):
        print(f"  {k}: {v}")

if m_other and "prompt_ablation" in report:
    print(f"\n── PROMPT ABLATION ({other_mode} → {PROMPT_MODE}) ──")
    for k, v in report["prompt_ablation"].items():
        print(f"  {k}: {v}")

out_report = f"comparison_report_{PROMPT_MODE}.json"
with open(out_report, "w") as f:
    json.dump(report, f, indent=2)
print(f"\n  Saved → {out_report}")

print(f"\nPhase 3 [{PROMPT_MODE}] complete. Files produced:")
print(f"  {out_prefix}_decisions_log.csv")
print(f"  phase3_metrics_{PROMPT_MODE}.json")
print(f"  {out_report}")