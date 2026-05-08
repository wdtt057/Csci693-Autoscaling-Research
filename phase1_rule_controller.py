"""
Phase 1 v2 — Data Preprocessing + Rule-Based Controller
Uses total_cpu_req as primary scaling signal (machine_usage sparse).
Uses percentile-based oracle labels for balanced ML training data.

Inputs : batch_task.csv, machine_usage.csv
Outputs: workload_5min.csv, rule_based_log.csv, phase1_metrics.json
"""

import pandas as pd
import numpy as np
import json

# ─────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────
BATCH_TASK_CSV    = "data/batch_task.csv"
MACHINE_USAGE_CSV = "data/machine_usage.csv"
WINDOW_SEC        = 300       # 5-minute bins
COOLDOWN_WINDOWS  = 2         # 10 min cooldown
STARTING_INSTANCES = 10

# Scaling thresholds on normalised total_cpu_req [0,1]
SCALE_UP_THRESH   = 0.80
SCALE_DOWN_THRESH = 0.20

# Oracle label percentiles 
LABEL_UP_PERCENTILE   = 80   # top 20% → scale_up
LABEL_DOWN_PERCENTILE = 20   # bottom 20% → scale_down

# ─────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────
print("Loading batch_task.csv ...")
bt = pd.read_csv(
    BATCH_TASK_CSV, header=None,
    names=["task_name","instance_num","job_name","task_type","status",
           "start_time","end_time","plan_cpu","plan_mem"]
)
print(f"  rows: {len(bt):,}")

print("Loading machine_usage.csv ...")
mu = pd.read_csv(
    MACHINE_USAGE_CSV, header=None,
    names=["machine_id","time_stamp","cpu_util_percent","mem_util_percent",
           "mem_gps","mkpi","net_in","net_out","disk_io_percent"]
)
print(f"  rows: {len(mu):,}")

# ─────────────────────────────────────────────
# 2. CLEAN
# ─────────────────────────────────────────────
for col in ["cpu_util_percent","mem_util_percent","disk_io_percent"]:
    mu[col] = pd.to_numeric(mu[col], errors="coerce").replace([-1, 101], np.nan)

bt["start_time"]   = pd.to_numeric(bt["start_time"],   errors="coerce")
bt["end_time"]     = pd.to_numeric(bt["end_time"],     errors="coerce")
bt["plan_cpu"]     = pd.to_numeric(bt["plan_cpu"],     errors="coerce")
bt["plan_mem"]     = pd.to_numeric(bt["plan_mem"],     errors="coerce")
bt["instance_num"] = pd.to_numeric(bt["instance_num"], errors="coerce")
mu["time_stamp"]   = pd.to_numeric(mu["time_stamp"],   errors="coerce")

bt = bt.dropna(subset=["start_time","plan_cpu"])
mu = mu.dropna(subset=["time_stamp","cpu_util_percent"])
print(f"  After cleaning — batch_task: {len(bt):,}, machine_usage: {len(mu):,}")

# ─────────────────────────────────────────────
# 3. BUILD 5-MINUTE WINDOWS
# ─────────────────────────────────────────────
print("\nBuilding 5-minute workload windows ...")

bt["window"] = (bt["start_time"] // WINDOW_SEC).astype(int)
bt_agg = bt.groupby("window").agg(
    new_tasks       =("task_name",    "count"),
    total_instances =("instance_num", "sum"),
    total_cpu_req   =("plan_cpu",     "sum"),
    total_mem_req   =("plan_mem",     "sum"),
    mean_cpu_req    =("plan_cpu",     "mean"),
).reset_index()

mu["window"] = (mu["time_stamp"] // WINDOW_SEC).astype(int)
mu_agg = mu.groupby("window").agg(
    cluster_cpu_util=("cpu_util_percent", "mean"),
    cluster_mem_util=("mem_util_percent", "mean"),
    machine_count   =("machine_id",       "nunique"),
).reset_index()

workload = pd.merge(bt_agg, mu_agg, on="window", how="outer").sort_values("window")
workload = workload.fillna(0).reset_index(drop=True)
workload["time_sec"] = workload["window"] * WINDOW_SEC

print(f"  Total windows : {len(workload)}")
print(f"  Time span     : {workload['time_sec'].min():.0f}s – "
      f"{workload['time_sec'].max():.0f}s "
      f"({(workload['time_sec'].max()-workload['time_sec'].min())/3600:.1f} hrs)")

# ─────────────────────────────────────────────
# 4. NORMALISE CPU SIGNAL
#    Use total_cpu_req as primary (has real variance).
#    Keep cluster_cpu_util as a supplementary feature.
# ─────────────────────────────────────────────
max_cpu = workload["total_cpu_req"].max()
workload["cpu_norm"] = workload["total_cpu_req"] / max_cpu  # [0, 1]

print(f"\n  cpu_norm stats — mean:{workload['cpu_norm'].mean():.4f}  "
      f"p80:{workload['cpu_norm'].quantile(0.8):.4f}  "
      f"max:{workload['cpu_norm'].max():.4f}")

# ─────────────────────────────────────────────
# 5. RULE-BASED CONTROLLER SIMULATION
# ─────────────────────────────────────────────
print("\nRunning Rule-Based Controller ...")

results = []
current_instances  = STARTING_INSTANCES
last_action_window = -9999

for _, row in workload.iterrows():
    w   = int(row["window"])
    cpu = row["cpu_norm"]

    action      = "hold"
    in_cooldown = (w - last_action_window) < COOLDOWN_WINDOWS

    if not in_cooldown:
        if cpu > SCALE_UP_THRESH:
            current_instances += 1
            action = "scale_up"
            last_action_window = w
        elif cpu < SCALE_DOWN_THRESH and current_instances > 1:
            current_instances -= 1
            action = "scale_down"
            last_action_window = w

    results.append({
        "window":          w,
        "time_sec":        row["time_sec"],
        "cpu_norm":        cpu,
        "cpu_util":        row["cluster_cpu_util"],
        "mem_util":        row["cluster_mem_util"],
        "new_tasks":       row["new_tasks"],
        "total_instances": row["total_instances"],
        "fleet_size":      current_instances,
        "action":          action,
    })

log_df = pd.DataFrame(results)

# ─────────────────────────────────────────────
# 6. PERCENTILE-BASED ORACLE LABELS
#    Balanced: top 20% cpu demand → scale_up
#              bottom 20%         → scale_down
#              middle 60%         → hold
# ─────────────────────────────────────────────
p_up   = workload["total_cpu_req"].quantile(LABEL_UP_PERCENTILE   / 100)
p_down = workload["total_cpu_req"].quantile(LABEL_DOWN_PERCENTILE / 100)
print(f"\n  Oracle label thresholds — "
      f"scale_up >= {p_up:.1f}  |  scale_down <= {p_down:.1f}")

def oracle_label(cpu_req):
    if cpu_req >= p_up:
        return 2   # scale_up
    elif cpu_req <= p_down:
        return 0   # scale_down
    else:
        return 1   # hold

workload["label"] = workload["total_cpu_req"].apply(oracle_label)

lc = workload["label"].value_counts().sort_index()
print(f"  Label distribution — "
      f"scale_down(0):{lc.get(0,0)}  "
      f"hold(1):{lc.get(1,0)}  "
      f"scale_up(2):{lc.get(2,0)}")

# Save both outputs
workload.to_csv("workload_5min.csv", index=False)
log_df.to_csv("rule_based_log.csv", index=False)
print("\n  Saved → workload_5min.csv (with oracle labels)")
print("  Saved → rule_based_log.csv")

# ─────────────────────────────────────────────
# 7. EVALUATION METRICS
# ─────────────────────────────────────────────
print("\nComputing evaluation metrics ...")

non_hold      = log_df[log_df["action"] != "hold"]
total_actions = len(non_hold)
action_seq    = non_hold["action"].tolist()
oscillations  = sum(
    1 for i in range(1, len(action_seq))
    if action_seq[i] != action_seq[i-1]
)
total_hours      = (log_df["time_sec"].max() - log_df["time_sec"].min()) / 3600
oscillation_rate = oscillations / max(total_hours, 1)

# Unnecessary scale-ups: scale-up followed by scale-down within 3 windows
unnecessary = 0
for sup_w in log_df[log_df["action"]=="scale_up"]["window"].tolist():
    nearby = log_df[
        (log_df["window"] > sup_w) &
        (log_df["window"] <= sup_w + 3) &
        (log_df["action"] == "scale_down")
    ]
    if len(nearby) > 0:
        unnecessary += 1

# Scheduling delay: windows between spike onset and next scale-up
spike_windows = log_df[log_df["cpu_norm"] > SCALE_UP_THRESH]["window"].tolist()
delays = []
for sw in spike_windows:
    resp = log_df[(log_df["window"] >= sw) & (log_df["action"] == "scale_up")]
    if len(resp) > 0:
        delays.append((resp.iloc[0]["window"] - sw) * WINDOW_SEC / 60)
avg_delay = float(np.mean(delays)) if delays else 0.0

# Over-provisioning: excess capacity above actual demand
over_prov = (
    log_df["fleet_size"] * SCALE_UP_THRESH - log_df["cpu_norm"] * log_df["fleet_size"]
).clip(lower=0).mean()

metrics = {
    "controller":               "rule_based",
    "total_windows":            len(log_df),
    "total_actions":            int(total_actions),
    "scale_up_count":           int((log_df["action"]=="scale_up").sum()),
    "scale_down_count":         int((log_df["action"]=="scale_down").sum()),
    "unnecessary_scaleups":     int(unnecessary),
    "unnecessary_pct":          round(100*unnecessary/max(total_actions,1), 2),
    "oscillation_count":        int(oscillations),
    "oscillation_rate_per_hr":  round(oscillation_rate, 4),
    "avg_scheduling_delay_min": round(avg_delay, 3),
    "avg_over_prov_ratio":      round(float(over_prov), 4),
}

print(json.dumps(metrics, indent=2))
with open("phase1_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\n  Saved → phase1_metrics.json")
print("\nPhase 1 complete.")
print("  workload_5min.csv, rule_based_log.csv, phase1_metrics.json")