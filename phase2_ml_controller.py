"""
Phase 2 — Log Pattern Injection + ML Controller Training (fixed)
Inputs : workload_5min.csv, rule_based_log.csv  (from Phase 1)
Outputs: workload_with_logs.csv, ml_controller.pkl, scaler.pkl,
         phase2_metrics.json
"""

import pandas as pd
import numpy as np
import json
import random
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ─────────────────────────────────────────────
# 1. LOAD PHASE-1 OUTPUTS
# ─────────────────────────────────────────────
print("Loading Phase 1 outputs ...")
workload = pd.read_csv("workload_5min.csv")
log_df   = pd.read_csv("rule_based_log.csv")
print(f"  workload windows: {len(workload)},  rule log rows: {len(log_df)}")

# ── DIAGNOSIS ─────────────────────────────────
print("\nDEBUG — workload columns:")
print(workload.columns.tolist())
print("\nDEBUG — first 3 rows:")
print(workload.head(3).to_string())
print("\nDEBUG — column variances (non-zero only):")
numeric_cols = workload.select_dtypes(include=[np.number]).columns.tolist()
variances = workload[numeric_cols].var()
print(variances[variances > 0].sort_values(ascending=False).to_string())
# ──────────────────────────────────────────────

# ─────────────────────────────────────────────
# 2. PICK BEST CPU / MEM SIGNAL
# ─────────────────────────────────────────────
def pick_signal(candidates, workload, label):
    for col in candidates:
        if col in workload.columns and workload[col].var() > 0:
            print(f"  {label} signal: {col}")
            return col
    # fallback: normalise new_tasks
    print(f"  WARNING: no variance found for {label}, using new_tasks as proxy")
    workload["__proxy__"] = workload["new_tasks"].fillna(0)
    mx = workload["__proxy__"].max()
    if mx > 0:
        workload["__proxy__"] = workload["__proxy__"] / mx * 100
    return "__proxy__"

CPU_COL = pick_signal(["cluster_cpu_util", "total_cpu_req", "new_tasks"], workload, "CPU")
MEM_COL = pick_signal(["cluster_mem_util", "total_mem_req"], workload, "MEM")

# Normalise if not already on [0,100]
for col in [CPU_COL, MEM_COL]:
    mx = workload[col].max()
    if mx > 100:
        workload[col] = workload[col] / mx * 100

# ─────────────────────────────────────────────
# 3. CLASSIFY INTERVALS (percentile-based)
# ─────────────────────────────────────────────
print("\nClassifying workload intervals ...")

cpu   = workload[CPU_COL].fillna(0).values
trend = pd.Series(cpu).diff().fillna(0)
p75   = np.percentile(cpu, 75)
p90   = np.percentile(cpu, 90)
print(f"  {CPU_COL} — mean:{cpu.mean():.4f}  p75:{p75:.4f}  p90:{p90:.4f}")

# If still zero variance, classify by task arrival count
if p90 == p75 == 0:
    print("  Zero variance — classifying by task count instead")
    proxy = workload["new_tasks"].fillna(0).values
    p75 = np.percentile(proxy, 75)
    p90 = np.percentile(proxy, 90)
    signal = proxy
else:
    signal = cpu

def classify(i):
    v = signal[i]
    t = trend.iloc[i]
    if v >= p90:
        return "anomalous"
    elif v >= p75 and t > 0:
        return "spike_onset"
    else:
        return "normal"

workload["interval_class"] = [classify(i) for i in range(len(workload))]
counts = workload["interval_class"].value_counts()
print(f"  normal:{counts.get('normal',0)}  spike_onset:{counts.get('spike_onset',0)}  anomalous:{counts.get('anomalous',0)}")

# ─────────────────────────────────────────────
# 4. INJECT LOG PATTERNS
# ─────────────────────────────────────────────
print("\nInjecting log pattern templates ...")

LOG_TEMPLATES = {
    "normal": [
        "INFO  Heartbeat received from node <*> at <*>",
        "INFO  Block <*> replicated successfully to <*>",
        "INFO  Job <*> completed in <*>ms on machine <*>",
        "INFO  Resource allocation confirmed for task <*>",
        "INFO  Scheduler cycle <*> finished, queue depth: <*>",
    ],
    "spike_onset": [
        "WARN  Slow response from node <*>: <*>ms (threshold: <*>ms)",
        "WARN  GC pause detected on machine <*>: <*>ms",
        "WARN  Connection pool exhausted on <*>, waiting <*>ms",
        "WARN  Retry attempt <*> for task <*> on node <*>",
        "WARN  CPU queue depth rising on machine <*>: <*> pending",
        "WARN  Memory pressure on node <*>: <*>% used",
    ],
    "anomalous": [
        "ERROR Cannot connect to node <*> after <*> retries",
        "ERROR Task <*> failed: out of memory on machine <*>",
        "ERROR Node <*> marked as lost, rescheduling <*> tasks",
        "ERROR Disk quota exceeded on machine <*>: <*>%",
        "ERROR Job <*> aborted: dependency task <*> failed",
        "FATAL Machine <*> unreachable, triggering failover",
    ],
}

def sample_log(cls, n=5):
    return " | ".join(random.choices(LOG_TEMPLATES[cls], k=n))

workload["log_pattern"] = workload["interval_class"].apply(sample_log)

print("  Sample log patterns:")
for cls in ["normal", "spike_onset", "anomalous"]:
    subset = workload[workload["interval_class"] == cls]["log_pattern"]
    if len(subset) > 0:
        print(f"  [{cls}] {subset.iloc[0][:90]}...")
    else:
        print(f"  [{cls}] (no samples in this window)")

# ─────────────────────────────────────────────
# 5. FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\nEngineering features ...")

cpu_s = pd.Series(workload[CPU_COL].fillna(0).values)
mem_s = pd.Series(workload[MEM_COL].fillna(0).values)
tasks = pd.Series(workload["new_tasks"].fillna(0).values if "new_tasks" in workload.columns else cpu_s.values)

workload["cpu_roll_mean_3"]   = cpu_s.rolling(3, min_periods=1).mean().values
workload["cpu_roll_std_3"]    = cpu_s.rolling(3, min_periods=1).std().fillna(0).values
workload["cpu_trend"]         = cpu_s.diff().fillna(0).values
workload["cpu_roll_mean_6"]   = cpu_s.rolling(6, min_periods=1).mean().values
workload["mem_roll_mean_3"]   = mem_s.rolling(3, min_periods=1).mean().values
workload["mem_trend"]         = mem_s.diff().fillna(0).values
workload["task_arrival_rate"] = tasks.rolling(3, min_periods=1).mean().values

candidate_features = [
    CPU_COL, MEM_COL,
    "cpu_roll_mean_3", "cpu_roll_std_3", "cpu_trend",
    "cpu_roll_mean_6", "mem_roll_mean_3", "mem_trend",
    "task_arrival_rate", "new_tasks",
    "total_instances", "total_cpu_req", "total_mem_req",
]
seen = set()
FEATURES = []
for f in candidate_features:
    if f in workload.columns and f not in seen:
        seen.add(f)
        FEATURES.append(f)
print(f"  Features: {FEATURES}")

# ─────────────────────────────────────────────
# 6. LABELS FROM RULE LOG
# ─────────────────────────────────────────────
if "label" not in workload.columns:
    # fallback: derive from rule log
    label_map = {"scale_up": 2, "hold": 1, "scale_down": 0}
    log_df["label"] = log_df["action"].map(label_map)
    workload = workload.merge(log_df[["window","label"]], on="window", how="left")
    workload["label"] = workload["label"].fillna(1).astype(int)
else:
    print("  Labels loaded from workload_5min.csv (percentile oracle)")
    workload["label"] = workload["label"].astype(int)

lc = workload["label"].value_counts().sort_index()
print(f"  Labels — scale_down(0):{lc.get(0,0)}  hold(1):{lc.get(1,0)}  scale_up(2):{lc.get(2,0)}")

# ─────────────────────────────────────────────
# 7. TIME-ORDERED SPLIT 70 / 15 / 15
# ─────────────────────────────────────────────
print("\nSplitting (time-ordered 70/15/15) ...")

X = workload[FEATURES].values.astype(float)
y = workload["label"].values
n = len(X)

train_end = int(n * 0.70)
val_end   = int(n * 0.85)

X_train, y_train = X[:train_end],        y[:train_end]
X_val,   y_val   = X[train_end:val_end], y[train_end:val_end]
X_test,  y_test  = X[val_end:],          y[val_end:]
print(f"  Train:{len(X_train)}  Val:{len(X_val)}  Test:{len(X_test)}")

# Impute NaN → scale
imputer = SimpleImputer(strategy="median")
scaler  = StandardScaler()
X_train = scaler.fit_transform(imputer.fit_transform(X_train))
X_val   = scaler.transform(imputer.transform(X_val))
X_test  = scaler.transform(imputer.transform(X_test))

# ─────────────────────────────────────────────
# 8. TRAIN
# ─────────────────────────────────────────────
unique_train = np.unique(y_train)
present_names = ["scale_down","hold","scale_up"]
print(f"\n  Classes in train: {unique_train}")

print("Training Random Forest ...")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=12, min_samples_leaf=5,
    class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1
)
rf.fit(X_train, y_train)

print("Training Logistic Regression ...")
lr = LogisticRegression(
    max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED
)
lr.fit(X_train, y_train)

print("\n── Random Forest — Validation ──")
print(classification_report(y_val, rf.predict(X_val),
      labels=unique_train,
      target_names=[present_names[i] for i in unique_train],
      zero_division=0))

print("── Random Forest — Test ──")
test_pred_rf = rf.predict(X_test)
print(classification_report(y_test, test_pred_rf,
      labels=unique_train,
      target_names=[present_names[i] for i in unique_train],
      zero_division=0))

print("── Logistic Regression — Test ──")
print(classification_report(y_test, lr.predict(X_test),
      labels=unique_train,
      target_names=[present_names[i] for i in unique_train],
      zero_division=0))

importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nTop feature importances:")
print(importances.head(6).round(4).to_string())

# ─────────────────────────────────────────────
# 9. SIMULATE ML CONTROLLER ON TEST SET
# ─────────────────────────────────────────────
action_map = {2:"scale_up", 1:"hold", 0:"scale_down"}
test_wl = workload.iloc[val_end:].copy().reset_index(drop=True)
test_wl["ml_action"] = [action_map[p] for p in test_pred_rf]

non_hold = test_wl[test_wl["ml_action"] != "hold"]
total_actions = len(non_hold)
action_seq = non_hold["ml_action"].tolist()
oscillations = sum(1 for i in range(1, len(action_seq)) if action_seq[i] != action_seq[i-1])
test_hours = len(test_wl) * 5 / 60
oscillation_rate = oscillations / max(test_hours, 1)

unnecessary = 0
for idx in test_wl[test_wl["ml_action"]=="scale_up"].index:
    if len(test_wl.loc[(test_wl.index>idx)&(test_wl.index<=idx+3)&(test_wl["ml_action"]=="scale_down")]) > 0:
        unnecessary += 1

metrics_ml = {
    "controller": "ml_random_forest",
    "test_windows": len(test_wl),
    "total_actions": int(total_actions),
    "unnecessary_scaleups": int(unnecessary),
    "unnecessary_pct": round(100*unnecessary/max(int(total_actions),1), 2),
    "oscillation_count": int(oscillations),
    "oscillation_rate_per_hr": round(oscillation_rate, 4),
    "features_used": FEATURES,
    "feature_importances": importances.round(4).to_dict(),
}
print("\n" + json.dumps(metrics_ml, indent=2))

# ─────────────────────────────────────────────
# 10. SAVE
# ─────────────────────────────────────────────
workload.to_csv("workload_with_logs.csv", index=False)
joblib.dump(rf,      "ml_controller.pkl")
joblib.dump(lr,      "ml_controller_lr.pkl")
joblib.dump(imputer, "imputer.pkl")
joblib.dump(scaler,  "scaler.pkl")
with open("phase2_metrics.json","w") as f: json.dump(metrics_ml, f, indent=2)
with open("feature_list.json","w") as f:  json.dump(FEATURES, f)

print("\nPhase 2 complete.")
print("  workload_with_logs.csv, ml_controller.pkl, scaler.pkl")
print("  imputer.pkl, phase2_metrics.json, feature_list.json")