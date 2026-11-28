from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/parquet_files/train"
OUT = ROOT / "outputs/tables/auc_trigger"

LABEL_DELAY = 8
RETRAIN_EVERY = 4
TRAIN_WINDOW = 16
MONITOR_WINDOW = 4
EVENT_WINDOW = 4
MIN_MONITOR_APPS = 1000
MIN_MONITOR_DEFAULTS = 20
ALARM_QUANTILE = 0.05

STRATEGIES = ("fixed", "periodic", "periodic_8", "drift")
BASE_COLUMNS = ["case_id", "date_decision", "WEEK_NUM", "target"]
STATIC_FILES = [
    DATA / "train_static_0_0.parquet",
    DATA / "train_static_0_1.parquet",
]

base = pd.read_parquet(DATA / "train_base.parquet", columns=BASE_COLUMNS)
if base[BASE_COLUMNS].isna().any().any():
    raise SystemExit("主表关键字段存在缺失，请先检查 01_data_check.py 的输出。")
if base["case_id"].duplicated().any() or not base["target"].isin([0, 1]).all():
    raise SystemExit("主表申请编号重复，或标签包含非 0/1 值。")

# 首轮使用静态分片共有的数值及布尔字段，日期、字符串和标识字段单独处理。
schemas = [pq.read_schema(path) for path in STATIC_FILES]
features = [
    field.name
    for field in schemas[0]
    if field.name in schemas[1].names
    and field.name not in {*BASE_COLUMNS, "MONTH"}
    and all(
        pa.types.is_integer(schema.field(field.name).type)
        or pa.types.is_floating(schema.field(field.name).type)
        or pa.types.is_boolean(schema.field(field.name).type)
        for schema in schemas
    )
]
if not features:
    raise SystemExit("两个静态分片没有可用的公共数值特征。")

parts = []
for path in STATIC_FILES:
    part = pd.read_parquet(path, columns=["case_id", *features])
    for feature in features:
        part[feature] = part[feature].astype("float32")
    parts.append(part)

static = pd.concat(parts, ignore_index=True)
del parts, part
if static["case_id"].isna().any() or static["case_id"].duplicated().any():
    raise SystemExit("静态分片中 case_id 缺失或重复，请先检查关联关系。")

unmatched = int((~base["case_id"].isin(static["case_id"])).sum())
data = base.merge(static, on="case_id", how="left", validate="one_to_one")
del base, static
data.sort_values(["WEEK_NUM", "case_id"], inplace=True, ignore_index=True)

weeks = np.sort(data["WEEK_NUM"].unique()).astype(int)
n_weeks = len(weeks)
validation_start = int(weeks[int(n_weeks * 0.55)])
test_start = int(weeks[int(n_weeks * 0.80)])
test_weeks = weeks[weeks >= test_start]

week_values = data["WEEK_NUM"].to_numpy()
y = data["target"].to_numpy(dtype=np.int8)
X = data[features]
week_slices = {
    int(week): slice(
        np.searchsorted(week_values, week, side="left"),
        np.searchsorted(week_values, week, side="right"),
    )
    for week in weeks
}


def fit(mask):
    if len(np.unique(y[mask])) < 2:
        raise SystemExit("某个训练窗口缺少正类或负类，请检查周分布。")
    start = perf_counter()
    model = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(X.loc[mask], y[mask])
    return model, perf_counter() - start


def evaluate(actual, predicted):
    two_classes = len(np.unique(actual)) == 2
    return {
        "applications": len(actual),
        "defaults": int(actual.sum()),
        "default_rate": float(actual.mean()),
        "mean_predicted_risk": float(predicted.mean()),
        "calibration_gap": float(predicted.mean() - actual.mean()),
        "roc_auc": roc_auc_score(actual, predicted) if two_classes else np.nan,
        "average_precision": (
            average_precision_score(actual, predicted) if two_classes else np.nan
        ),
        "brier": float(np.mean((actual - predicted) ** 2)),
    }


def monitor_score(history, latest_mature):
    cohort_weeks = [
        week for week in history
        if latest_mature - MONITOR_WINDOW < week <= latest_mature
    ]
    if len(cohort_weeks) != MONITOR_WINDOW:
        return np.nan
    counts = [history[week] for week in cohort_weeks]
    applications = sum(row[0] for row in counts)
    defaults = sum(row[1] for row in counts)
    if applications < MIN_MONITOR_APPS or defaults < MIN_MONITOR_DEFAULTS:
        return np.nan
    if defaults == applications:
        return np.nan
    actual = np.concatenate([row[2] for row in counts])
    predicted = np.concatenate([row[3] for row in counts])
    return float(roc_auc_score(actual, predicted))


print(
    f"申请数={len(data):,}，数值特征={len(features)}，"
    f"未匹配静态特征的申请={unmatched:,}，有效周数={n_weeks}",
    flush=True,
)

# 初始模型只使用验证首周预测之前已经可获得的标签。
initial_mask = week_values <= validation_start - LABEL_DELAY - 1
initial, initial_seconds = fit(initial_mask)

# 仅使用测试首周前已成熟的验证样本确定阈值。
validation_history = {}
for week in range(validation_start, test_start - LABEL_DELAY):
    rows = week_slices.get(week)
    if rows is not None:
        prob = initial.predict_proba(X.iloc[rows])[:, 1]
        actual = y[rows]
        validation_history[week] = (
            len(actual), int(actual.sum()), actual.copy(), prob.copy()
        )

scores = [
    monitor_score(validation_history, week)
    for week in sorted(validation_history)
]
scores = [score for score in scores if np.isfinite(score)]
if len(scores) < 8:
    raise SystemExit(
        f"可用验证监测窗口只有 {len(scores)} 个。"
        "请依据 01_weekly_summary.csv 重新确定验证期，再运行测试。"
    )
threshold = float(np.quantile(scores, ALARM_QUANTILE))
print(
    f"验证起点={validation_start}，测试起点={test_start}，"
    f"验证窗口数={len(scores)}，预警阈值={threshold:.6f}",
    flush=True,
)

# 验证期阈值确定后，再对测试期施加模拟冲击。
SHOCK_START = 75
SWAP_FRACTION = 0.50
rng = np.random.default_rng(20261107)
y = y.copy()
shock_rows = []

for week in test_weeks[test_weeks >= SHOCK_START]:
    rows = week_slices[int(week)]
    actual = y[rows]
    original_defaults = int(actual.sum())
    risk = initial.predict_proba(X.iloc[rows])[:, 1]

    positive = np.flatnonzero(actual == 1)
    positive_by_risk = positive[np.argsort(risk[positive], kind="stable")]
    n_swap = int(original_defaults * SWAP_FRACTION)
    high_risk_positive = positive_by_risk[original_defaults // 2:]
    low_risk_negative = np.flatnonzero(
        (actual == 0) & (risk <= np.quantile(risk, 0.25))
    )

    if len(high_risk_positive) < n_swap or len(low_risk_negative) < n_swap:
        raise SystemExit(f"第 {week} 周可交换的候选样本不足。")

    removed = rng.choice(high_risk_positive, size=n_swap, replace=False)
    added = rng.choice(low_risk_negative, size=n_swap, replace=False)
    actual[removed] = 0
    actual[added] = 1

    simulated_defaults = int(actual.sum())
    if simulated_defaults != original_defaults:
        raise SystemExit(f"第 {week} 周违约数核对失败。")

    shock_rows.append({
        "week": int(week),
        "applications": len(actual),
        "original_defaults": original_defaults,
        "simulated_defaults": simulated_defaults,
        "swapped_pairs": n_swap,
        "default_rate": simulated_defaults / len(actual),
    })

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame(shock_rows).to_csv(
    OUT / "06_label_swap_audit.csv", index=False, encoding="utf-8-sig"
)
print(f"模拟冲击起点={SHOCK_START}，标签交换比例={SWAP_FRACTION:.0%}", flush=True)

models = dict.fromkeys(STRATEGIES, initial)
versions = dict.fromkeys(STRATEGIES, 0)
fit_seconds = dict.fromkeys(STRATEGIES, 0.0)
predictions = {strategy: {} for strategy in STRATEGIES}
# 使用测试开始前已成熟的验证样本初始化监测历史。
drift_history = validation_history.copy()
pending_validation = {}
for validation_week in range(max(validation_start, test_start - LABEL_DELAY), test_start):
    rows = week_slices.get(validation_week)
    if rows is not None:
        pending_validation[validation_week] = initial.predict_proba(X.iloc[rows])[:, 1]
weekly_rows = []
last_drift_update = test_start - 1
scheduled_updates = {
    week for week in range(test_start + RETRAIN_EVERY - 1, int(test_weeks[-1]), RETRAIN_EVERY)
}
can_update_through = int(test_weeks[-1]) - 1

for week in range(test_start, int(test_weeks[-1]) + 1):
    rows = week_slices.get(week)
    versions_used = versions.copy()

    # 先预测本周新申请。
    if rows is not None:
        for strategy in STRATEGIES:
            predictions[strategy][week] = models[strategy].predict_proba(
                X.iloc[rows]
            )[:, 1]

    # 周末只接收达到模拟延迟的历史标签。
    mature_week = week - LABEL_DELAY
    mature_rows = week_slices.get(mature_week)
    # 预测可提前缓存，标签到期后才计算损失。
    prob = pending_validation.pop(mature_week, None)
    if prob is None:
        prob = predictions["drift"].get(mature_week)
    if prob is not None:
        actual = y[mature_rows]
        drift_history[mature_week] = (
            len(actual), int(actual.sum()), actual.copy(), prob.copy()
        )

    score = monitor_score(drift_history, mature_week)
    warning = bool(np.isfinite(score) and score < threshold)
    update_flags = {
        "fixed": False,
        "periodic": week in scheduled_updates,
        "periodic_8": (
            (week - test_start + 1) % 8 == 0
            and week <= can_update_through
        ),
        "drift": (
            warning
            and week - last_drift_update >= RETRAIN_EVERY
            and week <= can_update_through
        ),
    }

    # 如果两个策略同周更新，它们使用同一批数据和同一组模型参数。
    if any(update_flags.values()):
        train_mask = (
            (week_values > mature_week - TRAIN_WINDOW)
            & (week_values <= mature_week)
        )
        updated_model, seconds = fit(train_mask)
        for strategy in STRATEGIES:
            if update_flags[strategy]:
                models[strategy] = updated_model
                versions[strategy] += 1
                fit_seconds[strategy] += seconds
        if update_flags["drift"]:
            last_drift_update = week

    for strategy in STRATEGIES:
        metrics = evaluate(y[rows], predictions[strategy][week]) if rows is not None else {}
        weekly_rows.append({
            "week": week,
            "strategy": strategy,
            "model_version_used": versions_used[strategy],
            "latest_mature_application_week": mature_week,
            "monitor_auc": score,
            "alarm_threshold": threshold,
            "drift_warning": warning,
            "retrained_after_prediction": update_flags[strategy],
            **metrics,
        })

OUT.mkdir(parents=True, exist_ok=True)
weekly = pd.DataFrame(weekly_rows)

summary_rows = []
calibration_rows = []
for strategy in STRATEGIES:
    actual = np.concatenate([y[week_slices[int(w)]] for w in test_weeks])
    prob = np.concatenate([predictions[strategy][int(w)] for w in test_weeks])
    summary_rows.append({
        "strategy": strategy,
        **evaluate(actual, prob),
        "retrain_count": versions[strategy],
        "initial_fit_seconds": initial_seconds,
        "retrain_seconds": fit_seconds[strategy],
    })
    calibration = pd.DataFrame({"actual": actual, "probability": prob})
    calibration["risk_band"] = pd.cut(
        calibration["probability"],
        bins=[0, .01, .02, .05, .10, .20, .50, 1],
        include_lowest=True,
    )
    grouped = calibration.groupby("risk_band", observed=True)
    bins = grouped.agg(
        applications=("actual", "size"),
        observed_rate=("actual", "mean"),
        mean_predicted_risk=("probability", "mean"),
    ).reset_index()
    bins.insert(0, "strategy", strategy)
    calibration_rows.append(bins)

# 事件表用相同的申请周比较三种策略。连续报警只记首次预警。
drift_rows = weekly.loc[weekly["strategy"] == "drift"].copy()
onset = drift_rows["drift_warning"] & ~drift_rows["drift_warning"].shift(
    fill_value=False
)
events = [("warning_onset", w) for w in drift_rows.loc[onset, "week"]]
events += [
    ("drift_update", w)
    for w in drift_rows.loc[drift_rows["retrained_after_prediction"], "week"]
]

event_rows = []
for event_type, event_week in sorted(events, key=lambda event: event[1]):
    for period, candidate_weeks in (
        ("before", range(event_week - EVENT_WINDOW + 1, event_week + 1)),
        ("after", range(event_week + 1, event_week + EVENT_WINDOW + 1)),
    ):
        selected = [w for w in candidate_weeks if w in predictions["fixed"]]
        for strategy in STRATEGIES:
            metrics = {}
            if len(selected) == EVENT_WINDOW:
                actual = np.concatenate([y[week_slices[w]] for w in selected])
                prob = np.concatenate([predictions[strategy][w] for w in selected])
                metrics = evaluate(actual, prob)
            event_rows.append({
                "event_type": event_type,
                "event_week": event_week,
                "period": period,
                "strategy": strategy,
                "observed_weeks": len(selected),
                **metrics,
            })

summary = pd.DataFrame(summary_rows)
event_columns = [
    "event_type", "event_week", "period", "strategy", "observed_weeks",
    "applications", "defaults", "default_rate", "mean_predicted_risk",
    "calibration_gap", "roc_auc", "average_precision", "brier",
]
tables = {
    "02_weekly_timeline.csv": weekly,
    "02_strategy_summary.csv": summary,
    "02_calibration_bins.csv": pd.concat(calibration_rows, ignore_index=True),
    "02_event_comparison.csv": pd.DataFrame(event_rows, columns=event_columns),
}
for filename, table in tables.items():
    table.to_csv(OUT / filename, index=False, encoding="utf-8-sig")

print("\n四种策略在相同测试申请上的比较")
print(summary.round(6).to_string(index=False))
print(f"\n预警事件数={int(onset.sum())}，结果目录={OUT}")
