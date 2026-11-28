from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FULL = (
    ROOT / "outputs/tables/adwin_comparison"
    / "20261127T062856_849676Z"
)
SUBSET = (
    ROOT / "outputs/tables/feature_sensitivity"
    / "application_context_8_20261127T061710_443567Z"
)
OUT = SUBSET / "publication_tables"
OUT.mkdir(parents=True, exist_ok=True)

STRATEGIES = [
    ("fixed", "Fixed model"),
    ("periodic_4", "Retraining every four weeks"),
    ("periodic_8", "Retraining every eight weeks"),
    ("brier_trigger", "Brier-triggered retraining"),
    ("auc_trigger", "AUC-triggered retraining"),
]
METRICS = [
    "roc_auc", "average_precision", "brier", "retrain_count"
]


def load_summary(directory):
    df = pd.read_csv(directory / "strategy_summary.csv")

    for column, value in [
        ("scenario", "observed"),
        ("seed", 42),
        ("label_delay", 8),
    ]:
        if column not in df:
            raise ValueError(f"{directory}缺少列：{column}")
        df = df[df[column].eq(value)]

    if "period" in df.columns:
        df = df[df["period"].eq("full_test")]

    names = [name for name, _ in STRATEGIES]
    df = df[df["strategy"].isin(names)].copy()

    if (
        len(df) != 5
        or df["strategy"].duplicated().any()
        or set(df["strategy"]) != set(names)
    ):
        raise ValueError(f"{directory}：五种策略的结果不完整或重复。")

    if not np.isfinite(df[METRICS].to_numpy()).all():
        raise ValueError(f"{directory}：指标存在无效值。")

    return df.set_index("strategy").loc[names]


def load_weekly(directory):
    path = (
        directory / "observed_seed42_delay8"
        / "weekly_timeline.csv"
    )
    df = pd.read_csv(path)
    df = df[df["strategy"].eq("fixed")].copy()

    columns = ["week", "applications", "defaults"]
    if not set(columns).issubset(df.columns):
        raise ValueError(f"{path}缺少周度人数统计。")
    if df["week"].duplicated().any():
        raise ValueError(f"{path}固定策略周记录重复。")

    df = df[columns].sort_values("week").reset_index(drop=True)
    if set(df["week"]) != set(range(73, 92)):
        raise ValueError(f"{path}不是完整的73—91周。")
    return df


full = load_summary(FULL)
subset = load_summary(SUBSET)

# 核验两次实验的周范围、申请数及违约数。
a = load_weekly(FULL)
b = load_weekly(SUBSET)

if not np.array_equal(a.to_numpy(), b.to_numpy()):
    raise ValueError(
        "两次运行的周度申请数或违约数不同，不能直接合并对比。"
    )

applications = int(a["applications"].sum())
defaults = int(a["defaults"].sum())
print(
    f"周度核验通过：{applications:,}份申请，"
    f"{defaults:,}例违约，73—91周。"
)

# 若双方保留逐申请预测，则进一步核验申请ID及标签。
prediction_files = [
    directory / "observed_seed42_delay8" / "predictions.parquet"
    for directory in [FULL, SUBSET]
]
individual_checked = all(path.exists() for path in prediction_files)

if individual_checked:
    keys = ["case_id", "week", "target"]
    pa, pb = [
        pd.read_parquet(path, columns=keys)
        .sort_values(["week", "case_id"])
        .reset_index(drop=True)
        for path in prediction_files
    ]
    if pa.duplicated(["week", "case_id"]).any():
        raise ValueError("134特征预测文件存在重复申请。")
    if pb.duplicated(["week", "case_id"]).any():
        raise ValueError("8特征预测文件存在重复申请。")
    if not np.array_equal(pa.to_numpy(), pb.to_numpy()):
        raise ValueError("逐申请ID或标签不一致。")
    print("逐申请ID及标签核验通过。")
else:
    print(
        "部分逐申请预测文件未保留："
        "本次仅核验周度申请数和违约数，不能替代逐申请核验。"
    )

rows = []
differences = []

for strategy, label in STRATEGIES:
    for source, feature_label, count in [
        (full, "Full feature set", 134),
        (subset, "Application-context candidate subset", 8),
    ]:
        result = source.loc[strategy]
        row = {
            "Feature set": feature_label,
            "Features": count,
            "Strategy": label,
            "ROC-AUC ↑": f'{result["roc_auc"]:.6f}',
            "AP ↑": f'{result["average_precision"]:.6f}',
            "Brier score ↓": f'{result["brier"]:.6f}',
            "Retraining count": str(int(result["retrain_count"])),
        }
        if "alarm_week_count" in source.columns:
            row["Alarm weeks"] = str(
                int(result["alarm_week_count"])
            )
        rows.append(row)

    difference = {"strategy": strategy}
    for metric in METRICS:
        difference[f"{metric}_8_minus_134"] = (
            subset.loc[strategy, metric] - full.loc[strategy, metric]
        )
    differences.append(difference)

table = pd.DataFrame(rows)
table.to_csv(
    OUT / "feature_sensitivity_comparison.csv",
    index=False, encoding="utf-8-sig",
)
pd.DataFrame(differences).to_csv(
    OUT / "feature_sensitivity_differences.csv",
    index=False, encoding="utf-8-sig",
)

title = (
    "Table Sx. Sensitivity of observed-label replay results "
    "to restriction of the predictor set."
)
footnote = (
    f"Results cover application weeks 73–91 "
    f"({applications:,} applications; {defaults:,} defaults), "
    "using an eight-week label delay, a 16-week training window, "
    "and a four-week monitoring window. The eight-variable subset "
    "contains application-context candidate predictors and has not "
    "been independently certified as available at the decision time. "
    "Monitoring thresholds were calibrated separately for each "
    "feature set using validation data. Results are point estimates "
    "from one chronological observed-label replay. AP denotes "
    "average precision. Alarm weeks and model updates are distinct; "
    "an alarm need not produce an update."
)
if individual_checked:
    footnote += (
        " Test application identifiers and labels were verified "
        "to match between the two runs."
    )
else:
    footnote += (
        " Weekly application and default counts were verified "
        "to match; individual-level matching was not verified "
        "because prediction files were unavailable for one or both runs."
    )

lines = [
    title, "",
    "| " + " | ".join(table.columns) + " |",
    "| " + " | ".join(["---"] * len(table.columns)) + " |",
]
for values in table.itertuples(index=False, name=None):
    lines.append("| " + " | ".join(map(str, values)) + " |")
lines.extend(["", footnote, ""])

text = "\n".join(lines)
(OUT / "feature_sensitivity_table.md").write_text(
    text, encoding="utf-8"
)
print("\n" + text)
print(f"\n结果目录：{OUT}")
