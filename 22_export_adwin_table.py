from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT / "outputs/tables/adwin_comparison"
    / "20261127T062856_849676Z"
    / "strategy_summary.csv"
)
OUT = SOURCE.parent / "publication_tables"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SOURCE)

required = {
    "scenario", "seed", "label_delay", "period", "strategy",
    "roc_auc", "average_precision", "brier", "retrain_count",
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"缺少列：{sorted(missing)}")

df = df[
    df["period"].eq("full_test")
    & df["label_delay"].eq(8)
].copy()

scenarios = [
    ("observed", "Observed-label replay"),
    ("semi_conditional", "Conditional drift"),
    ("semi_null", "No imposed mechanism change"),
]
strategies = [
    ("fixed", "Fixed model"),
    ("periodic_4", "Retraining every four weeks"),
    ("periodic_8", "Retraining every eight weeks"),
    ("brier_trigger", "Brier-triggered retraining"),
    ("auc_trigger", "AUC-triggered retraining"),
    ("adwin_trigger", "ADWIN-triggered retraining"),
]
metrics = ["roc_auc", "average_precision", "brier", "retrain_count"]

if df.duplicated(["scenario", "seed", "strategy"]).any():
    raise ValueError("存在重复的场景、种子、策略结果。")

formatted_rows = []
numeric_rows = []

for scenario, scenario_label in scenarios:
    expected_seeds = (
        {42} if scenario == "observed" else set(range(42, 62))
    )

    for strategy, strategy_label in strategies:
        part = df[
            df["scenario"].eq(scenario)
            & df["strategy"].eq(strategy)
        ].sort_values("seed")

        if set(part["seed"]) != expected_seeds:
            raise ValueError(
                f"{scenario}/{strategy}种子不完整："
                f"{part['seed'].tolist()}"
            )

        if not np.isfinite(part[metrics].to_numpy()).all():
            raise ValueError(f"{scenario}/{strategy}存在无效指标。")

        row = {
            "Scenario": scenario_label,
            "Strategy": strategy_label,
        }
        numeric = {
            "scenario": scenario,
            "strategy": strategy,
            "n_seeds": len(part),
        }

        for metric, column in [
            ("roc_auc", "ROC-AUC ↑"),
            ("average_precision", "AP ↑"),
            ("brier", "Brier score ↓"),
            ("retrain_count", "Retraining count"),
        ]:
            mean = part[metric].mean()
            sd = (
                part[metric].std(ddof=1)
                if len(part) > 1 else np.nan
            )
            digits = 2 if metric == "retrain_count" else 6

            row[column] = (
                f"{mean:.{digits}f} ± {sd:.{digits}f}"
                if len(part) > 1
                else f"{mean:.{digits}f}"
            )
            numeric[f"{metric}_mean"] = mean
            numeric[f"{metric}_sample_sd"] = sd

        formatted_rows.append(row)
        numeric_rows.append(numeric)

table = pd.DataFrame(formatted_rows)
table.to_csv(
    OUT / "adwin_comparison_formatted.csv",
    index=False, encoding="utf-8-sig",
)
pd.DataFrame(numeric_rows).to_csv(
    OUT / "adwin_comparison_numeric.csv",
    index=False, encoding="utf-8-sig",
)

title = (
    "Table X. Performance of six updating strategies "
    "across three evaluation scenarios."
)
footnote = (
    "Observed-label replay results are from one chronological test "
    "sequence and are reported without a between-seed standard deviation. "
    "Semi-synthetic results are means ± sample standard deviations "
    "across 20 label-generation seeds. Within each scenario and seed, "
    "all strategies were evaluated on identical test applications and "
    "labels. Metrics were calculated by pooling all test applications "
    "within each run. All settings used an eight-week label delay, "
    "a 16-week training window, and a four-week monitoring window. "
    "ADWIN parameters were selected using validation data and then "
    "held fixed during testing. Retraining counts cover the full "
    "test period. AP denotes average precision."
)

lines = [
    title, "",
    "| " + " | ".join(table.columns) + " |",
    "| " + " | ".join(["---"] * len(table.columns)) + " |",
]
for values in table.itertuples(index=False, name=None):
    lines.append("| " + " | ".join(map(str, values)) + " |")
lines.extend(["", footnote, ""])

markdown = "\n".join(lines)
(OUT / "adwin_comparison_table.md").write_text(
    markdown, encoding="utf-8"
)

print(markdown)
print(f"\n表格目录：{OUT}")
