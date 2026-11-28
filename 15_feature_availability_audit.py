#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


AVAILABLE = "明确可用"
UNAVAILABLE = "明确不可用"
UNKNOWN = "无法核实"

REVIEW_COLUMNS = [
    "time_range",
    "decision",
    "evidence",
    "evidence_source",
    "reviewer",
    "reviewed_at",
]

# 这些规则仅生成阅读提示，不参与最终判定或白名单选择。
HINTS = [
    (
        r"previous|historical|last \d+|past \d+|history",
        "历史信息：核实历史窗口是否截止于申请决策时点",
    ),
    (
        r"repay|instalment|installment|paid|payment|dpd|overdue|default",
        "还款或违约信息：核实属于既往贷款还是本笔贷款决策后信息",
    ),
    (
        r"next month|future|collection|write.off|writeoff",
        "核实时间含义：未来计划值不必然是未来实际观测值",
    ),
]


def discover_features(root):
    folder = root / "data/raw/parquet_files/train"
    paths = [
        folder / "train_static_0_0.parquet",
        folder / "train_static_0_1.parquet",
    ]

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    schemas = [pq.read_schema(path) for path in paths]
    excluded = {"case_id", "date_decision", "WEEK_NUM", "target", "MONTH"}

    # 与11_revised_experiments.py保持相同筛选规则。
    features = [
        field.name
        for field in schemas[0]
        if field.name in schemas[1].names
        and field.name not in excluded
        and all(
            pa.types.is_integer(schema.field(field.name).type)
            or pa.types.is_floating(schema.field(field.name).type)
            or pa.types.is_boolean(schema.field(field.name).type)
            for schema in schemas
        )
    ]

    if len(features) != 134:
        raise ValueError(
            f"筛选出{len(features)}个特征，预期134个。"
            "请先核对主实验特征筛选规则，不能继续使用旧清单。"
        )

    return features


def load_definitions(root):
    path = root / "data/raw/feature_definitions.csv"
    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip().str.lower()

    if not {"variable", "description"}.issubset(df.columns):
        raise ValueError(
            f"数据字典需要Variable和Description两列，实际为{list(df.columns)}"
        )

    df["variable"] = df["variable"].str.strip()
    return (
        df.groupby("variable")["description"]
        .agg(lambda values: " | ".join(dict.fromkeys(values)))
        .to_dict()
    )


def review_hint(description):
    matches = [
        message
        for pattern, message in HINTS
        if re.search(pattern, description, flags=re.I)
    ]
    return "；".join(matches) or "核实定义、来源和申请时点可得性"


def read_and_validate(path, features):
    audit = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"feature", "description", *REVIEW_COLUMNS}
    missing = required - set(audit.columns)

    if missing:
        raise ValueError(f"审计表缺少列：{sorted(missing)}")

    for column in audit.columns:
        audit[column] = audit[column].str.strip()

    if audit["feature"].duplicated().any():
        raise ValueError("审计表存在重复特征。")

    expected = set(features)
    actual = set(audit["feature"])

    if expected != actual:
        raise ValueError(
            f"审计表与主实验特征不一致。\n"
            f"缺少：{sorted(expected - actual)}\n"
            f"多出：{sorted(actual - expected)}"
        )

    allowed = {AVAILABLE, UNAVAILABLE, UNKNOWN}
    invalid = ~audit["decision"].isin(allowed)

    if invalid.any():
        raise ValueError(
            "decision只能填写：明确可用、明确不可用、无法核实。\n"
            + audit.loc[invalid, ["feature", "decision"]].to_string(index=False)
        )

    # 恢复主实验特征顺序。
    return audit.set_index("feature").loc[features].reset_index()


def initialize(root, audit_path, features):
    if audit_path.exists():
        audit = read_and_validate(audit_path, features)
        print(f"审计表已存在，已校验，未覆盖：{audit_path}")
    else:
        definitions = load_definitions(root)

        audit = pd.DataFrame({
            "feature": features,
            "description": [definitions.get(f, "") for f in features],
        })

        audit["review_hint"] = audit["description"].map(review_hint)

        for column in REVIEW_COLUMNS:
            audit[column] = ""

        audit["decision"] = UNKNOWN
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
        print(f"已创建：{audit_path}")

    print("\n当前分类：")
    print(audit["decision"].value_counts().to_string())
    print(f"\n缺少字段定义：{audit['description'].eq('').sum()}个")
    print("\n请填写time_range及证据；review_hint只是提示，不是审计结论。")


def finalize(root, audit_path, features):
    if not audit_path.is_file():
        raise FileNotFoundError("请先执行init生成审计表。")

    audit = read_and_validate(audit_path, features)
    confirmed = audit["decision"].isin([AVAILABLE, UNAVAILABLE])

    # 对明确结论要求提供可追溯依据。
    required_evidence = [
        "time_range",
        "evidence",
        "evidence_source",
        "reviewer",
        "reviewed_at",
    ]

    issues = []
    for _, row in audit.loc[confirmed].iterrows():
        empty = [column for column in required_evidence if not row[column]]
        if empty:
            issues.append(f"{row['feature']}：缺少{', '.join(empty)}")

    if issues:
        raise ValueError(
            "以下明确结论缺少审计依据，未导出白名单：\n"
            + "\n".join(issues)
        )

    safe = audit.loc[audit["decision"].eq(AVAILABLE), "feature"].tolist()
    excluded = audit.loc[audit["decision"].eq(UNAVAILABLE), "feature"].tolist()
    unknown = audit.loc[audit["decision"].eq(UNKNOWN), "feature"].tolist()

    if not safe:
        raise ValueError(
            "尚无有依据的“明确可用”特征，未生成保守白名单。"
            "不能把无法核实字段自动当作安全特征。"
        )

    # 每次导出使用独立目录，保留之前版本。
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = root / "outputs/feature_audit" / stamp
    output.mkdir(parents=True, exist_ok=False)

    audit.to_csv(output / "feature_audit.csv", index=False, encoding="utf-8-sig")

    groups = {
        "conservative_features": safe,
        "unavailable_features": excluded,
        "unverified_features": unknown,
    }

    for name, names in groups.items():
        (output / f"{name}.txt").write_text(
            "\n".join(names) + ("\n" if names else ""),
            encoding="utf-8",
        )

    summary = {
        "created_at_utc": stamp,
        "source_audit": str(audit_path),
        "source_audit_sha256": hashlib.sha256(
            audit_path.read_bytes()
        ).hexdigest(),
        "original_feature_count": len(features),
        "available_count": len(safe),
        "unavailable_count": len(excluded),
        "unverified_count": len(unknown),
        "conservative_features": safe,
        "unavailable_features": excluded,
        "unverified_features": unknown,
        "note": (
            "Classification reflects documented reviewer decisions. "
            "Nonempty evidence is checked, but its factual validity "
            "still requires substantive review."
        ),
    }

    (output / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n原特征数：{len(features)}")
    print(f"明确可用：{len(safe)}")
    print(f"明确不可用：{len(excluded)}")
    print(f"无法核实：{len(unknown)}")
    print(f"\n导出目录：{output}")
    print(f"保守白名单：{output / 'conservative_features.txt'}")
    print("\n尚未重跑模型；原实验脚本不会自动读取此白名单。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["init", "finalize"])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    audit_path = (
        args.audit.resolve()
        if args.audit
        else root / "outputs/tables/15_feature_availability_review.csv"
    )

    features = discover_features(root)

    if args.action == "init":
        initialize(root, audit_path, features)
    else:
        finalize(root, audit_path, features)


if __name__ == "__main__":
    main()
