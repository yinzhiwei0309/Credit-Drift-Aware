#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = ROOT / "scripts/11_revised_experiments.py"

# 根据字段业务含义预先选定，未使用测试标签或模型表现筛选。
# 这些字段仍缺少独立时点证明，不称为“已认证安全白名单”。
CANDIDATES = [
    "annuity_780A",
    "credamount_770A",
    "downpmt_116A",
    "homephncnt_628L",
    "inittransactionamount_650A",
    "isbidproductrequest_292L",
    "isdebitcard_729L",
    "maininc_215A",
]


def main():
    if not BASE_SCRIPT.is_file():
        raise FileNotFoundError(
            f"缺少原实验脚本：{BASE_SCRIPT}"
        )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output = (
        ROOT
        / "outputs/tables/feature_sensitivity"
        / f"application_context_8_{timestamp}"
    )

    if output.exists():
        raise FileExistsError(
            f"输出目录已存在，停止以免覆盖：{output}"
        )

    spec = importlib.util.spec_from_file_location(
        "credit_replay_subset",
        BASE_SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    original_loader = module.load_data

    def restricted_loader(project_root):
        data, X, original_features = original_loader(
            project_root
        )

        missing = set(CANDIDATES) - set(original_features)

        if missing:
            raise ValueError(
                f"候选字段不在原特征集中：{sorted(missing)}"
            )

        selected = [
            feature
            for feature in original_features
            if feature in CANDIDATES
        ]

        if len(selected) != 8:
            raise ValueError(
                f"实际选中{len(selected)}个字段，预期8个。"
            )

        print(
            f"\n特征限制：{len(original_features)} → {len(selected)}",
            flush=True,
        )
        print(
            "用途：申请信息候选子集敏感性分析；"
            "不是已认证无泄漏特征集。",
            flush=True,
        )

        for feature in selected:
            print(f"  {feature}", flush=True)

        return data, X.loc[:, selected].copy(), selected

    # 仅替换特征输入，沿用原脚本的时间回放和五种更新策略。
    module.load_data = restricted_loader

    sys.argv = [
        str(BASE_SCRIPT),
        "--root", str(ROOT),
        "--out", str(output),
        "--scenarios", "observed",
        "--delays", "8",
        "--train-window", "16",
        "--monitor-window", "4",
        "--validation-start", "50",
        "--test-start", "73",
        "--trees", "250",
        "--min-apps", "1000",
        "--min-defaults", "20",
        "--save-predictions",
    ]

    # 原脚本会使用当前特征集重新计算验证阈值。
    module.main()

    provenance = {
        "experiment": "application_context_feature_sensitivity",
        "availability_certified": False,
        "features": CANDIDATES,
        "scenario": "observed",
        "label_delay": 8,
        "training_window": 16,
        "monitoring_window": 4,
        "model_seed": 42,
        "validation_thresholds_recalibrated": True,
        "original_script_sha256": hashlib.sha256(
            BASE_SCRIPT.read_bytes()
        ).hexdigest(),
        "interpretation": (
            "输入信息限制敏感性分析。"
            "性能下降不能单独证明被排除字段存在泄漏。"
        ),
    }

    (output / "feature_subset_provenance.json").write_text(
        json.dumps(
            provenance,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (output / "candidate_features.txt").write_text(
        "\n".join(CANDIDATES) + "\n",
        encoding="utf-8",
    )

    print(f"\n实验完成，结果目录：{output}", flush=True)

    for path in sorted(output.glob("*summary*.csv")):
        print(f"汇总文件：{path}", flush=True)


if __name__ == "__main__":
    main()
