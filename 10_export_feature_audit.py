from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


root = Path(__file__).resolve().parents[1]
raw = root / "data" / "raw"
train = raw / "parquet_files" / "train"
schemas = [
    pq.read_schema(train / "train_static_0_0.parquet"),
    pq.read_schema(train / "train_static_0_1.parquet"),
]
excluded = {"case_id", "date_decision", "WEEK_NUM", "target", "MONTH"}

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
    raise SystemExit(
        f"按原筛选规则得到 {len(features)} 个字段，预期 134 个。"
        "请先核对实验脚本中的特征筛选规则。"
    )

definitions = pd.read_csv(raw / "feature_definitions.csv")
definitions.columns = definitions.columns.str.strip().str.lower()
required = {"variable", "description"}
if not required.issubset(definitions.columns):
    raise SystemExit(
        f"字段说明表的列名为 {definitions.columns.tolist()}，"
        "请核对字段名列和说明列。"
    )

definitions["variable"] = definitions["variable"].astype("string").str.strip()
descriptions = (
    definitions.dropna(subset=["variable", "description"])
    .groupby("variable")["description"]
    .agg(lambda values: " | ".join(dict.fromkeys(values.astype(str))))
)
audit = pd.DataFrame({"feature": features})
audit["description"] = audit["feature"].map(descriptions).fillna("")
audit["decision"] = "待核实"
audit["evidence"] = ""

output = root / "outputs" / "tables" / "10_feature_availability_audit.csv"
output.parent.mkdir(parents=True, exist_ok=True)
audit.to_csv(output, index=False, encoding="utf-8-sig")

print(f"审查字段：{len(audit)} 个")
print(f"缺少字段说明：{audit['description'].eq('').sum()} 个")
print(f"已生成：{output}")
