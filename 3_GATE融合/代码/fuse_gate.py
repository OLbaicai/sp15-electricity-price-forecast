# -*- coding: utf-8 -*-
"""【分量 3/3】GATE = 把 CAT37 与 Ridge 用低价门控合起来（主方案最终输出）。

规则（赛前冻结, 不得调整）：
    pred = Ridge                     if Ridge < 10
         = 0.5 × CAT37 + 0.5 × Ridge  otherwise

机制：CAT37(CatBoost) 在负价时段系统性高估, Ridge(线性) 能外推到负价区；
      低价时段把定价权交给 Ridge，其余时段二者等权互补。

依赖：先运行 1_CAT37 与 2_岭回归 的脚本，产出各自的逐日预测 CSV。

运行（在本脚本所在目录）：

    python fuse_gate.py

产物：  ../3_GATE融合/输出/GATE_逐日预测.csv
列：    date, hour, CAT37, Ridge, GATE, gate_triggered
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
COMMON = ROOT / "公共数据"
OUT = HERE.parent / "输出"
OUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads((COMMON / "特征清单.json").read_text(encoding="utf-8"))
THRESHOLD = manifest["门控阈值"]

cat37 = pd.read_csv(ROOT / "1_CAT37" / "输出" / "CAT37_逐日预测.csv", encoding="utf-8-sig")
ridge = pd.read_csv(ROOT / "2_岭回归" / "输出" / "Ridge_逐日预测.csv", encoding="utf-8-sig")
merged = cat37.merge(ridge, on=["date", "hour"], validate="one_to_one")
assert len(merged) == 14 * 24, f"分量预测行数异常: {len(merged)}"

v37 = merged["CAT37"].to_numpy(float)
vr = merged["Ridge"].to_numpy(float)
triggered = vr < THRESHOLD
gate = np.where(triggered, vr, 0.5 * v37 + 0.5 * vr)
assert np.isfinite(gate).all()

merged["GATE"] = gate
merged["gate_triggered"] = triggered.astype(int)
merged = merged[["date", "hour", "CAT37", "Ridge", "GATE", "gate_triggered"]]
merged.to_csv(OUT / "GATE_逐日预测.csv", index=False, encoding="utf-8-sig")
print(f"GATE 融合完成：{merged.date.nunique()} 天 × 24 小时 = {len(merged)} 行")
print(f"门控触发 {int(triggered.sum())}/{len(merged)} 小时")
print(f"输出：{OUT / 'GATE_逐日预测.csv'}")
