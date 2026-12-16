# -*- coding: utf-8 -*-
"""【分量 2/3】Ridge = 岭回归低价专家模型（StandardScaler + Ridge, alpha=10）。

完全自包含：只读 ../公共数据/ 下的冻结数据，不依赖原项目任何代码。
对全部 14 个比赛日, 用同一冻结训练池训练一次 Ridge, 逐日预测 24 小时电价。
Ridge 能外推到低价/负价区, 是 GATE 门控在低价时段选用的分支。

运行（在本脚本所在目录）：

    python predict_ridge.py

产物：  ../2_岭回归/输出/Ridge_逐日预测.csv
列：    date, hour, Ridge

模型与参数（冻结, 不得调整）：
    make_pipeline(StandardScaler(), Ridge(alpha=10.0))
确定性求解, 同输入必同输出。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent.parent / "公共数据"
OUT = HERE.parent / "输出"
OUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads((COMMON / "特征清单.json").read_text(encoding="utf-8"))
FEATURES = manifest["Ridge_特征_32列"]
ALPHA = manifest["Ridge参数"]["alpha"]

# 1) 冻结训练池
pool = pd.read_csv(COMMON / "训练池_3720行.csv", encoding="utf-8-sig")
assert len(pool) == 3720 and "label" in pool.columns
X_train, y_train = pool[FEATURES], pool["label"]

# 2) 训练一次（14 天共用同一模型）
model = make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))
model.fit(X_train, y_train)

# 3) 逐日预测
rows = []
for csv in sorted((COMMON / "目标日输入").glob("*.csv")):
    day = csv.stem
    today = pd.read_csv(csv, encoding="utf-8-sig")
    assert set(FEATURES).issubset(today.columns), f"{day} 缺少 Ridge 特征"
    pred = model.predict(today[FEATURES])
    assert np.isfinite(pred).all()
    for hour, value in zip(range(1, 25), pred):
        rows.append({"date": day, "hour": hour, "Ridge": value})

result = pd.DataFrame(rows)
result.to_csv(OUT / "Ridge_逐日预测.csv", index=False, encoding="utf-8-sig")
print(f"Ridge 完成：{result.date.nunique()} 天 × 24 小时 = {len(result)} 行")
print(f"输出：{OUT / 'Ridge_逐日预测.csv'}")
