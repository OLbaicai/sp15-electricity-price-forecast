# -*- coding: utf-8 -*-
"""【分量 1/3】CAT37 = CatBoost 37 列电价预测模型。

完全自包含：只读 ../公共数据/ 下的冻结数据，不依赖原项目任何代码。
对全部 14 个比赛日, 用同一冻结训练池训练一次 CatBoost, 逐日预测 24 小时电价。

运行（在本脚本所在目录）：

    python predict_cat37.py

产物：  ../1_CAT37/输出/CAT37_逐日预测.csv
列：    date, hour, CAT37

模型与参数（冻结, 不得调整）：
    CatBoostRegressor(iterations=700, learning_rate=0.045, depth=6,
                      l2_leaf_reg=3, loss_function='RMSE',
                      random_seed=42, thread_count=1, verbose=False)
算法无随机性：seed=42 + thread_count=1, 同输入必同输出（已实测 maxdiff=0）。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent.parent / "公共数据"
OUT = HERE.parent / "输出"
OUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads((COMMON / "特征清单.json").read_text(encoding="utf-8"))
FEATURES = manifest["CAT37_特征_37列"]
PARAMS = manifest["CAT37参数"]

# 1) 冻结训练池
pool = pd.read_csv(COMMON / "训练池_3720行.csv", encoding="utf-8-sig")
assert len(pool) == 3720 and "label" in pool.columns
X_train, y_train = pool[FEATURES], pool["label"]

# 2) 训练一次（14 天共用同一模型）
model = CatBoostRegressor(**PARAMS, allow_writing_files=False)  # 不生成 catboost_info 日志目录
model.fit(X_train, y_train)

# 3) 逐日预测
rows = []
for csv in sorted((COMMON / "目标日输入").glob("*.csv")):
    day = csv.stem
    today = pd.read_csv(csv, encoding="utf-8-sig")
    assert list(today.columns) == FEATURES, f"{day} 特征列不符"
    pred = model.predict(today[FEATURES])
    assert np.isfinite(pred).all()
    for hour, value in zip(range(1, 25), pred):
        rows.append({"date": day, "hour": hour, "CAT37": value})

result = pd.DataFrame(rows)
result.to_csv(OUT / "CAT37_逐日预测.csv", index=False, encoding="utf-8-sig")
print(f"CAT37 完成：{result.date.nunique()} 天 × 24 小时 = {len(result)} 行")
print(f"输出：{OUT / 'CAT37_逐日预测.csv'}")
