# -*- coding: utf-8 -*-
"""【一键复现 + 逐位校验】串联三个分量, 并与标准答案对拍。

运行（在本脚本所在目录）：

    python 一键复现并校验.py

流程：
    1. 环境版本核对
    2. 依次运行 CAT37 / Ridge / GATE 三段（直接 import 函数, 不重复造轮子）
    3. 把 GATE 输出与 公共数据/标准答案/ 逐字节对拍（逐位差 < 1e-8 即 PASS）
    4. 打印 14 天逐日最大误差与总结论

判定：历史日的预测是特定抓数时点产物；本校验用"冻结训练池 + 冻结目标输入"离线重训，
      验证的是「同一批输入 + 同一套代码 + 同一版本 → 必然同输出」。
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
COMMON = ROOT / "公共数据"

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def main():
    print("=" * 68)
    print("GATE 主方案 — 一键复现并校验")
    print("=" * 68)

    # 1) 环境版本
    print("\n[1/3] 环境版本核对")
    import sklearn, catboost, scipy
    versions = {"python": sys.version.split()[0], "numpy": np.__version__,
                "pandas": pd.__version__, "sklearn": sklearn.__version__,
                "catboost": catboost.__version__, "scipy": scipy.__version__}
    expect = json.loads((ROOT / "环境版本锁定.json").read_text(encoding="utf-8"))
    for k, v in versions.items():
        print(f"    {k:10s}= {v}")
    for k, want in expect.items():
        check(f"版本一致 {k}", versions.get(k) == want,
              f"本机={versions.get(k)} 要求={want}")

    # 2) 依次运行三段
    print("\n[2/3] 依次运行三个分量脚本")
    scripts = [ROOT / "1_CAT37" / "代码" / "predict_cat37.py",
               ROOT / "2_岭回归" / "代码" / "predict_ridge.py",
               ROOT / "3_GATE融合" / "代码" / "fuse_gate.py"]
    for script in scripts:
        print(f"  -> 运行 {script.parent.parent.name}/{script.name}")
        r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        if r.returncode != 0:
            check(f"运行 {script.name}", False, (r.stderr or r.stdout).strip()[-300:])
        else:
            check(f"运行 {script.name}", True, r.stdout.strip().splitlines()[-1][:60])
    if FAILS:
        print("\n分量脚本运行失败，终止校验。")
        return 1

    # 3) 对拍标准答案
    print("\n[3/3] 与标准答案逐位对拍")
    got = pd.read_csv(HERE.parent / "输出" / "GATE_逐日预测.csv", encoding="utf-8-sig")
    ans_dir = COMMON / "标准答案"
    max_diffs = []
    for csv in sorted(ans_dir.glob("*.csv")):
        day = csv.stem
        ans = pd.read_csv(csv, encoding="utf-8-sig")
        sub = got[got.date == day].reset_index(drop=True)
        assert len(sub) == 24 and len(ans) == 24, f"{day} 行数异常"
        d = {}
        for col in ["CAT37", "Ridge", "GATE"]:
            d[col] = float(np.abs(sub[col].to_numpy() - ans[col].to_numpy()).max())
        g = np.array_equal(sub["gate_triggered"].to_numpy(), ans["gate_triggered"].to_numpy())
        d["门控标志"] = 0 if g else 1
        md = max(v for k, v in d.items() if k != "门控标志")
        max_diffs.append(md)
        check(f"{day}", md < 1e-8 and g,
              f"max|Δ|={md:.2e} 门控={'一致' if g else '不一致'}")
    top = max(max_diffs)
    check("全部 14 天逐位一致", top < 1e-8, f"全局最大 |Δ|={top:.2e}")

    print("\n" + "=" * 68)
    if FAILS:
        print(f"结论：复现不一致 ❌  共 {len(FAILS)} 项 FAIL")
        print("排查：版本 → 输入文件是否被改动 → thread_count/seed 是否被改。")
        return 1
    print("结论：完美复现 ✅")
    print("  · 三个分量齐全, GATE 输出与标准答案逐位一致")
    print("  · 同输入 + 同代码 + 同版本 → 必然同输出（算法无随机性）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
