# LNP 器官选择性递送预测工具（`A1_RW` model package）

版本：`a1rw-tool-20261209`　对齐 Part 2–6 冻结主线（2026-12-09）

## 1. 这是什么

给定**可电离脂质（ionizable lipid）的 SMILES**，在固定标准四组分配方条件下，输出：

- 体内肝脏表达、脾–肝选择性、脾脏表达（`A1_RW`，130 维）
- 体外 RAW264.7 巨噬细胞转染（`A1_RW`，93 维）
- 化学适用域判定、多目标靶向分 `TS`、风险厌恶分 `TS_LCB`
- 肝脏 `GPR-Matérn` 后验不确定度（用于 `TS_LCB`）

本工具对应论文 Part 6 的可部署预测入口；模型与 Part 2/4 分终点最优架构及 Part 3 校准半宽一致。

| 终点 | 模型 | 维度 | 95% 经验半宽 |
|---|---|---|---|
| 肝脏 | GPR-Matérn | 130 | ±1.1526 z |
| 脾–肝选择性 | ExtraTrees | 130 | ±1.2193 z |
| 脾脏 | Convex Stacking | 130 | ±1.4645 z |
| RAW264.7 | GPR-Matérn | 93 | ±1.7086 z |

## 2. 怎么用

```bash
# 单条或多条 SMILES
python3 predictor.py --smiles "CCCC..." "CC(=O)O..."

# 批量（CSV 需含 smiles 列）
python3 predictor.py --examples examples.csv --out predictions.csv

# 交付包内往返核对（10 条 Golden Cases）
python3 verify_golden.py

# Streamlit 在线演示（论文展示页）
cd ../app && streamlit run streamlit_app.py
```

依赖见 `requirements.txt`（Python ≥ 3.10；RDKit、scikit-learn、numpy、pandas、joblib）。演示页额外依赖见 `../app/requirements.txt`。

## 3. 输入与输出

**输入**：一条或多条可电离脂质 SMILES。  
配方条件在推理时固定为：

- 摩尔比 ionizable / helper / cholesterol / PEG = `0.500 / 0.100 / 0.385 / 0.015`
- N/P = 6  

（当前生产模型是纯结构 `A1_RW`：可变自由度是可电离脂质结构；辅脂/胆固醇/PEG 身份与工艺在训练协议中不作为自由设计变量。）

**主要输出列**：

| 列 | 含义 |
|---|---|
| `smiles`, `inchikey` | 输入结构 |
| `descriptor_source` | `frozen_lookup`（库内查表）或 `computed_now`（现算） |
| `n_tert`, `rho` | 叔胺数与纯结构电荷密度 |
| `domain_status`, `domain_reason` | 适用域判定 |
| `pred_liver` / `pred_selectivity` / `pred_spleen` / `pred_raw264` | 预测 z 分数 |
| `interval95_*` | Part 3 经验 95% 区间 |
| `TS` | `sel + spleen − max(liver, 0)` |
| `liver_gpr_std`, `liver_gpr_std_ratio` | 肝脏 GPR 后验标准差及其相对先验上界之比 |
| `TS_LCB` | `sel + spleen − max(liver + liver_gpr_std, 0)` |
| `delta_spleen_minus_liver` | 脾−肝差值 |

## 4. 适用域与区间口径

- **适用域**：`n_tert > 0` 且 `rho ∈ [0.000656, 0.003322]`；否则标记域外，预测仅作探索。
- **经验区间**：`pred ±` Part 3 半宽（上表）。
- **GPR 不确定度**：`liver_gpr_std` 为模型原生后验标准差，供风险厌恶排序 `TS_LCB` 使用。

## 5. 描述符路径

- 特征工程与 Part 2/5 对齐：冻结描述符、`ρ`、密度比块 `R`、WL 计数 + 训练期 TruncatedSVD。
- 库内 InChIKey 命中 `config/frozen_descriptors.csv` → 查表，与训练逐位一致。
- 新结构 → 当前 RDKit 现算；跨版本漂移核查见 `config/descriptor_drift_*.csv`。

## 6. 文件

| 路径 | 说明 |
|---|---|
| `predictor.py` | 统一预测入口 |
| `verify_golden.py` / `examples.csv` / `golden_expected.csv` | 10 条基准往返核对 |
| `models/*_a1rw.joblib` | 四终点生产模型 |
| `config/reference_settings.json` | 版本、半宽、特征列、适用域与评分定义 |
| `config/frozen_descriptors.csv` | 库内冻结描述符 |
| `config/feature_order.json` | 特征顺序真源 |
| `_archive_legacy_f6t/` | 旧版 RF×F6t 权重归档（不参与推理） |
