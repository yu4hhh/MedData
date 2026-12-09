# 数据工程与交付说明（Track B 指南 & 建模组接入文档）

本说明文档面向 **数据组队友（Track A）** 和 **建模组同学**，说明非结构化中文医疗文本（`diagnosis.csv`、`ultrasound.csv`）的处理流程、可复现运行命令、防泄露验证机制，以及最终合表交付方式。

---

## 1. 环境与一键复现

所有代码均基于根目录锁定的 Python 3.11 虚拟环境（依赖见 [requirements.txt](../requirements.txt)），全局随机种子统一固定为 `RANDOM_SEED = 42`（[src/config.py](../src/config.py)）。

```bash
# 1. 运行 Track B 全流程（解析 -> 生成 d=0..5 动态文本特征表 -> 质控抽检 -> 输出 3 张 EDA 图）
.venv/bin/python -m src.nlp.run_track_b --landmarks 0 1 2 3 4 5

# 2. 运行 Track B 独立防泄露与数据完整性自检
.venv/bin/python -m src.merge_and_verify --self-test --landmarks 0 1 2 3 4 5
```

> 如需调整 Landmark 列表（例如只用 `0 1 2 3` 或扩展到 `6`），只需修改 `--landmarks` 参数即可，全流程自动适配。

---

## 2. Track B 当前已交付的中间产物

全部保存在 `outputs/intermediate/` 与 `outputs/figures_tables/`：

| 文件路径 | 规格 | 用途 |
| :--- | :--- | :--- |
| `outputs/intermediate/diagnosis_structured.parquet` | 5,000 × 35 | 每位患儿 1 行，含 34 维 `dx_*` 静态基线文本特征 |
| `outputs/intermediate/ultrasound_parsed_reports.parquet` | 6,605 × 12 | 每份超声报告 1 行，含解析后的部位、淋巴结状态/长短径/S:L 比、脾大状态 |
| `outputs/intermediate/features_text_d{0..5}.parquet` | 每个 Landmark 1 张表（75 维特征） | 按 `(stay_id, landmark_day)` 严格对齐的 `dx_*`（34 列）+ `us_*`（41 列）特征 |
| `outputs/intermediate/features_text_all_landmarks.parquet` | 24,345 × 77 | $d \in \{0..5\}$ 纵向堆叠长表（便于 Pooled Landmark / Supermodel 建模） |
| `outputs/intermediate/landmark_corpus_d{0..5}.parquet` | 每个 Landmark 1 张表 | 严格截断至 `report_day <= d` 的合并中文语料，供折内防泄露 TF-IDF+SVD 使用 |
| `outputs/intermediate/qc_manual_audit_diagnosis_100.csv` | 100 行 | 按初诊模板与未明确标志分层抽样的人工核对表（UTF-8-SIG，Excel 可直接打开） |
| `outputs/intermediate/qc_manual_audit_ultrasound_100.csv` | 100 行 | 按部位与报告模板分层抽样的人工核对表 |
| `outputs/figures_tables/text_qc_summary.json` | JSON | 自动化质控汇总指标（覆盖率、残余字符、动态覆盖率等） |
| `outputs/figures_tables/fig_text_symptom_prevalence.png` | PNG | 图 1：主诉 10 项症状流行率与标准化持续天数分布 |
| `outputs/figures_tables/fig_us_temporal_coverage.png` | PNG | 图 2：超声报告住院日到达分布与 Landmark 动态覆盖曲线（Day 0 → Day 5） |
| `outputs/figures_tables/fig_us_findings_summary.png` | PNG | 图 3：颈/腹超声阳性/阴性/未描述比例与结节长短径散点聚类 |

---

## 3. 给 Track A 队友：如何一键合表生成最终数据集

当 Track A 完成结构化检验特征后，只需将以下文件放入 `outputs/intermediate/`：
- `splits.csv`（或 `splits.parquet`）：包含 `stay_id`, `split` (`train`/`val`/`test`), `fold` (`0`..`4`)
- `features_lab_d{d}.parquet`：包含 `stay_id`（可选 `landmark_day`）+ `base_*` / `lab_*` / `obs_*`（可含 `y_*`）
- `labels_d{d}.parquet`（可选，若 `y_*` 单独存放）：包含 `stay_id` + `y_*`

然后执行一键合表与 6 项防泄露校验：

```bash
# 仅合并结构化文本特征（推荐作为主实验标准表）
.venv/bin/python -m src.merge_and_verify --landmarks 0 1 2 3 4 5

# 额外附加严格在 train 集上 fit 的 16 维 TF-IDF+SVD 文本表征（用于消融实验）
.venv/bin/python -m src.merge_and_verify --landmarks 0 1 2 3 4 5 --with-embeddings --svd-dims 16
```

校验通过后，最终数据集将输出到 `outputs/final/dataset_d{d}.parquet`，并生成 `outputs/final/merge_verification_report.json`。

---

## 4. 给建模组同学：加载示例与消融实验建议

### 4.1 快速加载并按模态切片

```python
import pandas as pd

# 加载 Landmark d=2 的数据（合表前可先读 outputs/intermediate/features_text_d2.parquet）
df = pd.read_parquet("outputs/final/dataset_d2.parquet")

dx_cols  = [c for c in df.columns if c.startswith("dx_")]   # 34 维主诉/初诊特征
us_cols  = [c for c in df.columns if c.startswith("us_")]   # 41 维动态超声特征
lab_cols = [c for c in df.columns if c.startswith("lab_")]  # 检验数值/斜率/年龄标准化
obs_cols = [c for c in df.columns if c.startswith("obs_")]  # 检验信息性观测特征
```

### 4.2 折内无泄露生成文本 Embedding（5-fold CV 推荐写法）

```python
from src.nlp.text_embeddings import ClinicalTextSVDTransformer

corpus_d2 = pd.read_parquet("outputs/intermediate/landmark_corpus_d2.parquet")
# 严格仅在当前折训练集上 fit，再 transform 验证/测试集
svd = ClinicalTextSVDTransformer(n_components=16, random_state=42)
emb_train = svd.fit_transform(train_corpus["combined_text"])
emb_val   = svd.transform(val_corpus["combined_text"])
```

### 4.3 面向报告与答辩的关键方法学发现（数据侧亮点）

1. **100% 结构化解析与单位统一**：全部 5,000 条入院文本和 6,605 条超声报告经残余字符检验确认 **0 字符漏解析**；主诉中 618 例（12.4%）含“小时”级急性症状，已统一换算为天。
2. **动态更新的必要性（Day 0 → Day 2 信息跃升）**：入院当天（Day 0）仅 **11.4%** 的在院患儿有超声报告，而第 1 天末跃升至 **54.6%**，第 2 天末达到 **78.0%**，第 5 天末达到 **89.9%**——这为“多 Landmark 动态风险更新”提供了最直观的多模态证据。
3. **规避永恒时间偏倚（Immortal Time Bias）**：全住院周期统计显示“0 次超声患儿”的 `sepsis` 发生率（6.07%）远高于“≥1 次超声患儿”（1.2%–1.7%），但这并非超声具有保护作用，而是因为 `sepsis` 发生中位时间为第 2 天（部分患儿在第 1 天即发生结局而终止随访，来不及接受第 1–2 天的超声）。本项目通过严格强制 `report_day <= d` 且 `followup_day > d`，在数据层彻底消除了该偏倚。
4. **结构化缺失区分**：腹部超声中脾脏“未描述”占比高达 **53.3%**，而在明确描述的报告中脾大检出率约 **80%**；将“未做检查”“报告未描述”“明确阴性”分离编码（显式 `*_reported` 标志 + `NaN`），可防止模型将未描述误判为正常。
