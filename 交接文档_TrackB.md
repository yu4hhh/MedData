# Track B 交接文档（中文医疗文本工程 & 合表交付架构）

> **仓库地址**：`https://github.com/yu4hhh/MedData`  
> **交接人**：数据组 Track B 负责人  
> **接收人**：数据组 Track A 队友（`patient` / `outcome` / `lab`） & 建模组全体同学  
> **更新日期**：2026-12-09  
> **当前状态**：Track B 全链路开发、100% 解析覆盖校验、防泄露自检、200 条人工抽检集与 3 张汇报用 EDA 图均已完工并上传至 `main` 分支。

---

## 一、已完成交付物清单（开箱即用）

### 1. 代码模块（`src/`）

| 文件 | 功能说明 |
| :--- | :--- |
| `src/config.py` | 全局路径、随机种子（`RANDOM_SEED = 42`）、默认 Landmark 列表（`[0, 1, 2, 3, 4, 5]`）及列前缀契约 |
| `src/nlp/parse_diagnosis.py` | 解析 `diagnosis.csv`（5,000 行）→ **34 维 `dx_*` 静态基线特征**；所有“小时”单位已换算为天（`/24`） |
| `src/nlp/parse_ultrasound.py` | 解析 `ultrasound.csv`（6,605 行）→ 严格按 `report_day <= d` 聚合为 **41 维动态 `us_*` 特征** |
| `src/nlp/text_embeddings.py` | 字符 2–4 gram TF-IDF + TruncatedSVD（16 维 `emb_text_svd_*`），严格支持仅在训练集/折内 `fit` |
| `src/nlp/qc_audit.py` | 自动化残余字符核查、200 条分层随机人工抽检 CSV 导出、3 张高清 EDA 图生成 |
| `src/nlp/run_track_b.py` | Track B 一键复现入口脚本 |
| `src/merge_and_verify.py` | **Track A + Track B 一键合表 + 6 项防泄露与完整性校验脚本** |

### 2. 已生成的数据与质控文件（`outputs/`）

| 文件路径 | 规格 | 说明 |
| :--- | :--- | :--- |
| `outputs/intermediate/diagnosis_structured.parquet` | 5,000 × 35 | 每位患儿 1 行的基线主诉/初诊结构化表 |
| `outputs/intermediate/ultrasound_parsed_reports.parquet` | 6,605 × 12 | 每份超声报告 1 行的结构化解析表（含长短径、S/L 比、截面积、脾大） |
| `outputs/intermediate/features_text_d{0..5}.parquet` | 各 Landmark 1 表（**75 维特征**） | 含 `stay_id`, `landmark_day` + 34 个 `dx_*` + 41 个 `us_*` |
| `outputs/intermediate/features_text_all_landmarks.parquet` | 24,345 × 77 | $d \in \{0..5\}$ 纵向堆叠表（便于 Pooled Landmark 建模） |
| `outputs/intermediate/landmark_corpus_d{0..5}.parquet` | 各 Landmark 1 表 | 严格截断至 `report_day <= d` 的中文合并文本，供折内 Embedding 使用 |
| `outputs/intermediate/qc_manual_audit_diagnosis_100.csv` | 100 行 | 入院文本分层随机抽检表（可直接用 Excel 打开复核） |
| `outputs/intermediate/qc_manual_audit_ultrasound_100.csv` | 100 行 | 超声报告分层随机抽检表（可直接用 Excel 打开复核） |
| `outputs/intermediate/track_b_verification_report.json` | JSON | `merge_and_verify.py --self-test` 全量通过证明（`d=0..5` 全部 PASS） |
| `outputs/figures_tables/text_qc_summary.json` | JSON | 完整文本质控指标与动态 Landmark 覆盖率统计 |
| `outputs/figures_tables/fig_text_symptom_prevalence.png` | PNG | **PPT/报告素材**：主诉 10 项症状流行率与标准化病程箱线图 |
| `outputs/figures_tables/fig_us_temporal_coverage.png` | PNG | **PPT/报告素材**：超声报告住院日到达分布 & Landmark 动态覆盖跃升曲线 |
| `outputs/figures_tables/fig_us_findings_summary.png` | PNG | **PPT/报告素材**：颈/腹超声发现占比 & 代表结节长短径双簇散点图 |

### 3. 技术文档（`docs/`）
- `docs/data_dictionary.md`：全部 75 维特征 + 16 维可选 SVD 特征的完整字段名、类型、缺失语义与 Track A 接口前缀。
- `docs/README_data.md`：环境复现命令、合表参数及建模组加载代码示例。

---

## 二、给 Track A 队友的对接步骤（请按此规范产出即可一键合表）

### Step 1：拉取仓库与准备环境
```bash
git clone https://github.com/yu4hhh/MedData.git
cd MedData
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2：确认你的输出文件与接口契约
请将 Track A 的中间产物保存到 `outputs/intermediate/`，并满足以下 4 条约定：

1. **样本划分文件**：`outputs/intermediate/splits.csv`（或 `.parquet`）
   - 必需列：`stay_id`、`split`（`train` / `val` / `test`）、`fold`（`0`–`4`）
   - 硬性要求：每个 `stay_id` 唯一，同一患儿绝不跨集/跨折。
2. **结构化检验特征表**：`outputs/intermediate/features_lab_d{d}.parquet`（对每个 Landmark $d \in \{0,1,2,3,4,5\}$）
   - 主键列：`stay_id`（建议同时含 `landmark_day`），仅纳入 `followup_day > d` 的在院患儿。
   - **字段前缀约定**（合表校验器会自动检查）：
     - `base_*`：人口学特征（`patient.csv`，如 `base_age_group`, `base_sex`）
     - `lab_*`：检验特征（最新值、斜率、极值、`CR`/`ALP` 年龄组标准化等）
     - `obs_*`：信息性观测特征（检验次数、缺失标志、距上次检测间隔等）
     - `y_*`：结局标签（可直接放在 `features_lab_d{d}.parquet` 中，或单独存放为 `outputs/intermediate/labels_d{d}.parquet`）：
       - 建议包含：`y_sepsis_7d`（问题 1 单结局 0/1）、`y_event_code`（问题 2 竞争风险：`0=删失, 1=sepsis, 2=recovered_discharge`）、`y_time_to_event`（`followup_day - d`，必须严格 `> 0`）。
3. **Landmark 列表如需变更**：如果你们和建模组最终选定的 Landmark 不是 `0 1 2 3 4 5`（例如要加 `6`），只需重跑一行命令即可自动重新生成 Track B 的对应表：
   ```bash
   python -m src.nlp.run_track_b --landmarks 0 1 2 3 4 5 6
   ```

### Step 3：执行一键合表 + 6 项防泄露自动化校验
Track A 文件放好后，运行：
```bash
# 生成主实验标准合并表 outputs/final/dataset_d{d}.parquet
python -m src.merge_and_verify --landmarks 0 1 2 3 4 5

# 若建模组需要额外的 16 维文本 SVD 向量做消融实验（严格仅在 train 集上 fit，零泄露）
python -m src.merge_and_verify --landmarks 0 1 2 3 4 5 --with-embeddings --svd-dims 16
```
脚本会自动执行 **6 项强制校验** 并在 `outputs/final/merge_verification_report.json` 输出报告：
1. 主键 `(stay_id, landmark_day)` 唯一性与 `followup_day > d` 在院队列精确一致；
2. 逐条反查原始 `ultrasound.csv`，确认 `us_total_count` 与 `us_days_since_last >= 0` 零未来泄露；
3. 列名前缀契约校验（全部特征严格属于 `base_`/`y_`/`lab_`/`obs_`/`dx_`/`us_`/`emb_`）；
4. 数值合法性校验（0 个 `Inf`/`-Inf`，0 个负病程，0 个 `long_mm < short_mm`）；
5. 患者级划分防跨折泄露校验；
6. 标签时间 `y_time_to_event > 0` 防泄露校验。

---

## 三、给建模组同学的使用建议

### 1. 各 Landmark 样本量与事件数速查（用于决定主评价时点）

| Landmark $d$ | 在院样本数 (`followup_day > d`) | 未来 7 天 `sepsis` 例数 (%) | 截至第 $d$ 天超声覆盖率 |
| :---: | :---: | :---: | :---: |
| **Day 0** | 5,000 | 98 (1.96%) | 11.4% |
| **Day 1** | 4,913 | 70 (1.42%) | 54.6% |
| **Day 2** | 4,667 | 45 (0.96%) | 78.0% |
| **Day 3** | 4,100 | 26 (0.63%) | 82.8% |
| **Day 4** | 3,249 | 19 (0.58%) | 86.8% |
| **Day 5** | 2,416 | 12 (0.50%) | 89.9% |

> **建模提示**：Day 0–3 事件数相对充足且覆盖了超声信息从 11.4% → 82.8% 的完整动态更新过程；Day 4–5 正样本较少（19 / 12 例），5-fold CV 时建议注意分层抽样稳定性或采用 Pooled Landmark 模型。

### 2. 缺失编码重要说明（避免踩坑）
- **症状病程 `dx_dur_*_days`**：当某症状未出现时编码为 `NaN`（请配合 `dx_sym_*` 使用，**切勿直接把缺失填成 `0`**，否则会与 0.04 天的急性起病混淆）。
- **超声三态缺失**：严格区分了“未做检查（`*_done=0`）”、“做了但报告未描述（`*_reported=0`，值=`NaN`）”与“明确阴性（`0`）/阳性（`1`）”。树模型（XGBoost/LightGBM/CatBoost）可直接原生使用 `NaN`；线性/Cox/Fine-Gray/神经网络请在训练集内做缺失插补并保留 `*_done` 和 `*_reported` 指示变量。

### 3. 推荐消融实验切分方式
所有特征已按模态前缀隔离，建模组可直接一行切分：
- **单模态（仅结构化检验）**：`base_*` + `lab_*` + `obs_*`
- **+ 入院文本**：追加 `dx_*`（34 维）
- **+ 动态超声（全多模态）**：追加 `us_*`（41 维）
- **文本表示对比**：用 `emb_text_svd_*`（16 维）替代或叠加 `dx_*` + `us_*`

---

## 四、可直接写入 PPT 与研究报告的 4 个数据工程亮点

1. **100% 解析覆盖率与双重质控**：5,000 条入院诊断与 6,605 条超声报告经残余字符检验确认 **0 字符漏解析**，另已导出 200 条分层随机抽检表用于人工核验。
2. **动态多模态更新的量化证据**：`fig_us_temporal_coverage.png` 直观展示了超声报告在住院第 1–2 天集中到达，覆盖率从 Day 0 的 11.4% 跃升至 Day 2 的 78.0%，充分支撑“为何必须在多 Landmark 动态更新风险”。
3. **识别并消除永恒时间偏倚（Immortal Time Bias）**：探索发现全住院期“0 次超声”组 `sepsis` 率（6.07%）显著高于“≥1 次超声”组（1.2%–1.7%），实因 `sepsis` 中位发生时间为第 2 天，早期重症终止随访导致来不及接受超声；本项目通过严格 `report_day <= d` 对齐在特征层彻底堵住该偏倚。
4. **临床领域特征精细化**：统一主诉“小时→天”量纲（涉及 618 例患儿）、提取淋巴结短长径比（S/L ratio）与复查变化量（`delta_mm`），并分离腹部超声中高达 53.3% 的脾脏“未描述”缺失态。

---

## 五、后续待办（Next Steps）

- [ ] **Track B（我方收尾）**：快速抽查 `qc_manual_audit_diagnosis_100.csv` 与 `qc_manual_audit_ultrasound_100.csv`，填完 `manual_check_pass` 列后写入报告质控结论。
- [ ] **Track A（队友）**：提交 `splits.csv`、`features_lab_d{d}.parquet`（及 `labels_d{d}.parquet`）至本仓库，并运行 `merge_and_verify.py` 输出 `outputs/final/dataset_d{d}.parquet`。
- [ ] **建模组**：合表后从 `outputs/final/` 拉取标准数据直接开展单结局 & 竞争风险建模与多模态消融。
