# 数据字典（Data Dictionary）— 多模态仿真儿科 EBV 住院动态预测数据集

> **维护方**：数据组（Track B：非结构化文本清洗与合表交付）  
> **版本**：V1.0（Track B 全部 75 维结构化文本特征 + 16 维可选 SVD 文本表征 + Track A 约定接口）  
> **联合主键**：`(stay_id, landmark_day)`

---

## 一、主键与样本划分字段（Meta / Split）

| 字段名 | 类型 | 来源 | 含义与编码说明 |
| :--- | :--- | :--- | :--- |
| `stay_id` | string | 全表 | 住院次唯一主键（如 `HYB-E00001`），与 `patient_id` 一一对应 |
| `landmark_day` | int | Pipeline | 预测时点 $d \in \{0, 1, 2, 3, 4, 5\}$（住院第 $d$ 天末）；仅纳入 `followup_day > d` 的在院患儿 |
| `split` | string | Track A (`splits.csv`) | 固定患者级划分：`train` / `val` / `test`（同一 `stay_id` 绝不跨集） |
| `fold` | int | Track A (`splits.csv`) | 5-fold 分层交叉验证折号（`0`–`4`） |

---

## 二、Track B 特征：`diagnosis.csv` 入院基线文本（前缀 `dx_`，共 34 列）

> **时间可用性**：全部在住院第 0 天末（Day 0）固定可用，所有 Landmark $d \ge 0$ 共享同一份静态基线特征，不存在未来泄露。  
> **解析质量**：5,000 条记录 **100% 覆盖、0 字符残余未解析**；所有以“小时”记录的症状病程已统一换算为天（`hours / 24.0`，共涉及 618 例患儿）。

### 2.1 入院初步诊断印象（`admission_diagnosis_text`，5 列）

| 字段名 | 类型 | 取值 / 缺失编码 | 临床含义 |
| :--- | :--- | :--- | :--- |
| `dx_im_certainty_level` | int | `2` / `1` / `0` | 初诊传染性单核细胞增多症（IM）确定度等级：`2`=临床初步诊断，`1`=疑似，`0`=急性感染待查 |
| `dx_is_im_provisional` | int | `0` / `1` | 是否为“传染性单核细胞增多症（临床初步诊断）” |
| `dx_is_im_suspected` | int | `0` / `1` | 是否为“疑似传染性单核细胞增多症” |
| `dx_is_acute_infection_unspecified` | int | `0` / `1` | 是否为“急性感染待查” |
| `dx_has_liver_dysfunction` | int | `0` / `1` | 初诊是否明确标注“伴肝功能异常”（全队列占比 56.14%） |

### 2.2 入院主诉症状与标准化病程（`chief_complaint_text`，29 列）

| 字段名 | 类型 | 取值 / 缺失编码 | 临床含义 |
| :--- | :--- | :--- | :--- |
| `dx_cc_unreported` | int | `0` / `1` | 主诉是否为“入院前症状及持续时间未明确”（显式缺失标志，共 86 例） |
| `dx_symptom_count` | int | `0`–`6` | 主诉提及的症状总数 |
| `dx_any_subday_symptom` | int | `0` / `1` | 是否存在以“小时”（< 24h 急性起病）记录的症状 |
| `dx_onset_max_days` | float | `[0.04, 30.0]` / `NaN` | 所有主诉症状中的最长持续时间（天），近似入院前总病程；未明确时为 `NaN` |
| `dx_onset_min_days` | float | `[0.04, 30.0]` / `NaN` | 所有主诉症状中的最短持续时间（天），近似最近新发症状距入院时间 |
| `dx_onset_span_days` | float | `[0.0, 29.96]` / `NaN` | `onset_max_days - onset_min_days`，症状演进跨度（天） |
| `dx_has_gi_symptom` | int | `0` / `1` | 是否伴消化道症状（腹痛或呕吐） |
| `dx_has_upper_airway_symptom` | int | `0` / `1` | 是否伴上呼吸道症状（咳嗽、咽痛、鼻塞或鼻鼾） |
| `dx_ebv_classic_symptom_score` | int | `0`–`4` | 典型 EBV 传单主诉计分（发热 + 咽痛 + 颈部肿块 + 眼睑浮肿） |
| `dx_sym_{slug}`（10 列） | int | `0` / `1` | 10 项单症状存在标志：`fever`（发热）、`eyelid_edema`（眼睑浮肿）、`cough`（咳嗽）、`sore_throat`（咽痛）、`neck_mass`（颈部肿块）、`nasal_congestion`（鼻塞）、`rash`（皮疹）、`snoring`（鼻鼾）、`abdominal_pain`（腹痛）、`vomiting`（呕吐） |
| `dx_dur_{slug}_days`（10 列） | float | `> 0` / `NaN` | 对应症状的标准化持续天数（小时已按 `/ 24` 换算）；**该症状未出现时编码为 `NaN`**（请与 `dx_sym_{slug}` 搭配使用，勿直接把未出现当 0 天混淆急性起病） |

---

## 三、Track B 特征：`ultrasound.csv` 动态纵向超声报告（前缀 `us_`，共 41 列）

> **时间可用性（防泄露核心）**：每个 Landmark $d$ **严格只聚合 `report_day <= d`** 的超声报告。原始 6,605 份报告（颈部 2,812 + 腹部 3,793）**100% 覆盖、0 字符残余未解析**，且全部满足 `long_mm >= short_mm`（0 违规）。  
> **缺失语义**：区分三类状态——(1) 截至第 $d$ 天未做超声（`*_done=0`，数值特征为 `NaN`）；(2) 做了超声但报告写“未描述”（`*_reported=0`，状态为 `NaN`）；(3) 明确报告阴性（`0`）或阳性（`1`）。

### 3.1 总体超声利用与信息性观测特征（5 列）

| 字段名 | 类型 | 取值 / 缺失编码 | 临床与方法学含义 |
| :--- | :--- | :--- | :--- |
| `us_any_done` | int | `0` / `1` | 截至第 $d$ 天是否已有任意部位超声报告（反映动态到达：Day 0 为 11.4%，Day 2 升至 78.0%） |
| `us_total_count` | int | `0, 1, 2, ...` | 截至第 $d$ 天累计出具超声报告总份数（信息性观测指标） |
| `us_days_since_last` | float | `>= 0` / `NaN` | `d - 最近一次超声 report_day`；无超声时为 `NaN` |
| `us_done_today` | int | `0` / `1` | 当天（`report_day == d`）是否新出超声报告 |
| `us_both_regions_done` | int | `0` / `1` | 截至第 $d$ 天是否颈部和腹部超声均已做过 |

### 3.2 颈部超声动态特征（`us_neck_*`，15 列）

| 字段名 | 类型 | 取值 / 缺失编码 | 含义 |
| :--- | :--- | :--- | :--- |
| `us_neck_done` | int | `0` / `1` | 截至第 $d$ 天是否做过颈部超声 |
| `us_neck_count` | int | `>= 0` | 截至第 $d$ 天颈部超声累计次数 |
| `us_neck_days_since_last` | float | `>= 0` / `NaN` | 距最近一次颈部超声天数 |
| `us_neck_done_today` | int | `0` / `1` | 当天是否新出颈部超声 |
| `us_neck_ln_reported` | int | `0` / `1` | 截至第 $d$ 天颈部淋巴结状态是否明确描述（排除“淋巴结大小未描述”） |
| `us_neck_ln_enlarged_last` | float | `1.0` / `0.0` / `NaN` | 最近一次明确描述的颈部淋巴结肿大状态（`1`=可见肿大，`0`=未见明确肿大） |
| `us_neck_ln_enlarged_ever` | float | `1.0` / `0.0` / `NaN` | 截至第 $d$ 天是否曾检出颈部肿大淋巴结 |
| `us_neck_ln_dim_measured` | int | `0` / `1` | 是否报告了代表结节长短径数值（mm） |
| `us_neck_ln_long_last_mm` | float | `mm` / `NaN` | 最近一次测量的颈部代表结节长径（mm） |
| `us_neck_ln_short_last_mm` | float | `mm` / `NaN` | 最近一次测量的颈部代表结节短径（mm） |
| `us_neck_ln_sl_ratio_last` | float | `(0, 1]` / `NaN` | 最近一次短长径比（`short / long`，临床判断淋巴结形态异常的经典指标） |
| `us_neck_ln_area_last_mm2` | float | `mm^2` / `NaN` | 最近一次结节长径 × 短径（近似截面积） |
| `us_neck_ln_long_max_mm` | float | `mm` / `NaN` | 截至第 $d$ 天历次颈部测量最大长径（mm） |
| `us_neck_ln_short_max_mm` | float | `mm` / `NaN` | 截至第 $d$ 天历次颈部测量最大短径（mm） |
| `us_neck_ln_long_delta_mm` | float | `mm` / `NaN` | 复查动态变化：最近一次长径 − 上一次长径（不足 2 次测量为 `NaN`） |

### 3.3 腹部超声动态特征（`us_abd_*`，19 列）

- 包含与颈部完全对称的 15 列淋巴结及检查频次特征：`us_abd_done`, `us_abd_count`, `us_abd_days_since_last`, `us_abd_done_today`, `us_abd_ln_reported`, `us_abd_ln_enlarged_last`, `us_abd_ln_enlarged_ever`, `us_abd_ln_dim_measured`, `us_abd_ln_long_last_mm`, `us_abd_ln_short_last_mm`, `us_abd_ln_sl_ratio_last`, `us_abd_ln_area_last_mm2`, `us_abd_ln_long_max_mm`, `us_abd_ln_short_max_mm`, `us_abd_ln_long_delta_mm`。
- 另含 4 列**脾脏动态特征**：

| 字段名 | 类型 | 取值 / 缺失编码 | 含义 |
| :--- | :--- | :--- | :--- |
| `us_abd_spleen_reported` | int | `0` / `1` | 截至第 $d$ 天腹部超声是否明确描述脾脏状态（排除“脾脏大小未描述”） |
| `us_abd_splenomegaly_last` | float | `1.0` / `0.0` / `NaN` | 最近一次明确描述的脾大状态（`1`=可见脾大，`0`=未见明确脾大） |
| `us_abd_splenomegaly_ever` | float | `1.0` / `0.0` / `NaN` | 截至第 $d$ 天是否曾检出脾大 |
| `us_abd_splenomegaly_new` | int | `0` / `1` | 复查中是否出现由阴转阳的新发脾大（`0 -> 1`） |

### 3.4 跨部位综合特征（2 列）

| 字段名 | 类型 | 取值 / 缺失编码 | 含义 |
| :--- | :--- | :--- | :--- |
| `us_any_ln_enlarged_ever` | float | `1.0` / `0.0` / `NaN` | 颈部或腹部任一部位是否曾检出肿大淋巴结 |
| `us_ln_long_max_overall_mm` | float | `mm` / `NaN` | 颈部与腹部所有测量中的最大淋巴结长径（mm） |

---

## 四、可选文本向量特征（前缀 `emb_`，共 16 列）

| 字段名 | 类型 | 生成方式与防泄露规则 |
| :--- | :--- | :--- |
| `emb_text_svd_00` .. `emb_text_svd_15` | float | 基于 `landmark_corpus_d{d}.parquet`（仅拼接 Day 0 主诉/初诊与 `report_day <= d` 的超声文本）的字符 2–4 gram TF-IDF + TruncatedSVD（16 维）。**严禁全量拟合**：合表时仅在 `split == 'train'` 上 `fit`，或在建模组 CV 内按折 `fit`，用于对比“规则结构化 vs. 文本表征”消融实验。 |

---

## 五、Track A 约定接口前缀（合表时并入）

为保障合表脚本 `src/merge_and_verify.py` 一次性通过校验，Track A 产出列请遵循如下前缀规范：

| 前缀 | 来源表 | 示例字段 |
| :--- | :--- | :--- |
| `base_` | `patient.csv` | `base_age_group`, `base_sex` |
| `y_` | `outcome.csv` | `y_sepsis_7d`（问题 1 单结局）, `y_event_code`（`0=删失, 1=sepsis, 2=出院`）, `y_time_to_event`（`followup_day - d > 0`） |
| `lab_` | `lab.csv` | `lab_WBC_last`, `lab_ALT_slope`, `lab_CR_age_zscore`, `lab_ALP_age_zscore` 等 |
| `obs_` | `lab.csv` | `obs_lab_count_total`, `obs_WBC_missing`, `obs_days_since_last_lab` 等信息性观测特征 |
