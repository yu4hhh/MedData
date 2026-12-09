# MedData — 仿真儿科 EBV 感染住院动态风险预测（数据工程仓库）

> **课程项目**：基于仿真儿科 EBV 感染电子病历数据的动态风险预测：多模态、不规则纵向数据与预警建模方法比较  
> **当前进度**：**Track B（非结构化中文医疗文本清洗、结构化抽取、动态 Landmark 对齐与质控）已全部完成并自检通过**，待 Track A 交付结构化检验特征与样本划分后一键合表输出最终数据集。

## 快速导航

- **给队友的完整交接文档**：[`交接文档_TrackB.md`](./交接文档_TrackB.md)（**Track A 与建模组必读**）
- **数据组两人分工方案**：[`数据组分工方案.md`](./数据组分工方案.md)
- **75 维特征数据字典**：[`docs/data_dictionary.md`](./docs/data_dictionary.md)
- **数据加载与复现技术指南**：[`docs/README_data.md`](./docs/README_data.md)

## 快速复现

```bash
# 1. 创建环境并安装依赖（Python 3.11）
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. 一键运行 Track B 全流程（解析 -> 生成 d=0..5 动态文本特征 -> 质控与出图）
python -m src.nlp.run_track_b --landmarks 0 1 2 3 4 5

# 3. 运行防泄露与完整性校验
python -m src.merge_and_verify --self-test --landmarks 0 1 2 3 4 5
```

## 仓库目录结构

```text
MedData/
├── data/                        # 原始仿真数据（5 张 CSV + Dataset_Description.pdf，只读勿改）
├── src/
│   ├── config.py                # 共享配置：路径、RANDOM_SEED=42、DEFAULT_LANDMARK_DAYS、列前缀契约
│   ├── nlp/                     # Track B：主诉/初诊解析、超声解析与动态聚合、TF-IDF+SVD、质控出图
│   └── merge_and_verify.py      # Track A + Track B 一键合表与 6 项防泄露单元测试
├── outputs/
│   ├── intermediate/            # Track B 已交付的 Parquet 特征表、截断语料、200 条人工抽检 CSV
│   ├── final/                   # 合表后的最终建模数据集输出目录（dataset_d{d}.parquet）
│   └── figures_tables/          # 3 张高清 EDA 图 + 质控汇总 text_qc_summary.json
├── docs/
│   ├── data_dictionary.md       # 完整字段字典与缺失语义说明
│   └── README_data.md           # 详细技术说明与代码示例
├── 交接文档_TrackB.md            # Track B 交接文档（给 Track A & 建模组）
├── 数据组分工方案.md              # 数据组两人分工与排期
└── requirements.txt             # 锁定依赖版本
```
