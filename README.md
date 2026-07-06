# 舆情情感分析 - 鹅腿阿姨案例

基于 BERT 的舆情情感分析全流程项目，覆盖数据预处理、特征提取、情感分类、多模态融合、舆情演化、微调方法对比等完整链路。

---

## 项目结构

```
情感分析/
├── Data/                           # 数据目录
│   ├── 鹅腿阿姨事件2_未清洗.xlsx    # 原始数据
│   ├── 鹅腿阿姨事件2_cleaned_v3.xlsx # 清洗后数据
│   └── processed/                  # 处理后数据
│       ├── comments.csv            # 评论数据 (11,703条)
│       └── labeled.csv             # 标注数据
├── bert-base-chinese/              # BERT预训练模型 (本地)
├── scripts/                        # 脚本目录 (按编号顺序执行)
│   ├── 01_preprocess.py            # ✅ 数据预处理
│   ├── 02_label.py                 # ✅ 数据标注
│   ├── 03_train.py                 # ✅ 模型训练
│   ├── 04_api_sentiment.py         # ✅ API情感识别
│   ├── 05_feature_extraction.py    # ✅ 特征提取 (TF-IDF/Word2Vec/BERT)
│   ├── 06_sentiment_classification.py  # ✅ 情感分类 (词典/ML/LoRA)
│   ├── 07_image_preprocessing.py   # ✅ 图片预处理 (200张)
│   ├── 08_multimodal_fusion.py     # ✅ 多模态情感融合
│   ├── 09_sentiment_evolution.py   # ✅ 舆情热点追踪与情感演化
│   ├── 10_generate_visualizations.py   # ✅ 可视化生成
│   ├── 11_prepare_finetuning_data.py   # ✅ 微调数据准备
│   └── 12_finetuning_methods.py    # ✅ 五种微调方法 (LoRA/SFT/RLHF/Full/ML)
├── outputs/                        # 输出目录
│   ├── api_predictions/            # API预测结果
│   ├── finetuning_data/            # 微调训练/测试集
│   ├── finetuning_models/          # 微调模型及报告
│   ├── images/                     # 预处理图片 (.npy)
│   ├── multimodal/                 # 多模态融合结果
│   ├── predictions/                # 预测结果
│   └── visualizations/             # 可视化结果
├── 舆情情感分析PPT.html            # 网页PPT演示 (16页)
├── 案例分析.md                     # 案例分析文档
└── pyproject.toml                  # 项目依赖配置
```

---

## 环境配置

```bash
# 使用 uv 管理依赖 (Python >= 3.12)
uv sync

# 或使用 pip
pip install torch transformers peft pandas openpyxl scikit-learn accelerate openai python-dotenv jieba matplotlib seaborn gensim
```

> **运行环境**: NVIDIA RTX 3050 GPU + CUDA 12.8 + FP16混合精度训练

---

## 已完成任务

| 编号 | 脚本 | 功能 | 状态 |
|------|------|------|------|
| 01 | `01_preprocess.py` | 数据清洗与预处理 | ✅ 完成 |
| 02 | `02_label.py` | 数据标注 | ✅ 完成 |
| 03 | `03_train.py` | LoRA模型训练 | ✅ 完成 |
| 04 | `04_api_sentiment.py` | API情感识别 (11,703条) | ✅ 完成 |
| 05 | `05_feature_extraction.py` | 特征提取 (TF-IDF/Word2Vec/BERT) | ✅ 完成 |
| 06 | `06_sentiment_classification.py` | 情感分类 (词典/ML/LoRA) | ✅ 完成 |
| 07 | `07_image_preprocessing.py` | 图片爬取与预处理 (200张) | ✅ 完成 |
| 08 | `08_multimodal_fusion.py` | 多模态情感融合 | ✅ 完成 |
| 09 | `09_sentiment_evolution.py` | 舆情热点追踪与情感演化 | ✅ 完成 |
| 10 | `10_generate_visualizations.py` | 可视化结果生成 | ✅ 完成 |
| 11 | `11_prepare_finetuning_data.py` | 微调数据准备 (分层抽样) | ✅ 完成 |
| 12 | `12_finetuning_methods.py` | 五种微调方法 | ✅ 完成 |

---

## 实验结果

### 七种分类方法对比

| 方法 | 训练集 | Epoch | Learning Rate | 耗时 | 准确率 | 可训练参数 |
|------|--------|-------|---------------|------|--------|-----------|
| 大模型API (qwen-turbo) | 无 | - | - | 24.6分钟 | 92.0% | 无 |
| Full全量微调 | 2000条 | 4 | 2e-5 | 128秒(GPU) | 73.9% | 102M |
| SFT监督微调 | 1000条 | 4 | 5e-5 | 85秒(GPU) | 72.2% | 102M |
| RLHF强化学习 | 800条 | 5 | 1e-4 | 89秒(GPU) | 69.8% | 102M |
| LoRA参数高效微调 | 500条 | 12 | 2e-4 | 117秒(GPU) | 67.3% | 444K (0.43%) |
| 机器学习法 (TF-IDF+MLP) | 1500条 | 30 | 1e-3 | 3秒(GPU) | 47.8% | 513K |
| 词典匹配法 | 无 | - | - | 0.3秒(CPU) | 46.2% | 0 |

### 特征提取耗时

| 方法 | 耗时 | 输出维度 |
|------|------|----------|
| TF-IDF | 1.8秒 | 11,703×1000 |
| Word2Vec | 2.6秒 | 11,703×100 |
| BERT | 29.4秒(500条) | 500×768 |

### 舆情分析结果

- **总评论数**: 11,703 条
- **负面占比**: 50.6% | **中性占比**: 38.1% | **正面占比**: 11.3%
- **情感转折点**: 370个
- **热点话题变化**: 从"好吃"转向"鸭腿"

---

## 微调参数配置

| 参数 | LoRA | SFT | RLHF | Full | ML |
|------|------|-----|------|------|----|
| 训练集大小 | 500 | 1000 | 800 | 2000 | 1500 |
| Epoch | 12 | 4 | 5 | 4 | 30 |
| Batch Size | 16 | 16 | 16 | 16 | 64 |
| Learning Rate | 2e-4 | 5e-5 | 1e-4 | 2e-5 | 1e-3 |
| 可训练参数 | 444K (0.43%) | 102M (100%) | 102M (100%) | 102M (100%) | 513K |

---

## 运行命令

### 完整流程

```bash
# 数据预处理
python scripts/01_preprocess.py
python scripts/02_label.py

# 特征提取与分类
python scripts/05_feature_extraction.py
python scripts/06_sentiment_classification.py

# API情感识别
python scripts/04_api_sentiment.py

# 多模态与舆情分析
python scripts/07_image_preprocessing.py
python scripts/08_multimodal_fusion.py
python scripts/09_sentiment_evolution.py

# 微调方法 (需GPU)
python scripts/11_prepare_finetuning_data.py
python scripts/12_finetuning_methods.py --method all

# 可视化生成
python scripts/10_generate_visualizations.py
```

### 单独运行微调方法

```bash
# LoRA微调 (12 epochs, 约2分钟)
python scripts/12_finetuning_methods.py --method lora

# SFT监督微调 (4 epochs, 约1.5分钟)
python scripts/12_finetuning_methods.py --method sft

# RLHF强化学习微调 (5 epochs, 约1.5分钟)
python scripts/12_finetuning_methods.py --method rlhf

# Full全量微调 (4 epochs, 约2分钟)
python scripts/12_finetuning_methods.py --method full

# 机器学习法 (30 epochs, 约3秒)
python scripts/12_finetuning_methods.py --method ml
```

---

## 技术选型

- **大模型API**: 阿里云 DashScope API · qwen-turbo
- **预训练模型**: bert-base-chinese (HuggingFace Transformers)
- **微调方法**: LoRA / SFT / RLHF(DPO) / Full 全量微调（PEFT）
- **机器学习**: TF-IDF + PyTorch MLP（GPU训练）
- **传统方法**: 词典匹配法（规则引擎）
- **深度学习框架**: PyTorch 2.11.0+cu128
- **开发语言**: Python 3.12+ · uv 包管理
- **数据处理**: Pandas、NumPy、scikit-learn、jieba分词
- **数据来源**: 知乎、抖音、微博、小红书

---

## 输出文件

```
outputs/
├── api_predictions/api_sentiment_results.csv  # API预测结果
├── finetuning_models/
│   ├── lora/report.json + predictions.csv
│   ├── sft/report.json + predictions.csv
│   ├── rlhf/report.json + predictions.csv
│   ├── full/report.json + predictions.csv
│   ├── ml/report.json + predictions.csv
│   └── comparison_report.json                # 五种方法对比报告
├── images/*.npy                              # 预处理图片
├── multimodal/fusion_results.csv             # 多模态融合结果
└── visualizations/                           # 可视化图表
```

---

## 数据说明

- **总评论数**: 11,703 条
- **时间跨度**: 637 天
- **标签分布**: 正面 / 中性 / 负面 (三分类)
- **图片数据**: 200 张相关评论图片
- **预训练模型**: bert-base-chinese (本地加载)

---

## 方法选择建议

- **大模型API**: 适合高精度需求（92%准确率）
- **Full全量微调**: 性价比最高（73.9%，2000条数据，4 epochs）
- **SFT监督微调**: 标注有限时的最优选（72.2%，1000条数据）
- **RLHF**: 需5 epochs充分收敛（69.8%，800条数据）
- **LoRA**: 参数高效，增加epochs仍有提升空间（67.3%，500条数据，12 epochs）
- **词典法**: 零成本快速初筛（0.3秒，46.2%一致率）
- **ML法**: 需配合更大标注量或更深网络（47.8%，1500条数据）