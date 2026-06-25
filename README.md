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
│   ├── 06_sentiment_classification.py  # ⚠️ 情感分类 (有bug待修复)
│   ├── 07_image_preprocessing.py   # ✅ 图片预处理 (200张)
│   ├── 08_multimodal_fusion.py     # ✅ 多模态情感融合
│   ├── 09_sentiment_evolution.py   # ✅ 舆情热点追踪与情感演化
│   ├── 10_generate_visualizations.py   # ✅ 可视化生成
│   ├── 11_prepare_finetuning_data.py   # ✅ 微调数据准备
│   └── 12_finetuning_methods.py    # 🔄 四种微调方法 (进行中)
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
pip install torch transformers peft pandas openpyxl scikit-learn accelerate openai python-dotenv
```

> **注意**: 本项目使用 CPU 模式运行 PyTorch，所有训练任务均可在 CPU 上完成。

---

## 已完成任务

| 编号 | 脚本 | 功能 | 状态 |
|------|------|------|------|
| 01 | `01_preprocess.py` | 数据清洗与预处理 | ✅ 完成 |
| 02 | `02_label.py` | 数据标注 | ✅ 完成 |
| 03 | `03_train.py` | 模型训练 | ✅ 完成 |
| 04 | `04_api_sentiment.py` | API情感识别 (11,703条) | ✅ 完成 |
| 05 | `05_feature_extraction.py` | 特征提取 (TF-IDF/Word2Vec/BERT) | ✅ 完成 |
| 07 | `07_image_preprocessing.py` | 图片爬取与预处理 (200张) | ✅ 完成 |
| 08 | `08_multimodal_fusion.py` | 多模态情感融合 | ✅ 完成 |
| 09 | `09_sentiment_evolution.py` | 舆情热点追踪与情感演化 | ✅ 完成 |
| 10 | `10_generate_visualizations.py` | 可视化结果生成 | ✅ 完成 |
| 11 | `11_prepare_finetuning_data.py` | 微调数据准备 (分层抽样) | ✅ 完成 |

---

## ⚠️ 待完成任务

### 1. 修复 `06_sentiment_classification.py` 的 Bug

**问题**: 对比分析阶段报 `KeyError: 'label_api'`

**原因**: `compare_with_api()` 函数引用了不存在的列名 `label_api`

**修复方法**:
```bash
# 打开 scripts/06_sentiment_classification.py
# 找到 compare_with_api 函数 (约第259行)
# 将 merged["label_api"] 改为实际的API标签列名
# API结果文件 outputs/api_predictions/api_sentiment_results.csv 中的列名需要核实
```

**重新运行**:
```bash
python scripts/06_sentiment_classification.py
```

---

### 2. 重新运行四种微调方法 (已降低Epoch)

**当前状态**:
| 方法 | 训练集 | Epoch | Steps | 状态 |
|------|--------|-------|-------|------|
| LoRA | 500条 | 2 | 64 | ✅ 完成 (accuracy: 61.69%) |
| SFT | 1000条 | 2 | 126 | 🔄 需重启 (旧epoch=5正在运行) |
| RLHF | 800条 | 1 | 50 | 🔄 需重启 (旧epoch=3正在运行) |
| Full | 2000条 | 2 | 250 | 🔄 需重启 (旧epoch=5正在运行) |

**操作步骤**:

#### Step 1: 停止当前正在运行的训练进程

```powershell
# 查看所有python进程
Get-Process python

# 停止所有python训练进程
Get-Process python | Stop-Process -Force
```

#### Step 2: 清理旧的模型输出

```powershell
# 删除旧的SFT/RLHF/Full模型输出 (保留LoRA)
Remove-Item -Recurse -Force outputs/finetuning_models/sft -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force outputs/finetuning_models/rlhf -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force outputs/finetuning_models/full -ErrorAction SilentlyContinue
```

#### Step 3: 逐个运行微调方法

```bash
# LoRA微调 (已完成, 可跳过)
python scripts/12_finetuning_methods.py --method lora

# SFT监督微调 (2 epochs, 约30分钟)
python scripts/12_finetuning_methods.py --method sft

# RLHF强化学习微调 (1 epoch, 约20分钟)
python scripts/12_finetuning_methods.py --method rlhf

# Full全量微调 (2 epochs, 约60分钟)
python scripts/12_finetuning_methods.py --method full
```

> **提示**: 也可以一次性运行所有方法：
> ```bash
> python scripts/12_finetuning_methods.py --method all
> ```

#### Step 4: 验证结果

完成后检查以下文件是否生成：
```
outputs/finetuning_models/
├── lora/
│   ├── report.json          # ✅ 已有
│   └── predictions.csv      # ✅ 已有
├── sft/
│   ├── report.json          # 待生成
│   └── predictions.csv      # 待生成
├── rlhf/
│   ├── report.json          # 待生成
│   └── predictions.csv      # 待生成
├── full/
│   ├── report.json          # 待生成
│   └── predictions.csv      # 待生成
└── comparison_report.json   # 四种方法对比报告 (待生成)
```

---

### 3. 更新PPT可视化 (可选)

微调完成后，可将新的对比结果更新到网页PPT：

```bash
# 重新生成可视化
python scripts/10_generate_visualizations.py
```

然后手动更新 `舆情情感分析PPT.html` 中的技术对比页面。

---

## 当前微调参数配置

| 参数 | LoRA | SFT | RLHF | Full |
|------|------|-----|------|------|
| 训练集大小 | 500 | 1000 | 800 | 2000 |
| Epoch | 2 | 2 | 1 | 2 |
| Batch Size | 16 | 16 | 16 | 16 |
| Learning Rate | 2e-4 | 5e-5 | 1e-4 | 5e-5 |
| 可训练参数 | 444K (0.43%) | 102M (100%) | 102M (100%) | 102M (100%) |

---

## 快速参考

```bash
# 完整流程 (从头运行)
python scripts/01_preprocess.py
python scripts/02_label.py
python scripts/03_train.py
python scripts/04_api_sentiment.py
python scripts/05_feature_extraction.py
python scripts/06_sentiment_classification.py  # 需先修复bug
python scripts/07_image_preprocessing.py
python scripts/08_multimodal_fusion.py
python scripts/09_sentiment_evolution.py
python scripts/10_generate_visualizations.py
python scripts/11_prepare_finetuning_data.py
python scripts/12_finetuning_methods.py --method all
```

---

## 数据说明

- **总评论数**: 11,703 条
- **时间跨度**: 637 天
- **标签分布**: 正面 / 中性 / 负面 (三分类)
- **图片数据**: 200 张相关评论图片
- **预训练模型**: bert-base-chinese (本地加载)
