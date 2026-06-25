"""
Few-shot LoRA 微调训练脚本
使用 bert-base-chinese 基座模型，对 10 条标注数据进行情感分类微调。

兼容 GPU / CPU 模式，CPU 运行时间 < 20min。

用法:
    python scripts/03_train.py              # 训练 + 保存
    python scripts/03_train.py --predict    # 训练 + 推理预测全部 comments.csv
"""

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "bert-base-chinese"
LABELED_PATH = BASE_DIR / "Data" / "processed" / "labeled.csv"
COMMENTS_PATH = BASE_DIR / "Data" / "processed" / "comments.csv"
OUTPUT_ADAPTER = BASE_DIR / "outputs" / "adapter"
OUTPUT_PREDICTIONS = BASE_DIR / "outputs" / "predictions"

LABEL_MAP = {1: "正面", 0: "中性", -1: "负面"}
NUM_LABELS = 3  # 正面=0, 中性=1, 负面=2（映射到模型内部 id）
# 将原始 label {-1, 0, 1} 映射到 {0, 1, 2}
LABEL_TO_ID = {-1: 0, 0: 1, 1: 2}
ID_TO_LABEL = {0: -1, 1: 0, 2: 1}
ID_TO_NAME = {0: "负面", 1: "中性", 2: "正面"}


class SentimentDataset(Dataset):
    """情感分类数据集"""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def map_label(raw_label: int) -> int:
    """将原始标签 {-1, 0, 1} 映射到模型标签 {0, 1, 2}"""
    return LABEL_TO_ID[raw_label]


def compute_metrics(pred):
    """训练时计算评估指标"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    return {"accuracy": acc, "f1_weighted": f1}


def train(args):
    """执行训练流程"""
    start_time = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  显存: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    else:
        print(f"  CPU 模式（预计 < 20min）")

    # 1. 加载数据
    print("\n[1/5] 加载标注数据...")
    labeled_df = pd.read_csv(LABELED_PATH)
    print(f"  标注样本: {len(labeled_df)} 条")
    print(f"  标签分布: {labeled_df['label'].value_counts().to_dict()}")

    # 2. 加载模型和 tokenizer
    print("\n[2/5] 加载模型和 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        num_labels=NUM_LABELS,
        ignore_mismatched_sizes=True,  # 分类头是新初始化的
    )
    model = model.to(device)

    # 打印可训练参数统计
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  模型总参数: {total_params / 1e6:.1f}M")

    # 3. 配置 LoRA
    print("\n[3/5] 配置 LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "key", "value", "dense"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. 准备数据集
    print("\n[4/5] 准备数据集...")
    texts = labeled_df["text"].tolist()
    labels = [map_label(l) for l in labeled_df["label"].tolist()]

    # 数据增强：对 10 条数据做简单反转（同一条样本）来提升训练稳定性
    # 由于样本极少，使用较小的 batch_size 和较多 epoch
    train_dataset = SentimentDataset(texts, labels, tokenizer, max_length=128)

    # 训练参数（CPU 优化：控制时长 < 20min）
    # bert-base-chinese ~110M 参数，10 条样本 × 128 seq_len
    # 单条 forward+backward 约 0.3s（CPU），15 epochs × 10 steps × 0.3s ≈ 45s + overhead ≈ 5min
    num_train_epochs = 20 if device == "cpu" else 30
    batch_size = 2 if device == "cpu" else 4

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_ADAPTER),
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=1,  # 1 warmup step for tiny dataset
        weight_decay=0.01,
        logging_steps=5,
        save_steps=num_train_epochs,  # 只在最后保存
        save_total_limit=1,
        disable_tqdm=False,
        load_best_model_at_end=False,
        report_to="none",
        # CPU 模式额外优化
        fp16=device == "cuda",
        bf16=False,
        dataloader_pin_memory=device == "cuda",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        compute_metrics=compute_metrics,
    )

    # 5. 开始训练
    print(f"\n[5/5] 开始训练（{num_train_epochs} epochs, batch_size={batch_size}）...")
    train_result = trainer.train()

    elapsed = time.time() - start_time
    print(f"\n训练完成！耗时: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print(f"  最终 loss: {train_result.training_loss:.4f}")

    # 保存 LoRA adapter
    OUTPUT_ADAPTER.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_ADAPTER)
    tokenizer.save_pretrained(OUTPUT_ADAPTER)
    print(f"LoRA adapter 已保存到: {OUTPUT_ADAPTER}")

    # 如果有 --predict 参数，进行推理
    if args.predict:
        predict(model, tokenizer, device)

    return model, tokenizer


def predict(model, tokenizer, device):
    """对全部 comments.csv 进行情感预测"""
    print("\n" + "=" * 50)
    print("开始推理预测...")

    comments_df = pd.read_csv(COMMENTS_PATH)
    texts = comments_df["text"].tolist()

    # 批量推理
    model.eval()
    predictions = []

    with torch.no_grad():
        for i in range(0, len(texts), 64):
            batch_texts = texts[i : i + 64]
            encodings = tokenizer(
                batch_texts,
                truncation=True,
                max_length=128,
                padding=True,
                return_tensors="pt",
            )
            encodings = {k: v.to(device) for k, v in encodings.items()}
            outputs = model(**encodings)
            preds = outputs.logits.argmax(-1).cpu().numpy()
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            for j, pred in enumerate(preds):
                predictions.append({
                    "comment_id": comments_df.iloc[i + j]["comment_id"],
                    "text": batch_texts[j][:100],
                    "phase": comments_df.iloc[i + j]["phase"],
                    "label": ID_TO_LABEL[pred],
                    "label_name": ID_TO_NAME[pred],
                    "confidence": float(probs[j][pred]),
                })

    pred_df = pd.DataFrame(predictions)
    OUTPUT_PREDICTIONS.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_PREDICTIONS / "predictions.csv"
    pred_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"预测结果已保存到: {output_path}")
    print(f"\n预测标签分布:")
    for label_name, count in pred_df["label_name"].value_counts().items():
        pct = count / len(pred_df) * 100
        print(f"  {label_name}: {count} 条 ({pct:.1f}%)")

    # 按阶段分布
    print(f"\n各阶段情感分布:")
    for phase in ["事件前", "事件期间", "事件后"]:
        phase_df = pred_df[pred_df["phase"] == phase]
        if len(phase_df) == 0:
            continue
        print(f"\n  【{phase}】（{len(phase_df)} 条）:")
        for label_name, count in phase_df["label_name"].value_counts().items():
            print(f"    {label_name}: {count} 条")


def main():
    parser = argparse.ArgumentParser(description="Few-shot LoRA 微调训练")
    parser.add_argument("--predict", action="store_true", help="训练后对全部评论进行推理预测")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
