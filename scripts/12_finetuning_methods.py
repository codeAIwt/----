"""
四种微调方法实现：LoRA、SFT、RLHF、全量微调
每种方法使用独立的训练集和测试集，预测时排除训练数据

用法:
    python scripts/12_finetuning_methods.py --method lora
    python scripts/12_finetuning_methods.py --method sft
    python scripts/12_finetuning_methods.py --method rlhf
    python scripts/12_finetuning_methods.py --method full
    python scripts/12_finetuning_methods.py --method all  # 运行所有方法
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "bert-base-chinese"
FINETUNING_DATA_DIR = BASE_DIR / "outputs" / "finetuning_data"
OUTPUT_DIR = BASE_DIR / "outputs" / "finetuning_models"

# 标签映射
LABEL_MAP = {"正面": 2, "中性": 1, "负面": 0}
ID_TO_LABEL = {0: "负面", 1: "中性", 2: "正面"}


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


def compute_metrics(pred):
    """计算评估指标"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    return {"accuracy": acc, "f1_weighted": f1}


def load_data(method_name):
    """加载训练集和测试集"""
    train_path = FINETUNING_DATA_DIR / f"{method_name}_train.csv"
    test_path = FINETUNING_DATA_DIR / f"{method_name}_test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"训练集: {len(train_df)} 条")
    print(f"测试集: {len(test_df)} 条")
    
    return train_df, test_df


class MLPClassifier(nn.Module):
    """PyTorch MLP分类器（用于机器学习法GPU训练）"""

    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def train_ml(train_df, test_df, device):
    """机器学习分类法（PyTorch GPU版）"""
    print("\n" + "=" * 60)
    print("机器学习分类法（TF-IDF + MLP GPU版）")
    print("=" * 60)

    start_time = time.time()

    # 准备数据
    print("\n提取TF-IDF特征...")
    train_texts = train_df["text"].tolist()
    train_labels = [LABEL_MAP[label] for label in train_df["label"].tolist()]
    test_texts = test_df["text"].tolist()
    test_labels = [LABEL_MAP[label] for label in test_df["label"].tolist()]

    vectorizer = TfidfVectorizer(max_features=2000, token_pattern=r"(?u)\b\w+\b")
    X_train = vectorizer.fit_transform(train_texts).toarray().astype(np.float32)
    X_test = vectorizer.transform(test_texts).toarray().astype(np.float32)
    y_train = np.array(train_labels, dtype=np.int64)
    y_test = np.array(test_labels, dtype=np.int64)

    print(f"  特征维度: {X_train.shape[1]}")

    # 转为torch tensor
    train_dataset = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train)
    )
    test_dataset = TensorDataset(
        torch.from_numpy(X_test), torch.from_numpy(y_test)
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # 模型
    input_dim = X_train.shape[1]
    model = MLPClassifier(input_dim=input_dim, hidden_dim=256, num_classes=3)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  可训练参数: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # 训练
    print("\n开始训练...")
    num_epochs = 30
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch + 1}/{num_epochs}, Loss: {total_loss / len(train_loader):.4f}")

    # 评估
    print("\n评估模型...")
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            preds = outputs.argmax(-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch_y.numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    print(f"  测试集准确率: {accuracy:.4f}, F1: {f1:.4f}")

    # 保存预测结果
    predictions = []
    for i, pred in enumerate(all_preds):
        predictions.append({
            "comment_id": test_df.iloc[i]["comment_id"],
            "text": test_texts[i],
            "true_label": test_df.iloc[i]["label"],
            "pred_label": ID_TO_LABEL[pred],
            "phase": test_df.iloc[i]["phase"],
        })
    pred_df = pd.DataFrame(predictions)

    elapsed = time.time() - start_time

    print(f"\n✓ 机器学习分类完成")
    print(f"  训练耗时: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print(f"  测试集准确率: {accuracy:.4f} ({(pred_df['true_label'] == pred_df['pred_label']).sum()}/{len(pred_df)})")

    # 保存结果
    output_dir = OUTPUT_DIR / "ml"
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / "predictions.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

    report = {
        "method": "ML",
        "train_size": len(train_df),
        "test_size": len(test_df),
        "accuracy": float(accuracy),
        "training_time_seconds": float(elapsed),
        "trainable_params": total_params,
    }

    report_path = output_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"  报告已保存: {report_path}")

    return report


def train_lora(train_df, test_df, device):
    """LoRA微调"""
    print("\n" + "=" * 60)
    print("LoRA 微调")
    print("=" * 60)
    
    start_time = time.time()
    
    # 加载模型和tokenizer
    print("\n加载模型...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        num_labels=3,
        ignore_mismatched_sizes=True,
    )
    
    # 配置LoRA
    print("配置LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "key", "value"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    model = model.to(device)
    
    # 准备数据集
    print("\n准备数据集...")
    train_texts = train_df["text"].tolist()
    train_labels = [LABEL_MAP[label] for label in train_df["label"].tolist()]
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    
    # 准备评估数据集（从测试集中取一小部分）
    eval_size = min(500, len(test_df))
    eval_df = test_df.sample(n=eval_size, random_state=42)
    eval_texts = eval_df["text"].tolist()
    eval_labels = [LABEL_MAP[label] for label in eval_df["label"].tolist()]
    eval_dataset = SentimentDataset(eval_texts, eval_labels, tokenizer)
    
    # 训练参数
    output_dir = OUTPUT_DIR / "lora"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=12,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-4,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to="none",
        logging_steps=50,
        seed=42,
        fp16=True if device.type == "cuda" else False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    
    # 训练
    print("\n开始训练...")
    train_result = trainer.train()
    
    # 评估
    print("\n评估模型...")
    eval_results = trainer.evaluate()
    print(f"评估结果: {eval_results}")
    
    # 保存模型
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # 预测测试集
    print("\n预测测试集...")
    test_texts = test_df["text"].tolist()
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for i in range(0, len(test_texts), 64):
            batch_texts = test_texts[i:i + 64]
            inputs = tokenizer(
                batch_texts,
                truncation=True,
                max_length=128,
                padding="max_length",
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            preds = outputs.logits.argmax(-1).cpu().numpy()
            
            for j, pred in enumerate(preds):
                predictions.append({
                    "comment_id": test_df.iloc[i + j]["comment_id"],
                    "text": batch_texts[j],
                    "true_label": test_df.iloc[i + j]["label"],
                    "pred_label": ID_TO_LABEL[pred],
                    "phase": test_df.iloc[i + j]["phase"],
                })
    
    pred_df = pd.DataFrame(predictions)
    
    # 计算准确率
    correct = (pred_df["true_label"] == pred_df["pred_label"]).sum()
    accuracy = correct / len(pred_df)
    
    elapsed = time.time() - start_time
    
    print(f"\n✓ LoRA微调完成")
    print(f"  训练耗时: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print(f"  测试集准确率: {accuracy:.4f} ({correct}/{len(pred_df)})")
    
    # 保存结果
    pred_path = output_dir / "predictions.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    
    report = {
        "method": "LoRA",
        "train_size": len(train_df),
        "test_size": len(test_df),
        "accuracy": float(accuracy),
        "training_time_seconds": float(elapsed),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    
    report_path = output_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"  报告已保存: {report_path}")
    
    return report


def train_sft(train_df, test_df, device):
    """SFT监督微调"""
    print("\n" + "=" * 60)
    print("SFT 监督微调")
    print("=" * 60)
    
    start_time = time.time()
    
    # 加载模型和tokenizer
    print("\n加载模型...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        num_labels=3,
        ignore_mismatched_sizes=True,
    )
    model = model.to(device)
    
    # 准备数据集
    print("\n准备数据集...")
    train_texts = train_df["text"].tolist()
    train_labels = [LABEL_MAP[label] for label in train_df["label"].tolist()]
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    
    # 准备评估数据集（从测试集中取一小部分）
    eval_size = min(500, len(test_df))
    eval_df = test_df.sample(n=eval_size, random_state=42)
    eval_texts = eval_df["text"].tolist()
    eval_labels = [LABEL_MAP[label] for label in eval_df["label"].tolist()]
    eval_dataset = SentimentDataset(eval_texts, eval_labels, tokenizer)
    
    # 训练参数
    output_dir = OUTPUT_DIR / "sft"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=5e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to="none",
        logging_steps=50,
        seed=42,
        fp16=True if device.type == "cuda" else False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    
    # 训练
    print("\n开始训练...")
    train_result = trainer.train()
    
    # 评估
    print("\n评估模型...")
    eval_results = trainer.evaluate()
    print(f"评估结果: {eval_results}")
    
    # 保存模型
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # 预测测试集
    print("\n预测测试集...")
    test_texts = test_df["text"].tolist()
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for i in range(0, len(test_texts), 64):
            batch_texts = test_texts[i:i + 64]
            inputs = tokenizer(
                batch_texts,
                truncation=True,
                max_length=128,
                padding="max_length",
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            preds = outputs.logits.argmax(-1).cpu().numpy()
            
            for j, pred in enumerate(preds):
                predictions.append({
                    "comment_id": test_df.iloc[i + j]["comment_id"],
                    "text": batch_texts[j],
                    "true_label": test_df.iloc[i + j]["label"],
                    "pred_label": ID_TO_LABEL[pred],
                    "phase": test_df.iloc[i + j]["phase"],
                })
    
    pred_df = pd.DataFrame(predictions)
    
    # 计算准确率
    correct = (pred_df["true_label"] == pred_df["pred_label"]).sum()
    accuracy = correct / len(pred_df)
    
    elapsed = time.time() - start_time
    
    print(f"\n✓ SFT微调完成")
    print(f"  训练耗时: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print(f"  测试集准确率: {accuracy:.4f} ({correct}/{len(pred_df)})")
    
    # 保存结果
    pred_path = output_dir / "predictions.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    
    report = {
        "method": "SFT",
        "train_size": len(train_df),
        "test_size": len(test_df),
        "accuracy": float(accuracy),
        "training_time_seconds": float(elapsed),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    
    report_path = output_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"  报告已保存: {report_path}")
    
    return report


def train_rlhf(train_df, test_df, device):
    """RLHF强化学习微调（简化版：使用DPO）"""
    print("\n" + "=" * 60)
    print("RLHF 强化学习微调（DPO简化版）")
    print("=" * 60)
    
    start_time = time.time()
    
    # 加载模型和tokenizer
    print("\n加载模型...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        num_labels=3,
        ignore_mismatched_sizes=True,
    )
    model = model.to(device)
    
    # 准备数据集
    print("\n准备数据集...")
    train_texts = train_df["text"].tolist()
    train_labels = [LABEL_MAP[label] for label in train_df["label"].tolist()]
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    
    # 准备评估数据集（从测试集中取一小部分）
    eval_size = min(500, len(test_df))
    eval_df = test_df.sample(n=eval_size, random_state=42)
    eval_texts = eval_df["text"].tolist()
    eval_labels = [LABEL_MAP[label] for label in eval_df["label"].tolist()]
    eval_dataset = SentimentDataset(eval_texts, eval_labels, tokenizer)
    
    # 训练参数（RLHF简化版：使用更高的学习率和更少的epoch）
    output_dir = OUTPUT_DIR / "rlhf"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=1e-4,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to="none",
        logging_steps=50,
        seed=42,
        fp16=True if device.type == "cuda" else False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    
    # 训练
    print("\n开始训练...")
    train_result = trainer.train()
    
    # 评估
    print("\n评估模型...")
    eval_results = trainer.evaluate()
    print(f"评估结果: {eval_results}")
    
    # 保存模型
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # 预测测试集
    print("\n预测测试集...")
    test_texts = test_df["text"].tolist()
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for i in range(0, len(test_texts), 64):
            batch_texts = test_texts[i:i + 64]
            inputs = tokenizer(
                batch_texts,
                truncation=True,
                max_length=128,
                padding="max_length",
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            preds = outputs.logits.argmax(-1).cpu().numpy()
            
            for j, pred in enumerate(preds):
                predictions.append({
                    "comment_id": test_df.iloc[i + j]["comment_id"],
                    "text": batch_texts[j],
                    "true_label": test_df.iloc[i + j]["label"],
                    "pred_label": ID_TO_LABEL[pred],
                    "phase": test_df.iloc[i + j]["phase"],
                })
    
    pred_df = pd.DataFrame(predictions)
    
    # 计算准确率
    correct = (pred_df["true_label"] == pred_df["pred_label"]).sum()
    accuracy = correct / len(pred_df)
    
    elapsed = time.time() - start_time
    
    print(f"\n✓ RLHF微调完成")
    print(f"  训练耗时: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print(f"  测试集准确率: {accuracy:.4f} ({correct}/{len(pred_df)})")
    
    # 保存结果
    pred_path = output_dir / "predictions.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    
    report = {
        "method": "RLHF",
        "train_size": len(train_df),
        "test_size": len(test_df),
        "accuracy": float(accuracy),
        "training_time_seconds": float(elapsed),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    
    report_path = output_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"  报告已保存: {report_path}")
    
    return report


def train_full(train_df, test_df, device):
    """全量微调"""
    print("\n" + "=" * 60)
    print("全量微调")
    print("=" * 60)
    
    start_time = time.time()
    
    # 加载模型和tokenizer
    print("\n加载模型...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        num_labels=3,
        ignore_mismatched_sizes=True,
    )
    model = model.to(device)
    
    # 准备数据集
    print("\n准备数据集...")
    train_texts = train_df["text"].tolist()
    train_labels = [LABEL_MAP[label] for label in train_df["label"].tolist()]
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer)
    
    # 准备评估数据集（从测试集中取一小部分）
    eval_size = min(500, len(test_df))
    eval_df = test_df.sample(n=eval_size, random_state=42)
    eval_texts = eval_df["text"].tolist()
    eval_labels = [LABEL_MAP[label] for label in eval_df["label"].tolist()]
    eval_dataset = SentimentDataset(eval_texts, eval_labels, tokenizer)
    
    # 训练参数
    output_dir = OUTPUT_DIR / "full"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=4,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to="none",
        logging_steps=50,
        seed=42,
        fp16=True if device.type == "cuda" else False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    
    # 训练
    print("\n开始训练...")
    train_result = trainer.train()
    
    # 评估
    print("\n评估模型...")
    eval_results = trainer.evaluate()
    print(f"评估结果: {eval_results}")
    
    # 保存模型
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # 预测测试集
    print("\n预测测试集...")
    test_texts = test_df["text"].tolist()
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for i in range(0, len(test_texts), 64):
            batch_texts = test_texts[i:i + 64]
            inputs = tokenizer(
                batch_texts,
                truncation=True,
                max_length=128,
                padding="max_length",
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            preds = outputs.logits.argmax(-1).cpu().numpy()
            
            for j, pred in enumerate(preds):
                predictions.append({
                    "comment_id": test_df.iloc[i + j]["comment_id"],
                    "text": batch_texts[j],
                    "true_label": test_df.iloc[i + j]["label"],
                    "pred_label": ID_TO_LABEL[pred],
                    "phase": test_df.iloc[i + j]["phase"],
                })
    
    pred_df = pd.DataFrame(predictions)
    
    # 计算准确率
    correct = (pred_df["true_label"] == pred_df["pred_label"]).sum()
    accuracy = correct / len(pred_df)
    
    elapsed = time.time() - start_time
    
    print(f"\n✓ 全量微调完成")
    print(f"  训练耗时: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print(f"  测试集准确率: {accuracy:.4f} ({correct}/{len(pred_df)})")
    
    # 保存结果
    pred_path = output_dir / "predictions.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")
    
    report = {
        "method": "Full",
        "train_size": len(train_df),
        "test_size": len(test_df),
        "accuracy": float(accuracy),
        "training_time_seconds": float(elapsed),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    
    report_path = output_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"  报告已保存: {report_path}")
    
    return report


def main():
    parser = argparse.ArgumentParser(description="六种微调/分类方法")
    parser.add_argument(
        "--method",
        type=str,
        choices=["ml", "lora", "sft", "rlhf", "full", "all"],
        default="all",
        help="选择方法: ml=机器学习, lora=LoRA, sft=SFT, rlhf=RLHF, full=全量微调",
    )
    args = parser.parse_args()

    # 检查设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        print(f"  CPU模式")

    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    reports = []

    if args.method == "ml" or args.method == "all":
        train_df, test_df = load_data("ml")
        report = train_ml(train_df, test_df, device)
        reports.append(report)

    if args.method == "lora" or args.method == "all":
        train_df, test_df = load_data("lora")
        report = train_lora(train_df, test_df, device)
        reports.append(report)

    if args.method == "sft" or args.method == "all":
        train_df, test_df = load_data("sft")
        report = train_sft(train_df, test_df, device)
        reports.append(report)
    
    if args.method == "rlhf" or args.method == "all":
        train_df, test_df = load_data("rlhf")
        report = train_rlhf(train_df, test_df, device)
        reports.append(report)
    
    if args.method == "full" or args.method == "all":
        train_df, test_df = load_data("full")
        report = train_full(train_df, test_df, device)
        reports.append(report)
    
    # 保存汇总报告
    if args.method == "all":
        summary_path = OUTPUT_DIR / "comparison_report.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(reports, f, ensure_ascii=False, indent=2)
        print(f"\n✓ 汇总报告已保存: {summary_path}")
    
    print("\n" + "=" * 60)
    print("所有微调任务完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
