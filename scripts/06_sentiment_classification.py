"""
情感分类与建模：词典匹配法、机器学习分类法、大模型微调法
三种方法对评论进行情感分类，并与API结果对比。

用法:
    python scripts/06_sentiment_classification.py
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
COMMENTS_PATH = BASE_DIR / "Data" / "processed" / "comments.csv"
API_RESULTS_PATH = BASE_DIR / "outputs" / "api_predictions" / "api_sentiment_results.csv"
LABELED_PATH = BASE_DIR / "Data" / "processed" / "labeled.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "classification"

# 内置情感词典（针对"鹅腿阿姨"案例定制 + 通用情感词）
POSITIVE_WORDS = set([
    "好吃", "支持", "喜欢", "赞", "棒", "辛苦", "不容易", "感动", "温暖", "朴实",
    "善良", "努力", "诚信", "真诚", "优秀", "完美", "开心", "幸福", "快乐", "满意",
    "精彩", "厉害", "牛", "强", "好", "爱", "美", "香", "甜", "赞", "顶", "哈",
    "哈哈", "推荐", "值得", "不错", "优秀", "出色", "亲切", "实惠", "良心", "靠谱",
    "热情", "耐心", "贴心", "方便", "干净", "新鲜", "划算", "便宜", "划算", "惊喜",
    "期待", "激动", "兴奋", "欣慰", "感激", "佩服", "敬佩", "尊重", "佩服", "肯定",
    "认可", "表扬", "鼓励", "祝福", "加油", "奋斗", "拼搏", "坚持", "勇敢", "坚强",
])

NEGATIVE_WORDS = set([
    "骗", "假", "举报", "批评", "应该管", "违规", "不应该", "丢人", "恶心", "讨厌",
    "质疑", "违法", "垃圾", "差", "烂", "坑", "黑", "坑人", "骗人", "欺诈", "虚假",
    "失望", "愤怒", "生气", "恼火", "气愤", "无语", "可笑", "荒唐", "离谱", "过分",
    "恶劣", "卑鄙", "无耻", "恶心", "讨厌", "烦", "臭", "脏", "乱", "糟", "坏",
    "问题", "缺陷", "不足", "错误", "失败", "糟糕", "遗憾", "可惜", "遗憾", "痛心",
    "担忧", "焦虑", "恐惧", "害怕", "紧张", "压力", "困扰", "烦恼", "郁闷", "沮丧",
    "曝光", "举报", "投诉", "维权", "退款", "赔偿", "处罚", "罚款", "整改", "查处",
])

NEGATION_WORDS = set(["不", "没", "无", "非", "莫", "弗", "勿", "毋", "未", "否", "别", "没有", "不是"])


def load_data():
    """加载数据"""
    df = pd.read_csv(COMMENTS_PATH)
    api_df = pd.read_csv(API_RESULTS_PATH)
    return df, api_df


# ========== 方法1: 词典匹配法 ==========
def lexicon_classify(text):
    """基于情感词典的单条评论分类"""
    if not isinstance(text, str):
        return 0, "中性"
    
    pos_count = 0
    neg_count = 0
    
    for word in POSITIVE_WORDS:
        if word in text:
            # 检查前面是否有否定词
            idx = text.find(word)
            prefix = text[max(0, idx-2):idx]
            if any(neg in prefix for neg in NEGATION_WORDS):
                neg_count += 1  # 否定+正面 = 负面
            else:
                pos_count += 1
    
    for word in NEGATIVE_WORDS:
        if word in text:
            idx = text.find(word)
            prefix = text[max(0, idx-2):idx]
            if any(neg in prefix for neg in NEGATION_WORDS):
                pos_count += 1  # 否定+负面 = 正面
            else:
                neg_count += 1
    
    if pos_count > neg_count:
        return 1, "正面"
    elif neg_count > pos_count:
        return -1, "负面"
    else:
        return 0, "中性"


def run_lexicon_method(df):
    """词典匹配法"""
    print("\n[1/3] 词典匹配法...")
    start_time = time.time()
    
    results = []
    for _, row in df.iterrows():
        label_val, label_name = lexicon_classify(row["text"])
        results.append({
            "comment_id": row["comment_id"],
            "label": label_val,
            "label_name": label_name,
            "phase": row["phase"],
        })
    
    result_df = pd.DataFrame(results)
    elapsed = time.time() - start_time
    
    print(f"  ✓ 完成！耗时: {elapsed:.1f}s")
    print(f"  分布: {result_df['label_name'].value_counts().to_dict()}")
    
    return result_df, elapsed


# ========== 方法2: 机器学习分类法 ==========
def run_ml_method(df, labeled_df):
    """机器学习分类法（SVM + NB + RF）"""
    print("\n[2/3] 机器学习分类法...")
    start_time = time.time()
    
    # 准备训练数据
    train_texts = labeled_df["text"].tolist()
    # 将 {-1, 0, 1} 映射到 {0, 1, 2}
    label_map = {-1: 0, 0: 1, 1: 2}
    name_map = {0: "负面", 1: "中性", 2: "正面"}
    train_labels = [label_map[l] for l in labeled_df["label"].tolist()]
    
    # TF-IDF特征
    vectorizer = TfidfVectorizer(max_features=500, token_pattern=r"(?u)\b\w+\b")
    X_train = vectorizer.fit_transform(train_texts)
    y_train = np.array(train_labels)
    
    # 对全部评论进行预测
    test_texts = df["text"].tolist()
    X_test = vectorizer.transform(test_texts)
    
    models = {
        "SVM": LinearSVC(max_iter=1000, random_state=42),
        "NaiveBayes": MultinomialNB(),
        "RandomForest": RandomForestClassifier(n_estimators=50, random_state=42),
    }
    
    all_results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        results = []
        for i, pred in enumerate(preds):
            results.append({
                "comment_id": df.iloc[i]["comment_id"],
                "label": pred,
                "label_name": name_map[pred],
                "phase": df.iloc[i]["phase"],
            })
        all_results[name] = pd.DataFrame(results)
        
        dist = {name_map[k]: v for k, v in zip(*np.unique(preds, return_counts=True))}
        print(f"  {name}: {dist}")
    
    elapsed = time.time() - start_time
    print(f"  ✓ 完成！耗时: {elapsed:.1f}s")
    
    return all_results, elapsed


# ========== 方法3: 大模型微调法（使用已有LoRA adapter） ==========
def run_lora_method(df):
    """大模型微调法推理"""
    print("\n[3/3] 大模型微调法（LoRA推理）...")
    start_time = time.time()
    
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        model_dir = BASE_DIR / "bert-base-chinese"
        adapter_dir = BASE_DIR / "outputs" / "adapter"
        
        if not adapter_dir.exists():
            print("  ⚠ LoRA adapter不存在，跳过")
            return None, 0
        
        # 加载模型
        print("  加载模型...")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, num_labels=3, ignore_mismatched_sizes=True
        )
        model = PeftModel.from_pretrained(base_model, adapter_dir)
        model.eval()
        
        # 批量推理
        id_to_label = {0: -1, 1: 0, 2: 1}
        id_to_name = {0: "负面", 1: "中性", 2: "正面"}
        
        texts = df["text"].tolist()
        results = []
        batch_size = 64
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i+batch_size]
                inputs = tokenizer(batch, truncation=True, max_length=128,
                                   padding=True, return_tensors="pt")
                outputs = model(**inputs)
                preds = outputs.logits.argmax(-1).numpy()
                probs = torch.softmax(outputs.logits, dim=-1).numpy()
                
                for j, pred in enumerate(preds):
                    results.append({
                        "comment_id": df.iloc[i+j]["comment_id"],
                        "label": id_to_label[pred],
                        "label_name": id_to_name[pred],
                        "phase": df.iloc[i+j]["phase"],
                        "confidence": float(probs[j][pred]),
                    })
        
        result_df = pd.DataFrame(results)
        elapsed = time.time() - start_time
        
        print(f"  ✓ 完成！耗时: {elapsed:.1f}s")
        print(f"  分布: {result_df['label_name'].value_counts().to_dict()}")
        
        return result_df, elapsed
        
    except Exception as e:
        print(f"  ⚠ LoRA推理失败: {e}")
        elapsed = time.time() - start_time
        return None, elapsed


# ========== 对比分析 ==========
def compare_with_api(api_df, method_results):
    """与API结果对比"""
    comparisons = {}
    
    for method_name, result_df in method_results.items():
        if result_df is None or result_df.empty:
            continue
        
        # 重命名result_df的label_name列,避免冲突
        result_df_renamed = result_df.rename(columns={"label_name": f"label_name_{method_name}"})
        
        # 对齐数据
        merged = api_df.merge(
            result_df_renamed[["comment_id", f"label_name_{method_name}"]],
            on="comment_id"
        )
        
        if merged.empty:
            continue
        
        # 计算一致率
        agreement = (merged["label"] == merged[f"label_name_{method_name}"]).mean()
        
        comparisons[method_name] = {
            "agreement_rate": round(float(agreement), 4),
            "total_compared": len(merged),
            "distribution": result_df["label_name"].value_counts().to_dict(),
        }
    
    return comparisons


def main():
    print("=" * 60)
    print("情感分类与建模")
    print("=" * 60)
    
    # 加载数据
    print("\n加载数据...")
    df, api_df = load_data()
    labeled_df = pd.read_csv(LABELED_PATH)
    print(f"评论数据: {len(df)} 条")
    print(f"API结果: {len(api_df)} 条")
    print(f"标注数据: {len(labeled_df)} 条")
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 方法1: 词典匹配法
    lexicon_df, lexicon_time = run_lexicon_method(df)
    lexicon_df.to_csv(OUTPUT_DIR / "lexicon_results.csv", index=False, encoding="utf-8-sig")
    
    # 方法2: 机器学习分类法
    ml_results, ml_time = run_ml_method(df, labeled_df)
    for name, result_df in ml_results.items():
        result_df.to_csv(OUTPUT_DIR / f"ml_{name}_results.csv", index=False, encoding="utf-8-sig")
    
    # 方法3: 大模型微调法
    lora_df, lora_time = run_lora_method(df)
    if lora_df is not None:
        lora_df.to_csv(OUTPUT_DIR / "lora_results.csv", index=False, encoding="utf-8-sig")
    
    # 对比分析
    print("\n" + "=" * 60)
    print("与API结果对比分析")
    print("=" * 60)
    
    all_method_results = {"词典匹配法": lexicon_df}
    for name, result_df in ml_results.items():
        all_method_results[f"ML_{name}"] = result_df
    if lora_df is not None:
        all_method_results["LoRA微调"] = lora_df
    
    comparisons = compare_with_api(api_df, all_method_results)
    
    for method, comp in comparisons.items():
        print(f"\n  {method}:")
        print(f"    与API一致率: {comp['agreement_rate']*100:.1f}%")
        print(f"    分布: {comp['distribution']}")
    
    # 生成报告
    report = {
        "methods": {
            "词典匹配法": {"time_seconds": round(lexicon_time, 1)},
            "机器学习分类法": {"time_seconds": round(ml_time, 1), "models": list(ml_results.keys())},
            "大模型微调法": {"time_seconds": round(lora_time, 1), "available": lora_df is not None},
        },
        "comparisons_with_api": comparisons,
    }
    
    report_path = OUTPUT_DIR / "classification_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ 报告已保存: {report_path}")
    print("\n" + "=" * 60)
    print("分类完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
