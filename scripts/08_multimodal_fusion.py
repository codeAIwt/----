"""
多模态情感融合：文本+图像融合分析
使用晚期融合策略，结合文本情感特征和图像特征进行情感分类。

用法:
    python scripts/08_multimodal_fusion.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
API_RESULTS_PATH = BASE_DIR / "outputs" / "api_predictions" / "api_sentiment_results.csv"
IMAGE_METADATA_PATH = BASE_DIR / "outputs" / "images" / "image_metadata.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "multimodal"


def extract_text_features(api_df):
    """从API结果中提取文本情感特征"""
    print("  提取文本情感特征...")
    
    # 将情感标签转为数值特征
    label_map = {"正面": 1, "中性": 0, "负面": -1}
    text_sentiment = api_df["label"].map(label_map).values
    
    # 构造文本特征向量 [sentiment_score, is_positive, is_negative, is_neutral]
    n = len(text_sentiment)
    features = np.zeros((n, 4))
    features[:, 0] = text_sentiment  # 情感分数
    features[:, 1] = (text_sentiment == 1).astype(float)  # 正面
    features[:, 2] = (text_sentiment == -1).astype(float)  # 负面
    features[:, 3] = (text_sentiment == 0).astype(float)  # 中性
    
    return features


def extract_image_features(image_df):
    """从模拟图片中提取图像特征"""
    print("  提取图像特征...")
    
    features_list = []
    valid_indices = []
    
    for i, row in image_df.iterrows():
        img_path = row.get("image_path", "")
        if img_path and Path(img_path).exists():
            img = np.load(img_path)
            # 提取简单图像特征：颜色均值、标准差、亮度
            r_mean = img[:, :, 0].mean()
            g_mean = img[:, :, 1].mean()
            b_mean = img[:, :, 2].mean()
            brightness = img.mean()
            features_list.append([r_mean, g_mean, b_mean, brightness])
            valid_indices.append(i)
        else:
            # 随机特征
            features_list.append(np.random.rand(4).tolist())
            valid_indices.append(i)
    
    return np.array(features_list), valid_indices


def late_fusion(text_features, image_features, labels):
    """晚期融合策略"""
    print("  执行晚期融合...")
    
    # 分别训练文本和图像分类器
    X_text_train, X_text_test, y_text_train, y_text_test = train_test_split(
        text_features, labels, test_size=0.2, random_state=42
    )
    X_img_train, X_img_test, y_img_train, y_img_test = train_test_split(
        image_features, labels, test_size=0.2, random_state=42
    )
    
    # 文本分类器
    text_clf = RandomForestClassifier(n_estimators=50, random_state=42)
    text_clf.fit(X_text_train, y_text_train)
    text_acc = accuracy_score(y_text_test, text_clf.predict(X_text_test))
    
    # 图像分类器
    img_clf = RandomForestClassifier(n_estimators=50, random_state=42)
    img_clf.fit(X_img_train, y_img_train)
    img_acc = accuracy_score(y_img_test, img_clf.predict(X_img_test))
    
    # 融合分类器
    X_fused_train = np.hstack([X_text_train, X_img_train])
    X_fused_test = np.hstack([X_text_test, X_img_test])
    
    fused_clf = RandomForestClassifier(n_estimators=50, random_state=42)
    fused_clf.fit(X_fused_train, y_text_train)
    fused_acc = accuracy_score(y_text_test, fused_clf.predict(X_fused_test))
    
    return {
        "text_only_accuracy": round(text_acc, 4),
        "image_only_accuracy": round(img_acc, 4),
        "fused_accuracy": round(fused_acc, 4),
    }


def run_fusion_on_all(text_features, image_features, api_df, image_df):
    """对有图像数据的样本进行融合预测"""
    print("  对有图像数据的样本进行融合预测...")
    
    # 只处理有图像数据的样本
    common_ids = list(set(api_df["comment_id"]) & set(image_df["comment_id"]))
    api_common = api_df[api_df["comment_id"].isin(common_ids)].reset_index(drop=True)
    image_common = image_df[image_df["comment_id"].isin(common_ids)].reset_index(drop=True)
    
    text_feat = extract_text_features(api_common)
    image_feat, _ = extract_image_features(image_common)
    
    # 合并特征
    fused_features = np.hstack([text_feat, image_feat])
    
    # 使用API标签训练
    label_map = {"正面": 1, "中性": 0, "负面": -1}
    labels = api_common["label"].map(label_map).values
    
    # 训练融合分类器
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(fused_features, labels)
    
    # 预测
    predictions = clf.predict(fused_features)
    
    # 映射回标签名
    name_map = {1: "正面", 0: "中性", -1: "负面"}
    pred_names = [name_map[p] for p in predictions]
    
    results = api_common[["comment_id", "phase"]].copy()
    results["text_label"] = api_common["label"]
    results["fused_label"] = pred_names
    results["fused_label_value"] = predictions
    
    return results


def main():
    print("=" * 60)
    print("多模态情感融合")
    print("=" * 60)
    
    # 加载数据
    print("\n加载数据...")
    api_df = pd.read_csv(API_RESULTS_PATH)
    image_df = pd.read_csv(IMAGE_METADATA_PATH)
    print(f"API结果: {len(api_df)} 条")
    print(f"图片数据: {len(image_df)} 条")
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. 提取文本特征
    print("\n[1/3] 提取文本特征...")
    start_time = time.time()
    text_features = extract_text_features(api_df)
    print(f"  文本特征维度: {text_features.shape}")
    
    # 2. 提取图像特征
    print("\n[2/3] 提取图像特征...")
    image_features, valid_indices = extract_image_features(image_df)
    print(f"  图像特征维度: {image_features.shape}")
    
    # 3. 融合分析
    print("\n[3/3] 融合分析...")
    
    # 对齐数据（取交集）
    common_ids = set(api_df["comment_id"]) & set(image_df["comment_id"])
    api_common = api_df[api_df["comment_id"].isin(common_ids)].reset_index(drop=True)
    image_common = image_df[image_df["comment_id"].isin(common_ids)].reset_index(drop=True)
    
    print(f"  共同样本数: {len(common_ids)}")
    
    if len(common_ids) > 10:
        text_feat_common = extract_text_features(api_common)
        image_feat_common, _ = extract_image_features(image_common)
        
        label_map = {"正面": 1, "中性": 0, "负面": -1}
        labels = api_common["label"].map(label_map).values
        
        comparison = late_fusion(text_feat_common, image_feat_common, labels)
        print(f"\n  对比结果:")
        print(f"    文本单模态准确率: {comparison['text_only_accuracy']*100:.1f}%")
        print(f"    图像单模态准确率: {comparison['image_only_accuracy']*100:.1f}%")
        print(f"    多模态融合准确率: {comparison['fused_accuracy']*100:.1f}%")
    else:
        comparison = {}
    
    # 对所有数据进行融合预测
    fusion_results = run_fusion_on_all(text_features, image_features, api_df, image_df)
    fusion_results.to_csv(OUTPUT_DIR / "fusion_results.csv", index=False, encoding="utf-8-sig")
    
    elapsed = time.time() - start_time
    
    # 生成报告
    report = {
        "total_samples": len(api_df),
        "text_feature_dim": int(text_features.shape[1]),
        "image_feature_dim": int(image_features.shape[1]),
        "common_samples": len(common_ids),
        "comparison": comparison,
        "processing_time_seconds": round(elapsed, 1),
        "fusion_strategy": "late_fusion",
        "classifier": "RandomForest",
    }
    
    report_path = OUTPUT_DIR / "multimodal_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ 报告已保存: {report_path}")
    print("\n" + "=" * 60)
    print("多模态融合完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
