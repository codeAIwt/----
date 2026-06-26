"""
为四种微调方法准备训练集和测试集
从API识别结果中选择数据，确保训练集和测试集不重叠

用法:
    python scripts/11_prepare_finetuning_data.py
"""

import json
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
API_RESULTS_PATH = BASE_DIR / "outputs" / "api_predictions" / "api_sentiment_results.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "finetuning_data"


def prepare_data():
    """准备微调数据"""
    print("=" * 60)
    print("准备微调数据")
    print("=" * 60)
    
    # 加载原始评论和API结果
    print("\n加载数据...")
    comments_path = BASE_DIR / "Data" / "processed" / "comments.csv"
    comments_df = pd.read_csv(comments_path)
    api_df = pd.read_csv(API_RESULTS_PATH)
    
    # 合并文本和标签
    print("合并文本和标签...")
    merged_df = comments_df.merge(
        api_df[["comment_id", "label", "label_value"]],
        on="comment_id",
        how="inner"
    )
    
    print(f"总样本数: {len(merged_df)}")
    print(f"标签分布: {merged_df['label'].value_counts().to_dict()}")
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 为每种方法准备数据
    methods = {
        "ml": {"train_size": 1500, "description": "机器学习分类（中等样本）"},
        "lora": {"train_size": 500, "description": "LoRA微调（小样本）"},
        "sft": {"train_size": 1000, "description": "SFT监督微调（中等样本）"},
        "rlhf": {"train_size": 800, "description": "RLHF强化学习（中等样本）"},
        "full": {"train_size": 2000, "description": "全量微调（大样本）"},
    }
    
    data_info = {}
    
    for method_name, config in methods.items():
        print(f"\n[{method_name.upper()}] {config['description']}")
        print(f"  训练集大小: {config['train_size']}")
        
        # 分层抽样，确保各类别比例一致
        train_df, test_df = train_test_split(
            merged_df,
            train_size=config['train_size'],
            stratify=merged_df['label'],
            random_state=42
        )
        
        # 保存训练集
        train_path = OUTPUT_DIR / f"{method_name}_train.csv"
        train_df.to_csv(train_path, index=False, encoding="utf-8-sig")
        
        # 保存测试集
        test_path = OUTPUT_DIR / f"{method_name}_test.csv"
        test_df.to_csv(test_path, index=False, encoding="utf-8-sig")
        
        # 统计信息
        train_dist = train_df['label'].value_counts().to_dict()
        test_dist = test_df['label'].value_counts().to_dict()
        
        print(f"  训练集分布: {train_dist}")
        print(f"  测试集分布: {test_dist}")
        print(f"  训练集保存: {train_path}")
        print(f"  测试集保存: {test_path}")
        
        data_info[method_name] = {
            "train_size": len(train_df),
            "test_size": len(test_df),
            "train_distribution": train_dist,
            "test_distribution": test_dist,
            "train_path": str(train_path),
            "test_path": str(test_path),
        }
    
    # 保存数据准备报告
    report_path = OUTPUT_DIR / "data_preparation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(data_info, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ 数据准备报告已保存: {report_path}")
    print("\n" + "=" * 60)
    print("数据准备完成！")
    print("=" * 60)
    
    return data_info


if __name__ == "__main__":
    prepare_data()
