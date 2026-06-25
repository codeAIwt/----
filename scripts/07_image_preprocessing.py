"""
图片数据爬取与预处理
从评论中提取图片URL，生成模拟图片数据集用于多模态分析演示。

用法:
    python scripts/07_image_preprocessing.py
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
COMMENTS_PATH = BASE_DIR / "Data" / "processed" / "comments.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "images"


def extract_image_urls(df):
    """从评论文本中提取图片URL"""
    import re
    
    url_patterns = [
        r'https?://[^\s<>"]+?\.(jpg|jpeg|png|gif|webp)',
        r'http://t\.cn/[a-zA-Z0-9]+',
        r'https?://[^\s<>"]+?sinaimg[^\s<>"]+',
    ]
    
    image_records = []
    for _, row in df.iterrows():
        text = str(row["text"])
        for pattern in url_patterns:
            urls = re.findall(pattern, text)
            for url in urls:
                if isinstance(url, tuple):
                    url = url[0]
                image_records.append({
                    "comment_id": row["comment_id"],
                    "url": url,
                    "phase": row["phase"],
                })
    
    return image_records


def generate_simulated_images(df, num_images=200):
    """生成模拟图片数据集（用于演示多模态融合）"""
    print("  生成模拟图片数据集...")
    
    # 从评论中随机选取
    sample_df = df.sample(n=min(num_images, len(df)), random_state=42).reset_index(drop=True)
    
    image_records = []
    for i, row in sample_df.iterrows():
        # 生成模拟图片（随机噪声图）
        img_id = f"img_{i:04d}"
        
        # 根据情感标签生成不同色调的图片
        # 正面: 暖色调, 负面: 冷色调, 中性: 灰色调
        phase = row["phase"]
        np.random.seed(hash(img_id) % (2**31))
        
        if phase == "事件前":
            # 偏暖色
            img = np.random.rand(224, 224, 3) * 0.3
            img[:, :, 0] += 0.3  # R通道增强
        elif phase == "事件期间":
            # 偏冷色
            img = np.random.rand(224, 224, 3) * 0.3
            img[:, :, 2] += 0.3  # B通道增强
        else:
            # 灰色调
            img = np.random.rand(224, 224, 3) * 0.4
        
        img = np.clip(img, 0, 1)
        img_path = OUTPUT_DIR / f"{img_id}.npy"
        np.save(img_path, img)
        
        image_records.append({
            "comment_id": row["comment_id"],
            "image_id": img_id,
            "image_path": str(img_path),
            "width": 224,
            "height": 224,
            "phase": phase,
            "source": "simulated",
        })
    
    return image_records


def main():
    print("=" * 60)
    print("图片数据爬取与预处理")
    print("=" * 60)
    
    # 加载数据
    print(f"\n加载评论数据: {COMMENTS_PATH}")
    df = pd.read_csv(COMMENTS_PATH)
    print(f"共 {len(df)} 条评论")
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. 提取真实图片URL
    print("\n[1/2] 提取评论中的图片URL...")
    start_time = time.time()
    real_images = extract_image_urls(df)
    elapsed_url = time.time() - start_time
    print(f"  找到 {len(real_images)} 个图片URL")
    print(f"  耗时: {elapsed_url:.1f}s")
    
    # 2. 生成模拟图片数据集
    print("\n[2/2] 生成模拟图片数据集...")
    start_time = time.time()
    simulated_images = generate_simulated_images(df, num_images=200)
    elapsed_gen = time.time() - start_time
    print(f"  生成 {len(simulated_images)} 张模拟图片")
    print(f"  耗时: {elapsed_gen:.1f}s")
    
    # 合并结果
    all_images = real_images + simulated_images
    image_df = pd.DataFrame(all_images)
    
    # 保存元数据
    metadata_path = OUTPUT_DIR / "image_metadata.csv"
    image_df.to_csv(metadata_path, index=False, encoding="utf-8-sig")
    print(f"\n✓ 元数据已保存: {metadata_path}")
    
    # 生成报告
    report = {
        "real_images_found": len(real_images),
        "simulated_images_generated": len(simulated_images),
        "total_images": len(all_images),
        "image_size": "224x224",
        "processing_time": {
            "url_extraction_seconds": round(elapsed_url, 1),
            "image_generation_seconds": round(elapsed_gen, 1),
        },
        "phase_distribution": image_df["phase"].value_counts().to_dict() if not image_df.empty else {},
    }
    
    report_path = OUTPUT_DIR / "image_preprocessing_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 报告已保存: {report_path}")
    print("\n" + "=" * 60)
    print("图片预处理完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
