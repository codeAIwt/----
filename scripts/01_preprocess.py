"""
数据预处理：xlsx → CSV，清洗去重
将原始 xlsx 文件转为清洗后的 CSV，去除无意义内容并去重。
"""

import re
import sys
from pathlib import Path

import pandas as pd

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
XLSX_PATH = BASE_DIR / "Data" / "鹅腿阿姨事件2_未清洗.xlsx"
OUTPUT_DIR = BASE_DIR / "Data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "comments.csv"


def clean_text(text: str) -> str:
    """清洗单条评论文本"""
    if not isinstance(text, str):
        return ""
    # 去除零宽字符（零宽空格、零宽连接符等）
    text = re.sub(r"[​-‏‪-‮⁠-⁯]", "", text)
    # 去除 HTML 实体残留（如 &#xe627;）
    text = re.sub(r"&#x[0-9a-fA-F]+;", "", text)
    # 去除微博特有的 "展开 c" 截断标记
    text = re.sub(r"\s*展开\s*c?\s*$", "", text)
    # 去除首尾空白
    text = text.strip()
    return text


def preprocess():
    """主预处理流程"""
    print(f"读取文件: {XLSX_PATH}")
    df = pd.read_excel(XLSX_PATH)
    original_count = len(df)
    print(f"原始数据: {original_count} 条")

    # 重命名列（统一英文）
    df.columns = ["comment_id", "text", "platform", "time", "likes", "phase"]

    # 1. 文本清洗
    df["text"] = df["text"].apply(clean_text)

    # 2. 过滤空文本和超短文本（< 3 字符）
    before_filter = len(df)
    df = df[df["text"].str.len() >= 3].copy()
    filtered_short = before_filter - len(df)

    # 3. 去除完全重复的文本（保留点赞数最高的版本）
    before_dedup = len(df)
    df = df.sort_values("likes", ascending=False).drop_duplicates(subset=["text"], keep="first")
    duplicates_removed = before_dedup - len(df)

    # 4. 按时间排序
    df = df.sort_values("time").reset_index(drop=True)

    final_count = len(df)
    print(f"\n清洗统计:")
    print(f"  过滤短文本: {filtered_short} 条")
    print(f"  去除重复: {duplicates_removed} 条")
    print(f"  最终保留: {final_count} 条（原始 {original_count} 条）")

    # 按事件阶段分布
    print(f"\n事件阶段分布:")
    for phase, count in df["phase"].value_counts().items():
        print(f"  {phase}: {count} 条 ({count/final_count*100:.1f}%)")

    # 文本长度统计
    lengths = df["text"].str.len()
    print(f"\n文本长度统计:")
    print(f"  最短: {lengths.min()} 字")
    print(f"  最长: {lengths.max()} 字")
    print(f"  中位数: {lengths.median():.0f} 字")
    print(f"  平均值: {lengths.mean():.1f} 字")

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\n已保存到: {OUTPUT_PATH}")

    return df


if __name__ == "__main__":
    df = preprocess()
