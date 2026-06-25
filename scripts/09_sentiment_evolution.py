"""
舆情热点追踪与情感演化分析
时间序列情感分析、热点话题识别、传播规律分析。

用法:
    python scripts/09_sentiment_evolution.py
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
COMMENTS_PATH = BASE_DIR / "Data" / "processed" / "comments.csv"
API_RESULTS_PATH = BASE_DIR / "outputs" / "api_predictions" / "api_sentiment_results.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "evolution"


def time_series_analysis(df, api_df):
    """时间序列情感分析"""
    print("\n[1/3] 时间序列情感分析...")
    
    # 合并数据
    merged = df.merge(api_df[["comment_id", "label", "label_value"]], on="comment_id")
    merged["time"] = pd.to_datetime(merged["time"])
    
    # 按日聚合
    merged["date"] = merged["time"].dt.date
    daily = merged.groupby("date").agg(
        count=("comment_id", "count"),
        avg_sentiment=("label_value", "mean"),
        positive_ratio=("label", lambda x: (x == "正面").mean()),
        negative_ratio=("label", lambda x: (x == "负面").mean()),
        neutral_ratio=("label", lambda x: (x == "中性").mean()),
    ).reset_index()
    
    daily["date"] = daily["date"].astype(str)
    
    # 识别情感转折点
    daily["sentiment_change"] = daily["avg_sentiment"].diff()
    turning_points = daily[daily["sentiment_change"].abs() > 0.3]
    
    print(f"  时间跨度: {daily['date'].min()} ~ {daily['date'].max()}")
    print(f"  转折点数量: {len(turning_points)}")
    
    return daily, turning_points


def topic_analysis(df, api_df):
    """热点话题识别"""
    print("\n[2/3] 热点话题识别...")
    
    try:
        import jieba
        from collections import Counter
        
        # 停用词
        stop_words = set(["的", "了", "在", "是", "我", "有", "和", "就", "不", "人",
                          "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
                          "你", "会", "着", "没有", "看", "好", "自己", "这", "他", "她",
                          "吗", "啊", "呢", "吧", "嗯", "哦", "哈", "么", "什么", "怎么",
                          "可以", "还", "对", "但", "与", "而", "或", "等", "被", "把",
                          "让", "给", "从", "向", "于", "以", "及", "其", "之", "为"])
        
        phase_topics = {}
        
        for phase in ["事件前", "事件期间", "事件后"]:
            phase_df = df[df["phase"] == phase]
            if phase_df.empty:
                continue
            
            # 分词并统计
            all_words = []
            for text in phase_df["text"]:
                words = jieba.cut(str(text))
                for w in words:
                    w = w.strip()
                    if len(w) >= 2 and w not in stop_words and not re.match(r'^[\d\s]+$', w):
                        all_words.append(w)
            
            word_freq = Counter(all_words).most_common(20)
            phase_topics[phase] = [{"word": w, "freq": f} for w, f in word_freq]
            
            print(f"  {phase}: Top5 = {[w for w, _ in word_freq[:5]]}")
        
        return phase_topics
        
    except Exception as e:
        print(f"  ⚠ 话题分析失败: {e}")
        return {}


def propagation_analysis(df, api_df):
    """传播规律分析"""
    print("\n[3/3] 传播规律分析...")
    
    merged = df.merge(api_df[["comment_id", "label", "label_value"]], on="comment_id")
    
    # 点赞数与情感的关系
    likes_by_sentiment = merged.groupby("label")["likes"].agg(["mean", "median", "max"]).to_dict()
    
    # 高影响力评论（点赞数Top10）
    top_comments = merged.nlargest(10, "likes")[["comment_id", "text", "likes", "label", "phase"]].copy()
    top_comments["text"] = top_comments["text"].str[:100]
    
    # 各平台分布（本案例仅微博）
    platform_dist = merged["platform"].value_counts().to_dict()
    
    print(f"  高影响力评论: {len(top_comments)} 条")
    print(f"  正面评论平均点赞: {likes_by_sentiment.get('正面', {}).get('mean', 0):.0f}")
    print(f"  负面评论平均点赞: {likes_by_sentiment.get('负面', {}).get('mean', 0):.0f}")
    
    return {
        "likes_by_sentiment": {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in likes_by_sentiment.items()},
        "top_comments": top_comments.to_dict("records"),
        "platform_distribution": platform_dist,
    }


def main():
    print("=" * 60)
    print("舆情热点追踪与情感演化分析")
    print("=" * 60)
    
    # 加载数据
    print("\n加载数据...")
    df = pd.read_csv(COMMENTS_PATH)
    api_df = pd.read_csv(API_RESULTS_PATH)
    print(f"评论数据: {len(df)} 条")
    print(f"API结果: {len(api_df)} 条")
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    start_time = time.time()
    
    # 1. 时间序列分析
    daily_stats, turning_points = time_series_analysis(df, api_df)
    daily_stats.to_csv(OUTPUT_DIR / "daily_sentiment.csv", index=False, encoding="utf-8-sig")
    
    # 2. 热点话题
    phase_topics = topic_analysis(df, api_df)
    
    # 3. 传播规律
    propagation = propagation_analysis(df, api_df)
    
    elapsed = time.time() - start_time
    
    # 生成报告
    report = {
        "processing_time_seconds": round(elapsed, 1),
        "time_series": {
            "date_range": [str(daily_stats["date"].min()), str(daily_stats["date"].max())],
            "total_days": len(daily_stats),
            "turning_points_count": len(turning_points),
        },
        "phase_topics": phase_topics,
        "propagation": propagation,
        "phase_sentiment_summary": {},
    }
    
    # 各阶段情感汇总
    merged = df.merge(api_df[["comment_id", "label"]], on="comment_id")
    for phase in ["事件前", "事件期间", "事件后"]:
        phase_df = merged[merged["phase"] == phase]
        if phase_df.empty:
            continue
        dist = phase_df["label"].value_counts().to_dict()
        total = len(phase_df)
        report["phase_sentiment_summary"][phase] = {
            "total": total,
            "distribution": dist,
            "positive_ratio": round(dist.get("正面", 0) / total * 100, 1),
            "negative_ratio": round(dist.get("负面", 0) / total * 100, 1),
            "neutral_ratio": round(dist.get("中性", 0) / total * 100, 1),
        }
    
    report_path = OUTPUT_DIR / "evolution_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ 报告已保存: {report_path}")
    print(f"总耗时: {elapsed:.1f}s")
    print("\n" + "=" * 60)
    print("情感演化分析完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
