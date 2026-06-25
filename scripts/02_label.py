"""
标注辅助：精选 10 条评论 + 人工标注情感标签
支持交互模式和自动模式。

用法:
    python scripts/02_label.py          # 交互模式
    python scripts/02_label.py --auto   # 自动模式（基于高赞 + 多样性启发式选取）
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "Data" / "processed" / "comments.csv"
OUTPUT_DIR = BASE_DIR / "Data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "labeled.csv"

# 情感标签映射
LABEL_MAP = {
    "1": ("正面", 1),
    "p": ("正面", 1),
    "-1": ("负面", -1),
    "n": ("负面", -1),
    "0": ("中性", 0),
    "z": ("中性", 0),
}

LABEL_DISPLAY = {1: "正面", -1: "负面", 0: "中性"}

# 目标标签分布
TARGET_COUNT = {1: 4, -1: 3, 0: 3}  # 正面4 / 负面3 / 中性3


def select_candidates(df: pd.DataFrame, n_candidates: int = 30) -> pd.DataFrame:
    """分层筛选候选评论"""
    candidates = []

    for phase in ["事件前", "事件期间", "事件后"]:
        phase_df = df[df["phase"] == phase]
        if phase_df.empty:
            continue

        # 按点赞数排序，取前 10 条高赞
        top_likes = phase_df.nlargest(10, "likes")
        candidates.append(top_likes)

        # 按长度分层：短(< 20字)、中(20-80字)、长(> 80字)
        for length_range, label in [((0, 20), "短"), ((20, 80), "中"), ((80, 500), "长")]:
            length_df = phase_df[
                phase_df["text"].str.len().between(length_range[0], length_range[1], inclusive="left")
            ]
            if not length_df.empty:
                # 每个长度段取 3 条点赞最高的
                length_top = length_df.nlargest(3, "likes")
                candidates.append(length_top)

    # 合并去重
    result = pd.concat(candidates).drop_duplicates(subset=["comment_id"])

    # 如果候选不足，随机补充
    if len(result) < n_candidates:
        remaining = df[~df["comment_id"].isin(result["comment_id"])]
        supplement = remaining.sample(n=min(n_candidates - len(result), len(remaining)), random_state=42)
        result = pd.concat([result, supplement])

    return result.head(n_candidates).reset_index(drop=True)


def show_comment(idx: int, row: pd.Series, total: int):
    """显示单条评论信息"""
    print(f"\n{'='*60}")
    print(f"评论 [{idx+1}/{total}]")
    print(f"{'='*60}")
    print(f"  事件阶段: {row['phase']}")
    print(f"  点赞数:   {row['likes']}")
    print(f"  长度:     {len(row['text'])} 字")
    print(f"  内容:     {row['text'][:200]}")
    if len(row["text"]) > 200:
        print(f"  ... (已截断，共 {len(row['text'])} 字)")


def interactive_label(candidates: pd.DataFrame) -> pd.DataFrame:
    """交互模式：逐条展示，人工标注"""
    labeled = []
    current_label_count = {1: 0, -1: 0, 0: 0}
    total_needed = sum(TARGET_COUNT.values())

    print(f"\n目标: 标注 {total_needed} 条评论")
    print(f"  正面(1/p): {TARGET_COUNT[1]} 条")
    print(f"  负面(-1/n): {TARGET_COUNT[-1]} 条")
    print(f"  中性(0/z): {TARGET_COUNT[0]} 条")
    print(f"  跳过(s): 跳过当前评论")
    print(f"  退出(q): 退出标注")

    for idx, row in candidates.iterrows():
        if len(labeled) >= total_needed:
            break

        show_comment(idx, row, len(candidates))

        # 显示当前进度
        progress = ", ".join(
            f"{LABEL_DISPLAY[k]}: {current_label_count[k]}/{TARGET_COUNT[k]}"
            for k in [1, -1, 0]
        )
        print(f"\n  进度: {progress}")
        print(f"  输入标签 (1/p=正面, -1/n=负面, 0/z=中性, s=跳过, q=退出): ", end="")

        while True:
            choice = input().strip().lower()

            if choice == "q":
                print("退出标注。")
                return pd.DataFrame(labeled)

            if choice == "s":
                print("  → 已跳过")
                break

            if choice in LABEL_MAP:
                label_name, label_val = LABEL_MAP[choice]

                # 检查是否已达到该类别目标数量
                if current_label_count[label_val] >= TARGET_COUNT[label_val]:
                    print(f"  ⚠ {label_name}已达目标数({TARGET_COUNT[label_val]})，请选择其他标签或跳过")
                    print(f"  输入标签: ", end="")
                    continue

                labeled.append({
                    "text": row["text"],
                    "label": label_val,
                    "label_name": label_name,
                    "phase": row["phase"],
                    "likes": row["likes"],
                    "comment_id": row["comment_id"],
                })
                current_label_count[label_val] += 1
                print(f"  → 标注为: {label_name}")
                break
            else:
                print(f"  无效输入，请重新输入 (1/p, -1/n, 0/z, s, q): ", end="")

    return pd.DataFrame(labeled)


def auto_label(candidates: pd.DataFrame) -> pd.DataFrame:
    """自动模式：基于启发式规则自动标注（用于快速测试）"""
    print("\n自动模式：基于关键词启发式标注（仅供参考，建议人工复核）")

    # 正面关键词
    positive_kw = ["好吃", "支持", "喜欢", "赞", "棒", "辛苦", "不容易", "感动", "温暖", "朴实", "善良", "努力"]
    # 负面关键词
    negative_kw = ["骗", "假", "举报", "批评", "应该管", "违规", "不应该", "丢人", "恶心", "讨厌", "质疑", "违法"]

    labeled = []
    current_count = {1: 0, -1: 0, 0: 0}

    # 先尝试标注正面
    for _, row in candidates[candidates["likes"] > 50].iterrows():
        if len(labeled) >= 10:
            break
        text = row["text"]
        score = sum(1 for kw in positive_kw if kw in text) - sum(1 for kw in negative_kw if kw in text)

        if score > 0 and current_count[1] < TARGET_COUNT[1]:
            labeled.append({"text": text, "label": 1, "label_name": "正面", "phase": row["phase"], "likes": row["likes"], "comment_id": row["comment_id"]})
            current_count[1] += 1
        elif score < 0 and current_count[-1] < TARGET_COUNT[-1]:
            labeled.append({"text": text, "label": -1, "label_name": "负面", "phase": row["phase"], "likes": row["likes"], "comment_id": row["comment_id"]})
            current_count[-1] += 1
        elif score == 0 and current_count[0] < TARGET_COUNT[0]:
            labeled.append({"text": text, "label": 0, "label_name": "中性", "phase": row["phase"], "likes": row["likes"], "comment_id": row["comment_id"]})
            current_count[0] += 1

    # 补充剩余名额
    for _, row in candidates.iterrows():
        if len(labeled) >= 10:
            break
        if row["comment_id"] in [l["comment_id"] for l in labeled]:
            continue
        text = row["text"]
        # 找缺哪个类别，优先补中性
        for target_label in [0, 1, -1]:
            if current_count[target_label] < TARGET_COUNT[target_label]:
                labeled.append({"text": text, "label": target_label, "label_name": LABEL_DISPLAY[target_label], "phase": row["phase"], "likes": row["likes"], "comment_id": row["comment_id"]})
                current_count[target_label] += 1
                break

    return pd.DataFrame(labeled)


def main():
    parser = argparse.ArgumentParser(description="标注辅助脚本")
    parser.add_argument("--auto", action="store_true", help="自动模式（启发式标注）")
    args = parser.parse_args()

    # 读取数据
    print(f"读取清洗后数据: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH)
    print(f"共 {len(df)} 条评论")

    # 筛选候选
    candidates = select_candidates(df, n_candidates=30)
    print(f"筛选候选: {len(candidates)} 条")

    # 标注
    if args.auto:
        labeled_df = auto_label(candidates)
    else:
        labeled_df = interactive_label(candidates)

    if labeled_df.empty:
        print("未标注任何数据。")
        sys.exit(1)

    # 保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labeled_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    # 输出统计
    print(f"\n标注完成: {len(labeled_df)} 条")
    print(f"已保存到: {OUTPUT_PATH}")
    print(f"\n标签分布:")
    for label, count in labeled_df["label"].value_counts().items():
        print(f"  {LABEL_DISPLAY[label]}: {count} 条")

    # 显示标注内容
    print(f"\n标注内容预览:")
    for _, row in labeled_df.iterrows():
        print(f"  [{row['label_name']}] ({row['phase']}, {row['likes']}赞) {row['text'][:60]}...")


if __name__ == "__main__":
    main()
