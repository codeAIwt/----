"""
基于 DashScope API (qwen3-vl-32b-thinking) 的情感分析 Agent
直接调用大模型对全部评论进行情感分类，输出独立分析结果。

用法:
    python scripts/04_api_sentiment.py              # 全部评论批量分析
    python scripts/04_api_sentiment.py --sample 100 # 仅分析前 100 条（快速验证）
    python scripts/04_api_sentiment.py --resume     # 断点续跑
"""

import argparse
import csv
import json
import os
import sys
import time
import re
from pathlib import Path
from typing import Optional

import httpx
import pandas as pd


def load_env_file(env_path: Path) -> None:
    """手动加载 .env 文件（避免 python-dotenv 依赖）"""
    if not env_path.exists():
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip("\"'")
                os.environ.setdefault(key, value)


# 加载 .env 文件
BASE_DIR = Path(__file__).resolve().parent.parent
load_env_file(BASE_DIR / ".env")

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
COMMENTS_PATH = BASE_DIR / "Data" / "processed" / "comments.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "api_predictions"
OUTPUT_PATH = OUTPUT_DIR / "api_sentiment_results.csv"
RESUME_PATH = OUTPUT_DIR / "api_sentiment_results.csv"

# DashScope 配置
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = os.environ.get(
    "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
MODEL_NAME = "qwen-turbo"  # 默认使用 qwen-turbo（最快最便宜，适合批量情感分类）

# 标签映射
LABEL_MAP = {"正面": 1, "中性": 0, "负面": -1}

# 系统提示词
SYSTEM_PROMPT = """你是一个专业的情感分析专家，擅长分析中文社交媒体评论的情感倾向。

## 任务
对给定的评论进行情感分类，分为三类：正面、中性、负面。

## 分类标准
- **正面**：表达支持、赞同、喜欢、赞扬、同情、感动等积极情感
- **中性**：客观陈述、事实描述、无明显情感倾向、提问等
- **负面**：表达批评、反对、质疑、不满、愤怒、讽刺等消极情感

## 输出格式
请逐行输出分析结果，每行格式为：序号|情感标签|分析理由
例如：
1|正面|表达对产品的喜爱
2|中性|客观陈述事实
3|负面|表达不满和批评

请严格按照格式输出，不要添加其他文字。"""


def call_api(messages: list[dict], max_retries: int = 3) -> Optional[dict]:
    """调用 DashScope OpenAI 兼容 API"""
    url = f"{DASHSCOPE_BASE_URL}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
    }

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 8192,  # 足够容纳批量输出的 JSON
        "temperature": 0.1,  # 低温度保证输出稳定
    }

    for attempt in range(max_retries):
        try:
            resp = httpx.post(url, json=payload, headers=headers, timeout=120.0)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return {"content": content, "usage": data.get("usage", {})}
        except Exception as e:
            print(f"  API 调用失败 (尝试 {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    return None


def parse_json_response(content: str) -> Optional[dict]:
    """从模型回复中提取 JSON"""
    # 尝试提取 JSON 块
    json_match = re.search(r"\{[^{}]*\}", content, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    # 尝试直接解析
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def batch_comments(comments_df: pd.DataFrame, batch_size: int = 10) -> list[list[dict]]:
    """将评论按批次分组"""
    batches = []
    for i in range(0, len(comments_df), batch_size):
        batch = []
        for j in range(i, min(i + batch_size, len(comments_df))):
            row = comments_df.iloc[j]
            batch.append({
                "idx": j,
                "comment_id": row["comment_id"],
                "text": str(row["text"])[:500],  # 截断过长文本
                "phase": row["phase"],
            })
        batches.append(batch)
    return batches


def build_batch_prompt(batch: list[dict]) -> str:
    """构建批量分析的提示词"""
    user_prompt = f"请对以下 {len(batch)} 条评论进行情感分析。\n\n"
    for item in batch:
        user_prompt += f"--- 评论 {item['idx']} ---\n"
        user_prompt += f"事件阶段: {item['phase']}\n"
        user_prompt += f"评论内容: {item['text']}\n\n"

    user_prompt += (
        "请逐行输出分析结果，每行格式为：序号|情感标签|分析理由\n"
        "其中序号为评论的 idx 值，情感标签为 正面/中性/负面。\n"
        "请严格按照格式输出，不要添加其他文字。"
    )
    return user_prompt


def parse_batch_response(content: str) -> Optional[list[dict]]:
    """解析批量分析的文本回复"""
    results = []
    for line in content.strip().split("\n"):
        line = line.strip()
        if not line or "|" not in line:
            continue
        parts = line.split("|", 2)
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0].strip())
        except ValueError:
            continue
        label = parts[1].strip()
        reason = parts[2].strip() if len(parts) > 2 else ""
        if label not in LABEL_MAP:
            continue
        results.append({
            "idx": idx,
            "label": label,
            "label_value": LABEL_MAP[label],
            "reason": reason,
        })
    return results if results else None


def analyze_batch(batch: list[dict]) -> list[dict]:
    """对一批评论进行 API 分析"""
    user_prompt = build_batch_prompt(batch)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    result = call_api(messages)
    if result is None:
        print(f"  ⚠ API 调用失败，使用默认值")
        return [
            {
                "idx": item["idx"],
                "comment_id": item["comment_id"],
                "label": "未知",
                "label_value": 0,
                "reason": "API调用失败",
            }
            for item in batch
        ]

    # 打印 API 消耗的 tokens
    usage = result.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", "?")
    completion_tokens = usage.get("completion_tokens", "?")
    print(f"  tokens: prompt={prompt_tokens}, completion={completion_tokens}")

    parsed = parse_batch_response(result["content"])
    if parsed is None:
        print(f"  ⚠ JSON 解析失败，使用默认值")
        return [
            {
                "idx": item["idx"],
                "comment_id": item["comment_id"],
                "label": "未知",
                "label_value": 0,
                "reason": "JSON解析失败",
            }
            for item in batch
        ]

    results = []
    for item in parsed:
        idx = item.get("idx")
        label = item.get("label", "未知")
        reason = item.get("reason", "")
        label_value = LABEL_MAP.get(label, 0)
        # 找到对应的 comment_id
        comment_id = next(
            (b["comment_id"] for b in batch if b["idx"] == idx), ""
        )
        results.append({
            "idx": idx,
            "comment_id": comment_id,
            "label": label,
            "label_value": label_value,
            "reason": reason,
        })

    return results


def analyze_single(text: str, comment_id: str, phase: str) -> dict:
    """单条评论分析（备用）"""
    user_prompt = (
        f"事件阶段: {phase}\n"
        f"评论内容: {text[:500]}\n\n"
        "请分析这条评论的情感倾向。"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    result = call_api(messages)
    if result is None:
        return {"comment_id": comment_id, "label": "未知", "label_value": 0, "reason": "API调用失败"}

    parsed = parse_json_response(result["content"])
    if parsed is None:
        return {"comment_id": comment_id, "label": "未知", "label_value": 0, "reason": "JSON解析失败"}

    label = parsed.get("label", "未知")
    return {
        "comment_id": comment_id,
        "label": label,
        "label_value": LABEL_MAP.get(label, 0),
        "reason": parsed.get("reason", ""),
    }


def main():
    parser = argparse.ArgumentParser(description="API 情感分析 Agent")
    parser.add_argument("--model", type=str, default=None, help="指定模型名称（默认 qwen-plus）")
    parser.add_argument("--sample", type=int, default=0, help="仅分析前 N 条（0=全部评论）")
    parser.add_argument("--resume", action="store_true", help="断点续跑")
    parser.add_argument("--batch-size", type=int, default=10, help="每批处理的评论数")
    parser.add_argument(
        "--single", action="store_true", help="单条模式（每条单独调用API，更精确但更慢）"
    )
    args = parser.parse_args()

    # 允许通过 --model 覆盖模型名称
    if args.model:
        global MODEL_NAME
        MODEL_NAME = args.model

    # 验证 API key
    if not DASHSCOPE_API_KEY:
        print("错误: 未设置 DASHSCOPE_API_KEY 环境变量")
        print("请在 .env 文件中配置: DASHSCOPE_API_KEY=your_key")
        sys.exit(1)

    print(f"模型: {MODEL_NAME}")
    print(f"API 地址: {DASHSCOPE_BASE_URL}")

    # 加载数据
    print(f"\n加载评论数据: {COMMENTS_PATH}")
    df = pd.read_csv(COMMENTS_PATH)
    print(f"全部评论: {len(df)} 条")

    if args.sample > 0:
        df = df.head(args.sample)
        print(f"抽样分析: {len(df)} 条")

    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 断点续跑
    start_idx = 0
    existing_results = []
    if args.resume and OUTPUT_PATH.exists():
        existing_df = pd.read_csv(OUTPUT_PATH)
        start_idx = len(existing_df)
        existing_results = existing_df.to_dict("records")
        print(f"\n断点续跑: 已处理 {start_idx} 条，从第 {start_idx} 条继续")
        df = df.iloc[start_idx:].reset_index(drop=True)

    print(f"\n开始分析（模式: {'单条' if args.single else f'批量({args.batch_size}条/批)'}）...")
    start_time = time.time()

    all_results = []
    if existing_results:
        all_results = existing_results

    if args.single:
        # 单条模式
        for i, row in df.iterrows():
            global_idx = start_idx + i
            result = analyze_single(
                text=str(row["text"]),
                comment_id=row["comment_id"],
                phase=row["phase"],
            )
            result["idx"] = global_idx
            result["phase"] = row["phase"]
            all_results.append(result)

            if (i + 1) % 10 == 0 or (i + 1) == len(df):
                elapsed = time.time() - start_time
                print(f"  进度: {i+1}/{len(df)} 耗时: {elapsed:.0f}s")
                # 定期保存
                pd.DataFrame(all_results).to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
            # 速率限制
            time.sleep(0.5)
    else:
        # 批量模式
        batches = batch_comments(df.reset_index(drop=True), args.batch_size)
        for batch_idx, batch in enumerate(batches):
            print(f"\n批次 {batch_idx+1}/{len(batches)} ({len(batch)} 条)...")
            batch_results = analyze_batch(batch)

            for br in batch_results:
                br["phase"] = next(
                    (item["phase"] for item in batch if item["idx"] == br["idx"]), ""
                )
            all_results.extend(batch_results)

            # 每批保存
            pd.DataFrame(all_results).to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

            # 速率限制
            if batch_idx < len(batches) - 1:
                time.sleep(1.0)

    elapsed = time.time() - start_time
    print(f"\n{'='*50}")
    print(f"分析完成！总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")

    # 保存结果
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"结果已保存到: {OUTPUT_PATH}")

    # 统计
    print(f"\n情感分布:")
    for label in ["正面", "中性", "负面", "未知"]:
        count = len(results_df[results_df["label"] == label])
        pct = count / len(results_df) * 100
        print(f"  {label}: {count} 条 ({pct:.1f}%)")

    # 按阶段分布
    print(f"\n各阶段情感分布:")
    for phase in ["事件前", "事件期间", "事件后"]:
        phase_df = results_df[results_df["phase"] == phase]
        if len(phase_df) == 0:
            continue
        print(f"\n  【{phase}】（{len(phase_df)} 条）:")
        for label in ["正面", "中性", "负面", "未知"]:
            count = len(phase_df[phase_df["label"] == label])
            print(f"    {label}: {count} 条")


if __name__ == "__main__":
    main()
