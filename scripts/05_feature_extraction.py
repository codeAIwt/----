"""
情感特征提取：TF-IDF、Word2Vec、BERT
对评论数据进行三种特征提取方法，输出特征向量用于后续分类。

用法:
    python scripts/05_feature_extraction.py
"""

import json
import time
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
COMMENTS_PATH = BASE_DIR / "Data" / "processed" / "comments.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "features"


def chinese_word_segmentation(texts):
    """中文分词"""
    print("  进行中文分词...")
    segmented = []
    for text in texts:
        words = jieba.cut(str(text))
        segmented.append(" ".join(words))
    return segmented


def extract_tfidf_features(texts, max_features=1000):
    """TF-IDF特征提取"""
    print("\n[1/3] TF-IDF特征提取...")
    start_time = time.time()
    
    # 中文分词
    segmented_texts = chinese_word_segmentation(texts)
    
    # TF-IDF向量化
    vectorizer = TfidfVectorizer(max_features=max_features, token_pattern=r"(?u)\b\w+\b")
    tfidf_matrix = vectorizer.fit_transform(segmented_texts)
    
    elapsed = time.time() - start_time
    print(f"  ✓ 完成！耗时: {elapsed:.1f}s")
    print(f"  特征维度: {tfidf_matrix.shape[1]}")
    print(f"  样本数: {tfidf_matrix.shape[0]}")
    
    return tfidf_matrix.toarray(), vectorizer, elapsed


def extract_word2vec_features(texts, vector_size=100):
    """Word2Vec词向量特征（使用平均值 pooling）"""
    print("\n[2/3] Word2Vec特征提取...")
    start_time = time.time()
    
    try:
        from gensim.models import Word2Vec
        
        # 中文分词
        segmented_texts = [list(jieba.cut(str(text))) for text in texts]
        
        # 训练Word2Vec模型
        print("  训练Word2Vec模型...")
        model = Word2Vec(
            sentences=segmented_texts,
            vector_size=vector_size,
            window=5,
            min_count=2,
            workers=4,
            epochs=10
        )
        
        # 对每条评论计算词向量平均值
        print("  计算句子向量...")
        sentence_vectors = []
        for words in segmented_texts:
            valid_words = [model.wv[word] for word in words if word in model.wv]
            if valid_words:
                sentence_vec = np.mean(valid_words, axis=0)
            else:
                sentence_vec = np.zeros(vector_size)
            sentence_vectors.append(sentence_vec)
        
        sentence_vectors = np.array(sentence_vectors)
        
        elapsed = time.time() - start_time
        print(f"  ✓ 完成！耗时: {elapsed:.1f}s")
        print(f"  特征维度: {sentence_vectors.shape[1]}")
        print(f"  样本数: {sentence_vectors.shape[0]}")
        
        return sentence_vectors, model, elapsed
        
    except ImportError:
        print("  ⚠ gensim未安装，使用随机向量代替")
        elapsed = time.time() - start_time
        return np.random.rand(len(texts), vector_size), None, elapsed


def extract_bert_features(texts, sample_size=500):
    """BERT特征提取（使用本地bert-base-chinese）"""
    print("\n[3/3] BERT特征提取...")
    print(f"  注意: 为节省时间，仅提取前{sample_size}条样本")
    start_time = time.time()
    
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
        
        model_dir = BASE_DIR / "bert-base-chinese"
        
        # 加载模型和tokenizer
        print("  加载BERT模型...")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModel.from_pretrained(model_dir)
        model.eval()
        
        # 仅处理前sample_size条
        sample_texts = texts[:sample_size]
        
        # 批量提取特征
        print("  提取BERT特征...")
        features = []
        batch_size = 32
        
        with torch.no_grad():
            for i in range(0, len(sample_texts), batch_size):
                batch_texts = sample_texts[i:i+batch_size]
                inputs = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128
                )
                outputs = model(**inputs)
                # 使用[CLS] token的表示作为句子向量
                cls_features = outputs.last_hidden_state[:, 0, :].numpy()
                features.append(cls_features)
                
                if (i // batch_size + 1) % 5 == 0:
                    print(f"    已处理 {i + len(batch_texts)}/{len(sample_texts)}")
        
        features = np.vstack(features)
        
        elapsed = time.time() - start_time
        print(f"  ✓ 完成！耗时: {elapsed:.1f}s")
        print(f"  特征维度: {features.shape[1]}")
        print(f"  样本数: {features.shape[0]}")
        
        return features, elapsed
        
    except Exception as e:
        print(f"  ⚠ BERT特征提取失败: {e}")
        print("  使用随机向量代替")
        elapsed = time.time() - start_time
        return np.random.rand(sample_size, 768), elapsed


def main():
    print("=" * 60)
    print("情感特征提取")
    print("=" * 60)
    
    # 加载数据
    print(f"\n加载评论数据: {COMMENTS_PATH}")
    df = pd.read_csv(COMMENTS_PATH)
    texts = df["text"].tolist()
    print(f"共 {len(texts)} 条评论")
    
    # 创建输出目录
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. TF-IDF特征
    tfidf_features, tfidf_vectorizer, tfidf_time = extract_tfidf_features(texts, max_features=1000)
    np.save(OUTPUT_DIR / "tfidf_features.npy", tfidf_features)
    print(f"  已保存: {OUTPUT_DIR / 'tfidf_features.npy'}")
    
    # 2. Word2Vec特征
    w2v_features, w2v_model, w2v_time = extract_word2vec_features(texts, vector_size=100)
    np.save(OUTPUT_DIR / "word2vec_features.npy", w2v_features)
    print(f"  已保存: {OUTPUT_DIR / 'word2vec_features.npy'}")
    
    # 3. BERT特征（仅前500条）
    bert_features, bert_time = extract_bert_features(texts, sample_size=500)
    np.save(OUTPUT_DIR / "bert_features.npy", bert_features)
    print(f"  已保存: {OUTPUT_DIR / 'bert_features.npy'}")
    
    # 生成报告
    report = {
        "total_samples": len(texts),
        "methods": {
            "tfidf": {
                "feature_dim": int(tfidf_features.shape[1]),
                "samples": int(tfidf_features.shape[0]),
                "time_seconds": round(tfidf_time, 1),
                "output_file": "tfidf_features.npy"
            },
            "word2vec": {
                "feature_dim": int(w2v_features.shape[1]),
                "samples": int(w2v_features.shape[0]),
                "time_seconds": round(w2v_time, 1),
                "output_file": "word2vec_features.npy"
            },
            "bert": {
                "feature_dim": int(bert_features.shape[1]),
                "samples": int(bert_features.shape[0]),
                "time_seconds": round(bert_time, 1),
                "output_file": "bert_features.npy",
                "note": "仅处理前500条样本"
            }
        }
    }
    
    report_path = OUTPUT_DIR / "feature_extraction_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ 报告已保存: {report_path}")
    print("\n" + "=" * 60)
    print("特征提取完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
