import os
import re
import fitz  # PyMuPDF
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import yfinance as yf
import numpy as np
from typing import List, Dict, Optional
from duckduckgo_search import DDGS
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from sentence_transformers import SentenceTransformer
import faiss
from rank_bm25 import BM25Okapi
import warnings

warnings.filterwarnings("ignore")


class FinancialNLPEngine:
    """
    Domain-Specific Financial NLP Engine using ProsusAI/finbert.
    Fetches live stock news and computes quantitative sentiment probabilities.
    """

    def __init__(self, model_name: str = "ProsusAI/finbert"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        # FinBERT label mapping: 0 -> positive, 1 -> negative, 2 -> neutral
        self.labels = ["positive", "negative", "neutral"]

    def fetch_stock_news(self, company_query: str, max_results: int = 8) -> List[Dict]:
            ticker_symbol = company_query if company_query.endswith((".NS", ".BO")) else f"{company_query}.NS"
            clean_name = company_query.replace(".NS", "").replace(".BO", "")
            articles = []
            seen_titles = set()

            # Layer 1: yfinance native news (Reliable & fast)
            try:
                yf_news = yf.Ticker(ticker_symbol).news or []
                for item in yf_news:
                    # Handle both old and new yfinance news dict structures
                    content = item.get("content", item)
                    title = content.get("title", "")
                    if title and title not in seen_titles:
                        seen_titles.add(title)
                        provider = content.get("provider", {})
                        source = provider.get("displayName", "Yahoo Finance") if isinstance(provider, dict) else item.get("publisher", "Yahoo Finance")
                        articles.append({
                            "title": title,
                            "body": content.get("summary", ""),
                            "source": source,
                            "date": content.get("pubDate", "")
                        })
            except Exception as e:
                print(f"[Info] yfinance news fallback: {e}")

            # Layer 2: Google News India RSS Feed (No API key, no 202 rate limit)
            if len(articles) < max_results:
                try:
                    encoded_q = urllib.parse.quote(f"{clean_name} NSE stock India")
                    rss_url = f"https://news.google.com/rss/search?q={encoded_q}&hl=en-IN&gl=IN&ceid=IN:en"
                    req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=8) as response:
                        xml_data = response.read()
                    root = ET.fromstring(xml_data)
                    for item in root.findall(".//item"):
                        title_el = item.find("title")
                        source_el = item.find("source")
                        pub_el = item.find("pubDate")
                        if title_el is not None and title_el.text:
                            # Clean trailing " - Source Name" from Google News titles
                            raw_title = title_el.text.rsplit(" - ", 1)[0].strip()
                            if raw_title not in seen_titles:
                                seen_titles.add(raw_title)
                                articles.append({
                                    "title": raw_title,
                                    "body": "",
                                    "source": source_el.text if source_el is not None else "Google News IN",
                                    "date": pub_el.text if pub_el is not None else ""
                                })
                        if len(articles) >= max_results:
                            break
                except Exception as e:
                    print(f"[Info] Google News RSS fallback: {e}")

            return articles[:max_results]

    def analyze_sentiment(self, texts: List[str]) -> Dict:
        if not texts:
            return {
                "net_sentiment_score": 0.0,
                "sentiment_regime": "NEUTRAL",
                "headline_breakdown": []
            }

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1).numpy()

        breakdown = []
        polarity_scores = []

        for text, prob in zip(texts, probs):
            pos, neg, neu = float(prob[0]), float(prob[1]), float(prob[2])
            polarity = pos - neg  # Ranges from -1.0 to +1.0
            polarity_scores.append(polarity)

            dominant_label = self.labels[int(np.argmax(prob))].upper()
            breakdown.append({
                "headline": text,
                "sentiment": dominant_label,
                "confidence": round(float(np.max(prob)) * 100, 1),
                "polarity": round(polarity, 3)
            })

        net_score = round(float(np.mean(polarity_scores)) * 100, 2)
        regime = "BULLISH" if net_score > 15 else ("BEARISH" if net_score < -15 else "NEUTRAL")

        return {
            "net_sentiment_score": net_score,
            "sentiment_regime": regime,
            "headline_breakdown": breakdown
        }


class HybridFinancialRAG:
    """
    Hybrid Search Engine (Dense FAISS + Sparse BM25 with Reciprocal Rank Fusion)
    for Quarterly Earnings PDFs, Annual Reports, and Concall Transcripts.
    """

    def __init__(self, embed_model_name: str = "all-MiniLM-L6-v2"):
        self.embedder = SentenceTransformer(embed_model_name)
        self.chunks: List[Dict] = []
        self.faiss_index = None
        self.bm25 = None

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\w+", text.lower())

    def ingest_pdf(self, pdf_path: str, chunk_size: int = 700, overlap: int = 120) -> int:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found at: {pdf_path}")

        doc = fitz.open(pdf_path)
        self.chunks = []

        for page_num in range(len(doc)):
            text = doc[page_num].get_text("text")
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue

            # Sliding window chunking with page citation metadata
            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end]
                self.chunks.append({
                    "page": page_num + 1,
                    "content": chunk_text
                })
                start += (chunk_size - overlap)

        if not self.chunks:
            return 0

        # 1. Build Dense FAISS Index
        corpus = [c["content"] for c in self.chunks]
        embeddings = self.embedder.encode(corpus, convert_to_numpy=True, normalize_embeddings=True)
        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)  # Inner Product = Cosine Sim on normalized vectors
        self.faiss_index.add(embeddings)

        # 2. Build Sparse BM25 Index
        tokenized_corpus = [self._tokenize(doc_text) for doc_text in corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)

        return len(self.chunks)

    def hybrid_search(self, query: str, top_k: int = 4, rrf_k: int = 60) -> List[Dict]:
        """
        Combines Dense Semantic Search (FAISS) and Lexical Keyword Search (BM25)
        using Reciprocal Rank Fusion (RRF).
        """
        if not self.chunks or self.faiss_index is None or self.bm25 is None:
            return []

        # Dense search rankings
        q_emb = self.embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        _, dense_indices = self.faiss_index.search(q_emb, min(len(self.chunks), top_k * 3))
        dense_ranks = {int(idx): rank for rank, idx in enumerate(dense_indices[0]) if idx != -1}

        # Sparse BM25 search rankings
        tokenized_q = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(tokenized_q)
        sparse_indices = np.argsort(bm25_scores)[::-1][: top_k * 3]
        sparse_ranks = {int(idx): rank for rank, idx in enumerate(sparse_indices)}

        # Reciprocal Rank Fusion (RRF)
        all_candidates = set(dense_ranks.keys()).union(set(sparse_ranks.keys()))
        rrf_scores = {}
        for idx in all_candidates:
            score = 0.0
            if idx in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[idx] + 1)
            if idx in sparse_ranks:
                score += 1.0 / (rrf_k + sparse_ranks[idx] + 1)
            rrf_scores[idx] = score

        ranked_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]

        results = []
        for idx in ranked_indices:
            results.append({
                "page": self.chunks[idx]["page"],
                "rrf_score": round(rrf_scores[idx], 4),
                "excerpt": self.chunks[idx]["content"]
            })
        return results


# Standalone Test
if __name__ == "__main__":
    import json

    print("--- Testing FinBERT Financial Sentiment Engine ---")
    nlp_engine = FinancialNLPEngine()
    news = nlp_engine.fetch_stock_news("RELIANCE", max_results=5)
    headlines = [n["title"] for n in news if n["title"]]
    sentiment_report = nlp_engine.analyze_sentiment(headlines)
    print(json.dumps(sentiment_report, indent=2))