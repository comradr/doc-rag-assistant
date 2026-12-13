"""Гибридный поиск по чанкам: BM25 + символьные 3-граммы (TF-IDF cosine) + RRF."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .ingest import Chunk

_WORD = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
_STOP = {
    "и", "в", "во", "на", "не", "что", "как", "а", "по", "с", "со", "к", "ко", "из", "за", "для",
    "или", "это", "у", "о", "об", "от", "до", "ли", "можно", "если", "то", "же", "бы", "но", "при",
    "где", "когда", "какой", "какие", "какая", "сколько", "есть", "будет", "через", "все", "его",
}


def tokenize(text: str) -> list[str]:
    return [
        w[:5]
        for w in _WORD.findall(text.lower().replace("ё", "е"))
        if len(w) >= 2 and w not in _STOP
    ]


def char_trigrams(text: str) -> Counter[str]:
    clean = " ".join(_WORD.findall(text.lower().replace("ё", "е")))
    if len(clean) < 3:
        return Counter()
    return Counter(clean[i : i + 3] for i in range(len(clean) - 2))


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float       # итоговый гибридный скор уверенности [0..1]
    bm25_norm: float
    cosine: float


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("Список чанков пуст")
        self.chunks = chunks
        self.k1, self.b = k1, b

        # BM25 индекс
        self._docs = [tokenize(f"{c.section} {c.section} {c.text}") for c in chunks]
        self._avg = sum(len(d) for d in self._docs) / len(self._docs)
        n = len(self._docs)
        df: Counter[str] = Counter()
        for d in self._docs:
            for t in set(d):
                df[t] += 1
        self._idf = {t: math.log(1 + (n - cnt + 0.5) / (cnt + 0.5)) for t, cnt in df.items()}
        self._unseen_idf = 0.5 * math.log(1 + (n + 0.5) / 0.5)

        # Символьные 3-граммы (устойчивы к опечаткам и русским окончаниям)
        self._trigrams = [char_trigrams(f"{c.section} {c.text}") for c in chunks]
        self._norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self._trigrams]

    def _bm25(self, q: list[str], doc: list[str]) -> float:
        score = 0.0
        for t in set(q):
            f = doc.count(t)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * len(doc) / self._avg)
            score += self._idf.get(t, 0.0) * f * (self.k1 + 1) / denom
        return score

    def _cosine(self, q_vec: Counter[str], q_norm: float, idx: int) -> float:
        d_vec = self._trigrams[idx]
        dot = sum(val * d_vec.get(k, 0) for k, val in q_vec.items())
        return dot / (q_norm * self._norms[idx]) if dot else 0.0

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        q_tokens = tokenize(query)
        q_tri = char_trigrams(query)
        if not q_tokens and not q_tri:
            return []

        ceiling = (
            sum(self._idf.get(t, self._unseen_idf) for t in set(q_tokens))
            * (self.k1 + 1) / (1 + self.k1)
            if q_tokens else 1.0
        )
        q_norm = math.sqrt(sum(v * v for v in q_tri.values())) or 1.0

        results: list[RetrievedChunk] = []
        for idx, chunk in enumerate(self.chunks):
            bm25_norm = min(1.0, self._bm25(q_tokens, self._docs[idx]) / ceiling) if q_tokens else 0.0
            cos = self._cosine(q_tri, q_norm, idx) if q_tri else 0.0
            # Комбинируем точное лексическое совпадение (BM25) и морфологическую близость (3-граммы)
            combined = round(0.75 * bm25_norm + 0.25 * min(1.0, cos * 2.0), 4)
            if combined > 0:
                results.append(RetrievedChunk(chunk=chunk, score=combined, bm25_norm=bm25_norm, cosine=cos))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
