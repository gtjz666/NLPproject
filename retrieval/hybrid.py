"""BM25 keyword candidates and reciprocal-rank fusion with dense candidates."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

_WORDS = re.compile(r"[a-z][a-z0-9_]*|\d+(?:\.\d+)?|[\u3400-\u9fff]+")


def tokens(text):
    normalized = unicodedata.normalize("NFKC", text).lower()
    for word in _WORDS.findall(normalized):
        if "\u3400" <= word[0] <= "\u9fff" and len(word) > 1:
            yield from (word[i:i + 2] for i in range(len(word) - 1))
        else:
            yield word


class BM25Index:
    def __init__(self, documents):
        self.documents = list(documents)
        self.postings = defaultdict(list)
        self.lengths = []
        for index, doc in enumerate(self.documents):
            meta = doc.get("metadata") or {}
            terms = Counter(tokens(" ".join((
                doc.get("content") or "", doc.get("source") or "",
                str(meta.get("chapter") or ""),
            ))))
            self.lengths.append(sum(terms.values()))
            for term, frequency in terms.items():
                self.postings[term].append((index, frequency))
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1) or 1

    def query(self, question, top_k):
        scores = Counter()
        for term in sorted(set(tokens(question))):
            postings = self.postings.get(term, ())
            inverse_frequency = math.log1p(
                (len(self.documents) - len(postings) + 0.5) / (len(postings) + 0.5)
            )
            for index, frequency in postings:
                norm = 1.2 * (0.25 + 0.75 * self.lengths[index] / self.average_length)
                scores[index] += inverse_frequency * frequency * 2.2 / (frequency + norm)
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
        return [{**self.documents[i], "keyword_score": scores[i]} for i in ranked]


def fuse_rankings(dense, lexical, top_k, rank_constant=60):
    scores = Counter()
    candidates = {}
    for ranking in (dense, lexical):
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit["id"]
            if key in seen:
                continue
            seen.add(key)
            scores[key] += 1 / (rank_constant + rank)
            candidates[key] = {**hit, **candidates.get(key, {})}
    ranked = sorted(scores, key=lambda key: -scores[key])[:top_k]
    return [{**candidates[key], "fusion_score": scores[key]} for key in ranked]
