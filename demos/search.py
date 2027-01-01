"""Compare BM25 rankings with and without term saturation."""
from collections import Counter
from math import log
import re

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def rank(query, documents, k1=1.5, b=0.75):
    counts = [Counter(tokens(doc)) for doc in documents]
    n = len(counts)
    average = sum(map(lambda c: sum(c.values()), counts)) / n if n else 0
    if not average:
        return []
    scores = [0.0] * n
    for term in set(tokens(query)):
        df = sum(term in c for c in counts)
        weight = log(1 + (n - df + 0.5) / (df + 0.5))
        for i, c in enumerate(counts):
            tf = c[term]
            norm = k1 * (1 - b + b * sum(c.values()) / average)
            scores[i] += weight * tf * (k1 + 1) / (tf + norm)
    return sorted(zip(scores, documents), reverse=True)

if __name__ == "__main__":
    docs = ["Retail sales grew in May", "Retail retail retail", "Sales fell in May"]
    for score, title in rank("retail sales", docs):
        print(f"{score:.3f}  {title}")
    assert rank("retail sales", docs)[0][1] == docs[0]
    assert rank("sales", ["", "sales"])[0][1] == "sales"
