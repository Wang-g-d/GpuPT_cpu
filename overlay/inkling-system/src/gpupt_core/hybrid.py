"""Optional local retrieval over the same filtered slides as SlideIndex.

Pass an aligned matrix of document vectors and an encoder for plain question
text. Model-specific instructions and query caching belong in the encoder.
No embedding service, model download, or NumPy import runs at module import.
"""

from collections import Counter
import math
import re
import unicodedata

from .evidence import STOP, norm, tokens


# Treat the complete name as an anchor. In particular, cudaMemcpyAsync should
# not be a name match for cudaMemcpy. Keep member indices such as threadIdx.x.
_NAME = re.compile(r"(?a)\b[A-Za-z_]\w*(?:\.[xyz]\b)?")
_EXTRA_LABEL = re.compile(
    r"(?i)\b(?:gold|correct (?:answer|option)|answer key|answers?)\s*[:=：]"
    r"|\b(?:correct |final )?answers? (?:is|are)\s*[(\[]?[A-E]{1,5}(?![a-z])"
    r"|参考答案|正确选项|<\||</?think>"
)


def _identifiers(stem):
    names = set()
    for word in _NAME.findall(unicodedata.normalize("NFKC", stem)):
        lower = word.lower()
        if lower in STOP or len(word) < 3:
            continue
        if ("_" in word or "." in word or word.isupper()
                or re.search("[a-z][A-Z]", word) or lower.startswith("cuda")):
            names.add(lower)
    return names


def _excerpt(text, weights, width=360):
    """Find a window with high query-term coverage, without adding markup."""
    if len(text) <= width or not weights:
        return text[:width]
    lower = text.lower()
    # A slide is small; find each distinct term once. Multiple occurrences of
    # a common term must not crowd a rare API name out of the snippet.
    hits = []
    for term, weight in sorted(weights.items(), key=lambda p: -p[1])[:64]:
        pos = lower.find(term)
        if pos >= 0:
            hits.append((pos, pos + len(term), weight))
    if not hits:
        return text[:width]
    starts = {0, len(text) - width}
    for pos, end, _ in hits:
        starts.add(max(0, pos - width // 4))
        starts.add(max(0, end - width))

    def score(start):
        return sum(w for a, b, w in hits if start <= a and b <= start + width), -start

    start = max(starts, key=score)
    return text[start:start + width].strip()


class HybridIndex:
    """Fuse lexical and cosine rankings with a small exact-identifier bonus.

    Vectors must correspond to base.docs *after* SlideIndex filtering. Pass
    slide_ids from the embedding cache to catch reordering. The caller should
    also bind persistent caches to the notes digest and embedding model.
    """

    def __init__(self, base, vectors, encode, *, slide_ids=None, focus=True,
                 depth=12, min_cosine=0.45, dense_only=False):
        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError("Hybrid retrieval requires numpy") from exc
        if not callable(encode):
            raise TypeError("encode must accept a question string")
        if not isinstance(depth, int) or depth < 1 or not -1 <= min_cosine <= 1:
            raise ValueError("Invalid retrieval depth or cosine threshold")
        self.base = base
        self.encode = encode
        self.focus = focus
        self.depth = depth
        self.dense_only = dense_only
        self.min_cosine = min_cosine
        ids = [doc[0] for doc in base.docs]
        self.rows = {sid: i for i, sid in enumerate(ids)}
        if len(self.rows) != len(ids):
            raise ValueError("Each course slide needs a unique slide_id")
        if slide_ids is not None and list(map(str, slide_ids)) != ids:
            raise ValueError("Vector slide_ids differ from the filtered notes order")
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(ids) or not matrix.shape[1]:
            raise ValueError("Expected one nonempty vector per filtered slide")
        lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(lengths).all() or not (lengths > 0).all():
            raise ValueError("Invalid document vector")
        self.matrix = matrix / lengths
        self.text = [" ".join(doc[1].split()) for doc in base.docs]
        self.forbidden = set()
        self.names = {}
        for i, text in enumerate(self.text):
            normalized = unicodedata.normalize("NFKC", text)
            if _EXTRA_LABEL.search(normalized):
                self.forbidden.add(i)
                continue
            for name in set(_NAME.findall(normalized.lower())):
                self.names.setdefault(name, []).append(i)

    def _cosines(self, text):
        import numpy as np
        query = np.asarray(self.encode(text), dtype=np.float32)
        if query.shape != (self.matrix.shape[1],):
            raise ValueError("Query vector must be 1-D with the document embedding dimension")
        length = np.linalg.norm(query)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("Invalid query vector")
        return self.matrix @ (query / length)

    def lookup(self, q, limit=3):
        if limit <= 0:
            return []
        stem, *options = re.split(r"(?m)^[A-E]\. ", q.bare)
        key = norm(stem)
        opts = [value for value in map(norm, options) if len(value) >= 10]
        # Apply the same exclusions to every route before its top-k selection.
        # A semantic-only hit must never circumvent the overlap test.
        blocked = self.forbidden.copy()
        for i, (_, _, body, _) in enumerate(self.base.docs):
            if (len(key) >= 24 and key in body) or sum(x in body for x in opts) >= 2:
                blocked.add(i)
        if len(blocked) == len(self.rows):
            return []

        depth = max(self.depth, limit)
        ranking = Counter()
        lexical = self.base.lookup(q, limit=depth + len(blocked))
        lexical = [self.rows[sid] for sid, _ in lexical if self.rows[sid] not in blocked]
        similarities = self._cosines(q.bare)
        dense = [i for i, score in enumerate(similarities)
                 if i not in blocked and score >= self.min_cosine]
        dense.sort(key=lambda i: -similarities[i])
        anchors = Counter()
        names = _identifiers(stem)
        for name in sorted(names):
            for i in self.names.get(name, ()):
                if i not in blocked:
                    anchors[i] += 1

        # Rank fusion avoids comparing uncalibrated BM25 and cosine magnitudes.
        for ordered in ((dense,) if self.dense_only else (lexical, dense)):
            for rank, i in enumerate(ordered[:depth], 1):
                ranking[i] += 1 / (12 + rank)
        # Single API queries can lack the two tokens required by BM25. Only
        # promote exact names, using the semantic score to resolve ties.
        ordered = sorted(anchors, key=lambda i: (-anchors[i], -similarities[i], i))
        for rank, i in enumerate([] if self.dense_only else ordered[:depth], 1):
            ranking[i] += 1 / (12 + rank)
        top = sorted(ranking, key=lambda i: (-ranking[i], -similarities[i], i))[:limit]

        weights = {}
        if self.focus:
            main = set(tokens(stem))
            for term in sorted(set(tokens(q.bare)) | names):
                df = len(self.base.postings.get(term, ()))
                factor = 3 if term in names else 1 if term in main else 0.45
                weights[term] = factor * math.log(1 + len(self.rows) / (1 + df))
        return [(self.base.docs[i][0], _excerpt(self.text[i], weights)) for i in top]
