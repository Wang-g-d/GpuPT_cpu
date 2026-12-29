"""Small optional local BM25 slide index. No model download or answer-key input."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import unicodedata


STOP = set("""a an the is was were are which of it this that and or on in for at to
from following statements select one all true false each if as when what can how
has have by be per will use used would should our course gpu cuda class with
apply only more using given choose not does do options correct question""".split())

def tokens(text):
    text = unicodedata.normalize("NFKC", text).lower()
    words = re.findall(r"[a-z][a-z0-9_]+|[\u4e00-\u9fff]+", text)
    for w in words:
        if w in STOP:
            continue
        if w[0].isascii():
            yield w
        else:
            for i in range(len(w)-1):
                yield w[i:i+2]


def norm(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


class SlideIndex:
    """Filter question-shaped slides before indexing, then screen exact overlaps at query time."""

    def __init__(self, path):
        self.docs = []
        self.postings = defaultdict(list)
        seen = set()
        self.excluded = 0
        with Path(path).open(encoding="utf-8-sig") as src:
            for number, line in enumerate(src, 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                text = obj.get("text")
                if not isinstance(text, str):
                    raise ValueError(f"Missing text in notes line {number}")
                key = norm(text)
                if (len(key) < 24 or key in seen
                    or {"gold", "answer", "answers", "correct", "options", "q"} & obj.keys()
                    or re.search(r"(?i)答案|试题|考题|选择题|例题|习题|讲评|answer\s*[:：]|select all that apply|<\||</?think>", text)
                    or len(re.findall(r"(?im)^\s*[(（]?[A-E][.．、:)）]", text)) >= 2):
                    self.excluded += 1
                    continue
                seen.add(key)
                cnt = Counter(tokens(text))
                if not cnt:
                    continue
                i = len(self.docs)
                self.docs.append((str(obj.get("slide_id", number)), text, key, sum(cnt.values())))
                for word, freq in cnt.items():
                    self.postings[word].append((i, freq))
        if not self.docs:
            raise ValueError("No eligible course notes")
        self.avg = sum(d[-1] for d in self.docs) / len(self.docs)

    def lookup(self, q, limit=3):
        stem, *options = re.split(r"(?m)^[A-E]\. ", q.bare)
        terms = set(tokens(stem))
        weights = {t: 1.0 if t in terms else 0.45 for t in tokens(q.bare)}
        scores = Counter()
        matched = Counter()
        for term, weight in sorted(weights.items()):
            docs = self.postings.get(term)
            if not docs:
                continue
            idf = math.log(1 + (len(self.docs) - len(docs) + 0.5)/(len(docs)+0.5))
            for i, freq in docs:
                size = self.docs[i][-1] / self.avg
                scores[i] += weight * idf * freq * 2.2 / (freq + 1.2*(0.25+0.75*size))
                matched[i] += 1
        key = norm(stem)
        opts = [s for s in map(norm,options) if len(s)>=10]
        selected = []
        for i, _ in scores.most_common():
            if matched[i] < 2:
                continue
            sid, text, body, _ = self.docs[i]
            if (len(key)>=24 and key in body) or sum(x in body for x in opts)>=2:
                continue
            selected.append((sid, " ".join(text.split())[:360]))
            if len(selected) == limit:
                break
        return selected
