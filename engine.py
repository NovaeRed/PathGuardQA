"""Constrained graph retrieval, pairwise ranking and selective answering."""
import heapq
import math
import re
import statistics
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

from corpus import FIELDS, LINKS, sample

MODES = ("单跳", "单语", "仅排序", "结构核验", "完整系统")
ID = re.compile(r"LC[0-9]+")
VALUE = re.compile(r"(?<!\w)[0-9]{2}(?!\w)")


def parse(query):
    text = unicodedata.normalize("NFC", query.strip())
    for key, (word, _, _) in FIELDS.items():
        match = re.fullmatch(r"(LC[0-9]+) কেন্দ্রের (.+) " + word + r" কত[?？]?", text)
        if match:
            node, rest = match.groups()
            route = []
            while rest and len(route) < 2:
                for relation, term in LINKS.items():
                    if rest == term or rest.startswith(term + " "):
                        route.append(relation)
                        rest = rest[len(term):].strip()
                        break
                else:
                    raise ValueError("关系词不在词表中")
            if not rest:
                return node, route, key
    raise ValueError("请输入示例格式的孟加拉语问题，仅支持一至两个中心关系。")


def retrieve(query, docs, mode):
    """A* over (entity, relation index), one unit per edge, h = remaining hops.

    Also return mismatched fields for the ranker. Only matching, current
    relations are traversed. Detect multiple targets before making a claim.
    """
    node, route, key = parse(query)
    edges, facts = defaultdict(list), defaultdict(list)
    for idx, doc in enumerate(docs):
        text = unicodedata.normalize("NFC", doc.text)
        ids = ID.findall(text)
        if len(ids) == 2 and doc.year == 2026:
            for r, term in LINKS.items():
                if term in text:
                    edges[ids[0], r].append((ids[1], idx))
        elif len(ids) == 1:
            values = VALUE.findall(text)
            fields = [k for k, (_, bn, en) in FIELDS.items()
                      if bn in text or (mode != "单语" and en in text.lower())]
            if len(values) == 1 and len(fields) == 1:
                facts[ids[0]].append((fields[0], int(values[0]), idx))

    if mode == "单跳":
        route = []
    agenda = [(len(route)+1, 0, node, ())]
    seen, hits, targets = set(), [], set()
    longest = ()
    while agenda:
        _, g, src, path = heapq.heappop(agenda)
        if (src, g) in seen:
            continue
        seen.add((src, g))
        if g > len(longest):
            longest = path
        if g == len(route):
            targets.add(src)
            for field, value, idx in facts[src]:
                d = docs[idx]
                features = (int(field == key), int(d.year == 2026), d.quality)
                hits.append((features, value, path + (idx,)))
            continue
        for dst, idx in edges[src, route[g]]:
            cost = g + 1
            h = len(route) - cost + 1
            heapq.heappush(agenda, (cost+h, cost, dst, path+(idx,)))
    return hits, longest, targets


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


@dataclass(frozen=True)
class Model:
    weights: tuple
    good: float
    bad: float

    @property
    def threshold(self):
        return (self.good + self.bad) / 2


def train(seed=57, shots=5):
    pairs = []
    for ex in sample(seed, "train", 8):
        if ex.gold is None:
            continue
        hits = retrieve(ex.query, ex.docs, "仅排序")[0]
        for x, v, _ in hits:
            if v == ex.gold:
                for y, u, _ in hits:
                    if u != v:
                        pairs.append(tuple(a-b for a, b in zip(x, y)))
    weights = (0., 0., 0.)
    for _ in range(200):
        errors = [1 / (1 + math.exp(dot(weights, d))) for d in pairs]
        weights = tuple(.99*w + statistics.fmean(e*d[j] for e, d in zip(errors, pairs))
                        for j, w in enumerate(weights))

        # Better transcription quality must not lower a document score.
        weights = (*weights[:2], max(0., weights[2]))

    groups = [[], []]
    if not 1 <= shots <= 30:
        raise ValueError("shots must be in [1, 30]")
    for ex in sample(seed, "dev", shots):
        if ex.kind not in ("英语", "转录错误"):
            continue
        hits = retrieve(ex.query, ex.docs, "仅排序")[0]
        x, v, _ = max(hits, key=lambda hit: dot(weights, hit[0]))
        groups[int(v == ex.gold)].append(x[2])
    return Model(weights, statistics.mean(groups[1]), statistics.mean(groups[0]))


def answer(query, docs, model, mode="完整系统", threshold=None):
    if mode not in MODES:
        raise ValueError("未知方法")
    hits, trace, targets = retrieve(query, docs, mode)
    ranked = sorted(hits, key=lambda h: (-dot(model.weights, h[0]), -h[0][2]))
    cut = model.threshold if threshold is None else threshold
    result = dict(value=None, reason="", path=trace, candidates=[], cut=cut)
    for x, v, path in ranked:
        result["candidates"].append(dict(id=path[-1], exact=x[0], current=x[1],
                                          value=v, score=round(dot(x, model.weights), 3)))
    if not targets:
        result["reason"] = "关系链中断"
        return result
    if mode != "仅排序":
        if len(targets) != 1:
            result["reason"] = "关系指向多个中心"
            return result
        ranked = [h for h in ranked if h[0][:2] == (1, 1)]
        if len({v for _, v, _ in ranked}) > 1:
            result["reason"] = "同期数值冲突"
            return result
    if not ranked:
        result["reason"] = "缺少当期字段"
        return result
    x, value, path = ranked[0]
    result.update(path=path, quality=x[2])
    if mode in ("单跳", "单语", "完整系统") and x[2] < cut:
        result["reason"] = "转录质量低于阈值"
        return result
    result.update(value=value, reason="已选取首位候选" if mode == "仅排序" else "证据通过核验")
    return result
