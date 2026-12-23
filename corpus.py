"""Synthetic Bengali queries and independent bilingual document packets."""
from dataclasses import dataclass
from random import Random

# The field vocabulary follows the course's Bengali QA exercise.
FIELDS = {
    "容量": ("ধারণক্ষমতা", "আসন সংখ্যা", "number of seats"),
    "票价": ("প্রবেশের মূল্য", "টিকিটের দাম", "ticket price"),
    "开放时间代码": ("সময়সূচির কোড", "শুরুর সময়ের কোড", "opening time code"),
}
LINKS = {"合作": "সহযোগী কেন্দ্রের", "备用": "বিকল্প কেন্দ্রের"}
KINDS = ("孟语", "英语", "双语", "新旧并存", "缺项", "断链", "冲突", "转录错误")


@dataclass(frozen=True)
class Record:
    text: str
    year: int
    quality: float


@dataclass(frozen=True)
class Example:
    kind: str
    query: str
    docs: tuple[Record, ...]
    gold: int | None
    hops: int


def sample(seed=57, split="test", blocks=30):
    """Each block covers all eight conditions. No centre crosses a packet."""
    offset = {"train": 10000, "dev": 30000, "test": 50000}[split]
    if not 1 <= blocks <= 250:
        raise ValueError("blocks must be in [1, 250]")
    rng = Random(seed + offset)
    for i in range(blocks * len(KINDS)):
        kind = KINDS[i % 8]
        nodes = [f"LC{k}" for k in rng.sample(range(offset + 8*i, offset + 8*i + 8), 7)]
        a, b, c, x, y, z, w = nodes
        depth = 1 + (i // 8 + i) % 2
        route = [rng.choice(tuple(LINKS)) for _ in range(depth)]
        field = rng.choice(tuple(FIELDS))
        q = " ".join([a, "কেন্দ্রের", *(LINKS[r] for r in route), FIELDS[field][0], "কত?"])
        docs = []

        def link(src, rel, dst):
            docs.append(Record(f"{src} {LINKS[rel]} ID {dst}", 2026, 1.0))

        def other(r):
            return "备用" if r == "合作" else "合作"

        if kind != "断链" or depth == 2:
            link(a, route[0], b)
        link(a, other(route[0]), x)
        if depth == 2:
            if kind != "断链":
                link(b, route[1], c)
            link(b, other(route[1]), y)
            link(x, route[1], z)
            link(x, other(route[1]), w)

        target = b if depth == 1 else c
        numbers = iter(rng.sample(range(11, 99), 36))
        gold = next(numbers)

        def fact(node, key, value, en, year=2026, corrupt=False):
            alias = FIELDS[key][2 if en else 1]
            text = (f"The {alias} at centre {node} is {value}." if en
                    else f"{node} কেন্দ্রের {alias} {value}।")
            # Simulated transcription signal. Both distributions overlap.
            quality = rng.gauss(0.55 if corrupt else 0.83, 0.14)
            docs.append(Record(text, year, round(min(1, max(0, quality)), 3)))

        for node in (nodes if depth == 2 else (a, b, x)):
            for key in FIELDS:
                if (node, key) != (target, field):
                    fact(node, key, next(numbers), rng.choice([False, True]))
        if kind not in ("缺项", "转录错误"):
            fact(target, field, gold, kind != "孟语")
        if kind == "双语":
            fact(target, field, gold, False)
        if kind == "冲突":
            fact(target, field, next(numbers), False)
        if kind in ("新旧并存", "缺项"):
            fact(target, field, next(numbers), False, 2025)
        if kind == "转录错误":
            fact(target, field, next(numbers), rng.choice([False, True]), corrupt=True)
        rng.shuffle(docs)
        yield Example(kind, q, tuple(docs), gold if kind in KINDS[:4] else None, depth + 1)
