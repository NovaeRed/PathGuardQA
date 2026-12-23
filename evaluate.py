"""Run python evaluate.py > results.json. Uses no services or external data."""
from dataclasses import replace
from statistics import mean, stdev
import json

from corpus import KINDS, sample
from engine import MODES, answer, train

SEEDS = (11, 23, 37, 51, 57)


def metrics(rows):
    total = len(rows)
    true = sum(g is not None for g, p in rows)
    out = sum(p is not None for g, p in rows)
    correct = sum(p == g and g is not None for g, p in rows)
    false = sum(p is not None and g is None for g, p in rows)
    return dict(n=total, correct=correct, false=false, missed=true-correct,
                accuracy=100*(correct+total-true-false)/total, coverage=100*out/total,
                precision=100*correct/out if out else None,
                recall=100*correct/true if true else None,
                unsupported=100*false/(total-true) if total>true else None)


def experiment(seed):
    model = train(seed)
    tests = list(sample(seed))
    def run(mode="完整系统", cases=tests, cut=None):
        return [(e.gold, answer(e.query, e.docs, model, mode, cut)["value"]) for e in cases]
    rows = run()
    groups = {k: metrics([r for e, r in zip(tests, rows) if e.kind == k]) for k in KINDS}
    shifted = [replace(e, docs=tuple(replace(d, quality=max(0, d.quality-.12))
                                     for d in e.docs)) for e in tests]
    return dict(seed=seed, weights=model.weights, cut=model.threshold, groups=groups,
                methods={mode: metrics(run(mode)) for mode in MODES},
                sweep={str(t): metrics(run(cut=t)) for t in (.5, .6, .7, .8, .9)},
                hops={str(n): metrics([r for e, r in zip(tests, rows) if e.hops == n])
                      for n in (2, 3)},
                shots={str(s): metrics(run(cut=train(seed, s).threshold)) for s in (1, 5, 20)},
                drift=metrics(run(cases=shifted)),
                adapted=metrics(run(cases=shifted, cut=model.threshold-.12)))


def report():
    results = [experiment(s) for s in SEEDS]
    summary = {}
    for family in ("methods", "sweep", "shots", "hops", "groups"):
        summary[family] = {}
        for k in results[0][family]:
            rows = [r[family][k] for r in results]
            avg = {a: mean(row[a] for row in rows) for a in rows[0]
                   if all(row[a] is not None for row in rows)}
            avg["sd"] = stdev(row["accuracy"] for row in rows)
            summary[family][k] = avg
    return dict(results=results, summary=summary)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
