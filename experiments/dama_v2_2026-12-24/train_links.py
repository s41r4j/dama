"""Train on generated multi-evidence examples only, before opening the dev histories."""
import hashlib
import json
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from dama_model.event_link import event, features, tokenize

SHA = "45c158311c2aa9146079a550bd3687d7eb8794d3f2b9247f7a51e50fc9ad5e3d"


def examples(archive, name):
    by_history = defaultdict(list)
    for item in map(json.loads, archive.open(name + "/qa.jsonl")):
        if len(set(item["evidence"])) >= 2:
            by_history[item["hid"]].append(item)
    for history in map(json.loads, archive.open(name + "/histories.jsonl")):
        hid = history["hid"]
        if hid not in by_history:
            continue
        turns = history["turns"]
        events = list(map(event, turns))
        for item in by_history[hid]:
            gold = set(item["evidence"])
            pos = [i for i, t in enumerate(turns) if t["dia"] in gold]
            if len(pos) != len(gold):
                continue
            q = set(tokenize(item["question"]))
            overlap = [len(q & e[0]) for e in events]
            neg = sorted((i for i, n in enumerate(overlap) if n and i not in pos),
                         key=lambda i: -overlap[i])[:12]
            if not neg:
                continue
            for i in pos:
                for j in pos + neg:
                    if i != j:
                        yield hid, features(q, events[i], events[j]), int(j in pos)


def fit(source, out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    with source.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    with zipfile.ZipFile(source) as archive:
        rows = [row for name in ("m1", "m6") for row in examples(archive, name)]
    valid = np.array([zlib.crc32(h.encode()) % 20 == 0 for h, _, _ in rows])
    x = np.array([v for _, v, _ in rows], dtype=float)
    y = np.array([label for _, _, label in rows])
    model = LogisticRegression(max_iter=500, random_state=0).fit(x[~valid], y[~valid])
    assert model.n_iter_[0] < 500
    w = np.r_[model.coef_[0], model.intercept_]
    logits = x[valid] @ w[:-1] + w[-1]
    assert np.allclose(logits, model.decision_function(x[valid]))
    report = dict(weights=w.tolist(), source=SHA, train_pairs=int((~valid).sum()),
                  valid_pairs=int(valid.sum()), train_positive=int(y[~valid].sum()),
                  valid_positive=int(y[valid].sum()), valid_auc=float(roc_auc_score(y[valid], logits)))
    (out / "event_link.json").write_text(json.dumps(report))
    print("Link fit", {k:v for k,v in report.items() if k != "weights"}, flush=True)
    return w
