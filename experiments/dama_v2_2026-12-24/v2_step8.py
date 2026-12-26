"""Audit Step 8 CPU output before staging uncached development prompts."""
import argparse
import gzip
import hashlib
import json

from v2_step3_report import FAST, HERE, _validate, fingerprint, report_file
from v2_step6 import inputs, verified_scores

ARMS = ("adapt_gate", "witness")
BENCHES = ("beam", "lme", "locomo")


def audit(data, questions, key, scores):
    pending = []
    seen = set(scores)
    expected = {(b, q, a) for b, q in questions for a in ARMS}
    paired = {}
    for row in data["rows"]:
        b, q, a = row["bench"], row["qid"], row["arm"]
        expected.remove((b, q, a))
        assert row["question"] == questions[b, q]
        assert 0 < row["budget_tokens"] <= 1500 and 0 < row["rendered_tokens"] <= 1500
        assert hashlib.sha256(row["packet"].encode()).hexdigest() == row["sha"]
        assert row["rules"] and len(row["ids"]) == len(set(row["ids"]))
        paired.setdefault((b, q), {})[a] = row
        h = key(b, row)
        if h not in seen:
            pending.append([inputs("step8").name, b, q, a, h])
            seen.add(h)
    assert not expected
    for pair in paired.values():
        left, right = (pair[a] for a in ARMS)
        assert left["rules"] == right["rules"] and left["hid"] == right["hid"]
        assert left["evidence_total"] == right["evidence_total"]
    for b in BENCHES:
        pairs = [p for (bench, _), p in paired.items() if bench == b]
        if not pairs:
            continue
        for a in ARMS:
            rows = [p[a] for p in pairs]
            print(b, a, "mean rendered", round(sum(r["rendered_tokens"] for r in rows)/len(rows), 1),
                  "complete", sum(r["evidence_all"] is True for r in rows),
                  "fallback", sum(r["degraded"] for r in rows), "late", sum(r["ms"] > 100 for r in rows))
        clean = [p for p in pairs if not any(r["degraded"] for r in p.values())]
        print(b, "both scored", len(clean), "changed", sum(p[ARMS[0]]["sha"] != p[ARMS[1]]["sha"] for p in clean))
    for degraded in (False, True):
        group = [(p[ARMS[0]], p[ARMS[1]]) for p in paired.values()
                 if any(r["degraded"] for r in p.values()) == degraded]
        if not degraded:
            assert all(set(y["ids"]) <= set(x["ids"]) for x, y in group)
        losses = [(x, y) for x, y in group if x["evidence_all"] and not y["evidence_all"]]
        gains = sum(bool(y["evidence_all"] and not x["evidence_all"]) for x, y in group)
        print("any fallback" if degraded else "both scored", len(group),
              "tokens saved", sum(x["rendered_tokens"] - y["rendered_tokens"] for x, y in group),
              "complete losses", len(losses), "gains", gains)
    print("uncached prompts", len(pending))
    return pending


def run(action):
    with gzip.open(inputs("step8"), "rt") as f:
        data = json.load(f)
    assert data["mode"] == "step8"
    assert data["model"] == json.loads((HERE/"out_step7_cpu/step7_summary.json").read_text())["model"]
    questions = {}
    for b in BENCHES:
        base = json.loads((FAST/f"out_kaggle_stage2/deadline_{b}_complete.json").read_text())
        assert sorted(r["qid"] for r in base) == sorted(json.loads((FAST/f"out_colab_stage1b/{b}_qids.json").read_text()))
        questions.update({(b, r["qid"]): r["question"] for r in base})
    assert len(questions) == 1048
    key, scores = verified_scores()
    pending = audit(data, questions, key, scores)
    if action == "stage" and pending:
        from pack_v2_step3_reader import main
        main(pending, step=8)
    elif action == "verify" or not pending:
        missing = {row[-1] for row in pending}
        for b in BENCHES:
            path = HERE/f"out_step8_reader/v2step8_{b}_complete.json"
            if path.exists():
                for row in json.loads(path.read_text()):
                    _validate(b, row)
                    h = fingerprint(b, row)
                    missing.remove(h)
                    scores[h] = row["score"]
        assert not missing, len(missing)
        report_file(inputs("step8"), [ARMS], key, scores)
        by_id = {(r["bench"], r["qid"], r["arm"]): r for r in data["rows"]}
        groups = {}
        for b, q in questions:
            x, y = (by_id[b, q, arm] for arm in ARMS)
            group = "fallback" if x["degraded"] or y["degraded"] else (
                "lost_complete" if x["evidence_all"] and not y["evidence_all"] else "other_scored")
            groups.setdefault((b, group), []).append(scores[key(b, y)] - scores[key(b, x)])
        for (bench, group), deltas in sorted(groups.items()):
            print(bench, group, len(deltas), "wins", sum(d > 0 for d in deltas),
                  "losses", sum(d < 0 for d in deltas), "net credit", round(sum(deltas), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["audit", "stage", "verify"], default="audit", nargs="?")
    run(parser.parse_args().action)
