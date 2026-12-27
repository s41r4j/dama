"""Audit private Step 9 fit and paired dev reads. No remote actions."""
import gzip
import hashlib
import json
import math

from v2_step3_report import FAST, HERE, _validate, fingerprint
from v2_step6 import inputs, verified_scores
from train_links import SHA


def audit():
    fit = json.loads((HERE / "out_step9_cpu/event_link.json").read_text())
    assert fit["source"] == SHA and len(fit["weights"]) == 13
    assert all(map(math.isfinite, fit["weights"]))
    for split in ("train", "valid"):
        assert 0 < fit[split+"_positive"] < fit[split+"_pairs"]
    assert 0 <= fit["valid_auc"] <= 1
    print({k:v for k,v in fit.items() if k not in ("weights", "source")})
    with gzip.open(inputs("step9"), "rt") as f:
        data = json.load(f)
    assert data["mode"] == "step9"
    assert data["model"] == json.loads((HERE/"out_step8_cpu/step8_summary.json").read_text())["model"]
    key, scores = verified_scores()
    for bench in ("beam", "lme"):
        for r in json.loads((HERE/f"out_step8_reader/v2step8_{bench}_complete.json").read_text()):
            _validate(bench, r)
            h = fingerprint(bench, r)
            assert scores.setdefault(h, r["score"]) == r["score"]
    arms = ("adapt_gate", "linked")
    rows = {}
    pending = set()
    for r in data["rows"]:
        b, q, a = r["bench"], r["qid"], r["arm"]
        assert (b, q, a) not in rows and a in arms
        assert 0 < r["rendered_tokens"] <= 1500 and 0 < r["budget_tokens"] <= 1500
        assert hashlib.sha256(r["packet"].encode()).hexdigest() == r["sha"]
        rows[b, q, a] = r
        digest = key(b, r)
        if digest not in scores:
            pending.add(digest)
    assert len(rows) == 2096
    for b in ("lme", "locomo", "beam"):
        ids = json.loads((FAST/f"out_colab_stage1b/{b}_qids.json").read_text())
        pairs = [(rows[b,q,arms[0]], rows[b,q,arms[1]]) for q in ids]
        assert all(x["question"] == y["question"] and x["hid"] == y["hid"]
                   and x["rules"] == y["rules"] for x,y in pairs)
        clean = [(x,y) for x,y in pairs if not x["degraded"] and not y["degraded"]]
        print(b, "paired", len(pairs), "both scored", len(clean),
              "changed", sum(x["sha"] != y["sha"] for x,y in clean),
              "complete gained", sum(x["evidence_all"] is False and y["evidence_all"] is True for x,y in clean),
              "lost", sum(x["evidence_all"] is True and y["evidence_all"] is False for x,y in clean),
              "net hits", sum(y["evidence_hits"]-x["evidence_hits"] for x,y in clean))
    for arm in arms:
        print(arm, data["summary"][arm]["all"])
    print("Uncached reader prompts", len(pending))


if __name__ == "__main__":
    audit()
