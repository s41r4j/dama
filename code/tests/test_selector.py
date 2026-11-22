"""Unit tests for the DAMA-M selector (tiny random encoder, fake tokenizer; no downloads). Run: python tests/test_selector.py"""
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from dama_model.metrics import coverage_table, pack, tokens_to_cover
from dama_model.selector import SelectorConfig, SelectorModel, SelectorNet, collate, encode_windows, selector_loss
from dama_model import train as T


class Tok:
    """Whitespace tokenizer with a hashed vocabulary; only what the selector uses."""
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[3 + (sum(map(ord, w)) % 500) for w in t.lower().split()] for t in texts]}

    def save_pretrained(self, d):
        pass


def model(window=64, seed=0):
    from transformers import BertConfig, BertModel
    torch.manual_seed(seed)
    enc = BertModel(BertConfig(vocab_size=512, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                               max_position_embeddings=256), add_pooling_layer=False)
    cfg = SelectorConfig(base="tiny", window_tokens=window, max_line_tokens=12, max_question_tokens=10, dropout=0.0)
    return SelectorModel(Tok(), SelectorNet(enc, 32, 0.0), cfg, device="cpu")


LINES = [f"(1 May 2023) Ann: fact number {i} about topic {i % 7} and some more words" for i in range(40)]
Q = "What did Ann say about topic 3?"


def test_every_line_is_in_exactly_one_window_and_windows_fit():
    cfg = SelectorConfig(window_tokens=64, max_line_tokens=12, max_question_tokens=10)
    wins = encode_windows(Tok(), Q, LINES, cfg)
    assert len(wins) > 1
    assert [i for w in wins for i in w["lines"]] == list(range(len(LINES)))
    for w in wins:
        assert len(w["ids"]) <= 64 and len(w["ids"]) == len(w["line_of"])
        assert w["ids"][0] == Tok.cls_token_id and max(w["line_of"]) == len(w["lines"]) - 1


def test_max_lines_one_gives_one_window_per_line():
    cfg = SelectorConfig(window_tokens=64, max_line_tokens=12, max_question_tokens=10, max_lines=1)
    wins = encode_windows(Tok(), Q, LINES, cfg)
    assert len(wins) == len(LINES) and [w["lines"] for w in wins] == [[i] for i in range(len(LINES))]
    cfg3 = SelectorConfig(window_tokens=4096, max_line_tokens=12, max_question_tokens=10, max_lines=3)
    assert [len(w["lines"]) for w in encode_windows(Tok(), Q, LINES, cfg3)] == [3] * 13 + [1]


def test_line_neg_keep_drops_only_no_evidence_lines():
    import random
    m = model(window=64)
    m.cfg.max_lines = 1
    labels = [1 if i in (3, 17) else 0 for i in range(len(LINES))]
    wins = T.build_windows(m, [{"question": Q, "lines": LINES, "labels": labels}], 0.25, random.Random(0))
    ys = [y[0] for _, y in wins]
    assert sum(ys) == 2 and 2 < len(wins) < len(LINES)
    assert len(T.build_windows(m, [{"question": Q, "lines": LINES, "labels": labels}])) == len(LINES)


def test_old_selector_json_without_max_lines_still_loads():
    import json
    from dataclasses import asdict
    d = asdict(SelectorConfig()); d.pop("max_lines")
    assert SelectorConfig(**json.loads(json.dumps(d))).max_lines == 0


def test_long_line_is_truncated_not_dropped():
    cfg = SelectorConfig(window_tokens=40, max_line_tokens=500, max_question_tokens=10)
    wins = encode_windows(Tok(), Q, ["word " * 300, "short line"], cfg)
    assert [i for w in wins for i in w["lines"]] == [0, 1] and all(len(w["ids"]) <= 40 for w in wins)


def test_scores_do_not_depend_on_batching_or_padding():
    m = model()
    items = [(Q, LINES), ("Other question here?", LINES[:5]), (Q, LINES[:17])]
    a = m.score(Q, LINES)
    b = m.score_many(items, batch_tokens=64)
    c = m.score_many(items, batch_tokens=100000)
    assert a.shape == (40,) and np.all((a >= 0) & (a <= 1))
    assert np.allclose(a, b[0], atol=1e-5) and np.allclose(b[0], c[0], atol=1e-5) and np.allclose(b[2], c[2], atol=1e-5)


def test_scoring_is_deterministic():
    m = model()
    assert np.array_equal(m.score(Q, LINES), m.score(Q, LINES))


def test_loss_is_finite_with_and_without_positives():
    m = model()
    wins = encode_windows(m.tok, Q, LINES, m.cfg)[:2]
    for labels in ([[0] * len(w["lines"]) for w in wins], [[1] + [0] * (len(w["lines"]) - 1) for w in wins]):
        b = collate(wins, 0, labels)
        logits, win = m.net(b["input_ids"], b["attention_mask"], b["line_of"], b["mask"].shape[1])
        assert torch.isfinite(selector_loss(logits, win, b["labels"], b["mask"]))


def zebra_rows(n=60):
    rows, rng = [], np.random.default_rng(0)
    for k in range(n):
        gold = int(rng.integers(0, 12))
        lines = [f"(2 May 2023) Bob: filler sentence number {i}" for i in range(12)]
        lines[gold] = "(2 May 2023) Bob: the secret answer zebra is here"
        rows.append({"id": k, "question": "Where is the zebra?", "lines": lines, "labels": [int(i == gold) for i in range(12)]})
    return rows


def test_training_learns_a_simple_rule_and_save_load_round_trips():
    rows = zebra_rows()
    m = model(window=128)
    info = T.train(m, rows[:50], epochs=12, lr=2e-3, head_lr=5e-3, batch_tokens=1024, neg_keep=1.0, log=lambda *a: None)
    assert info["steps"] > 0
    hit = np.mean([int(np.argmax(m.score(r["question"], r["lines"])) == r["labels"].index(1)) for r in rows[50:]])
    assert hit >= 0.9, hit
    with tempfile.TemporaryDirectory() as d:
        m.save(d)
        from transformers import BertModel
        m2 = model(window=128, seed=5)
        m2.net.encoder = BertModel.from_pretrained(Path(d) / "encoder", add_pooling_layer=False)
        h = torch.load(Path(d) / "heads.pt")
        m2.net.line_head.load_state_dict(h["line"]); m2.net.win_head.load_state_dict(h["win"])
        a, b = m.score(rows[55]["question"], rows[55]["lines"]), m2.score(rows[55]["question"], rows[55]["lines"])
        assert np.allclose(a, b, atol=1e-5)


def test_time_budget_stops_training_cleanly():
    info = T.train(model(window=128), zebra_rows(), epochs=50, minutes=0.0, batch_tokens=256, log=lambda *a: None)
    assert info["steps"] <= 1


def test_pack_respects_budget_and_skips_what_does_not_fit():
    assert pack([0.9, 0.8, 0.7, 0.1], [50, 80, 40, 10], 100) == [0, 2, 3]
    assert pack([0.5, 0.5], [10, 10], 10) == [0]


def test_coverage_and_tokens_to_cover():
    rows = [{"s": [0.9, 0.1, 0.8], "cost": [100, 100, 100], "labels": [1, 0, 1]},
            {"s": [0.1, 0.9, 0.2], "cost": [100, 100, 100], "labels": [1, 0, 0]},
            {"s": [0.9], "cost": [10], "labels": [1], "missing": 1},
            {"s": [0.9], "cost": [10], "labels": [0]}]                      # no gold: not counted
    t = coverage_table(rows, "s", budgets=(100, 200, 300))
    assert t["n"] == 3 and t["100"] == 0.0 and abs(t["200"] - 1 / 3) < 1e-3 and abs(t["300"] - 2 / 3) < 1e-3
    assert tokens_to_cover(rows[0], rows[0]["s"]) == 200 and tokens_to_cover(rows[1], rows[1]["s"]) == 300


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)


def test_window_probability_and_fit_steps():
    from dama_model.train import fit_steps
    assert fit_steps(8163, 170, 1.29) == int(0.97 * 170 * 60 / 1.29) and fit_steps(100, 170, 0.01) == 100 and fit_steps(10, 0.001, 5) == 1
    assert fit_steps(9000, 190, 1.29, done=250, elapsed_s=400) == 250 + int(0.97 * (190 * 60 - 400) / 1.29)
    assert fit_steps(9000, 1, 1.29, done=250, elapsed_s=400) == 251                       # budget already spent
    m = model()
    items = [(Q, LINES), ("Other question here?", LINES[:5])]
    s, w = m.score_many(items, with_window=True)
    assert len(s) == 2 and len(w) == 2 and all(0.0 <= x <= 1.0 for x in w)
    assert np.allclose(s[0], m.score_many(items)[0]) and len(encode_windows(m.tok, Q, LINES, m.cfg)) > 1


def test_fit_schedule_shrinks_the_plan_to_the_budget():
    import time as _t
    rows, seen = zebra_rows(), []
    slow = lambda *a: (seen.append(a[0]), _t.sleep(0.0))
    info = T.train(model(window=128), rows, epochs=30, minutes=60.0, batch_tokens=256, fit_schedule=True, probe_steps=3, log=slow)
    assert info["schedule_steps"] <= info["planned_steps"] and info["steps"] == info["schedule_steps"]
    assert any("fit_schedule:" in str(x) for x in seen)


def test_save_writes_safetensors_heads_and_provenance_and_old_saves_still_load():
    m = model(window=128)
    with tempfile.TemporaryDirectory() as d:
        m.save(d, provenance={"rows": 3})
        assert (Path(d) / "heads.safetensors").exists() and (Path(d) / "heads.pt").exists()
        assert json.loads((Path(d) / "provenance.json").read_text()) == {"rows": 3}
        from dama_model.selector import _heads
        a = _heads(Path(d), "line")
        (Path(d) / "heads.safetensors").unlink()                       # an older save: heads.pt only
        b = _heads(Path(d), "line")
        assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_batches_keep_every_window_of_negative_questions():
    import random
    from dama_model import train as T
    wins = [({"ids": [1] * 10, "lines": [0]}, [1]),                 # evidence window: always kept
            ({"ids": [1] * 10, "lines": [0]}, [0]),                 # empty window of an answerable question
            ({"ids": [1] * 10, "lines": [0], "keep": True}, [0])]   # window of an evidence-absent question
    kept = sorted(k for b in T.batches(wins, 1000, random.Random(0), neg_keep=0.0) for k in b)
    assert kept == [0, 2]
