"""Prepare fixed, replayable reader inputs from release packets and public development data."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "experiments/v2_2026-10-28")]
import v2lib as L
from dama_agent.hybrid import SparseIndex
from dama_model.advice import advice_request, recover_user_turn
from dama_model.memory import DamaMemory, PACKET_HEAD, ntok, pair_text, render


def messages(question, date, packet, mode):
    mem = DamaMemory(None, None, advice_mode=mode)
    return mem.messages(question, "assistant", date, {"text": packet})


def natural(args):
    exp = args.release / "experiments"
    expected = json.loads((exp / "dama_release_2026-11-27/expected_ua1500.json").read_text())
    method = exp / "dama_e2e_2026-11-22/out_anon3/paper/methods/e2e_ua1500.jsonl"
    saved = {r["qid"]: r for r in map(json.loads, method.read_text().splitlines()) if r["bench"] == "lme"}
    items = L.load_lme(args.lme, want=("dev",))
    if {r["qid"] for r in items} != set(saved) or len(items) != 218:
        raise ValueError("Release and dev question IDs differ")
    output = []
    for item in items:
        qid, question, turns = item["qid"], item["question"], item["turns"]
        positions = {t["dia"]: i for i, t in enumerate(turns)}
        selected = [positions[d] for d in expected[qid][3]]
        def packet(indices):
            return PACKET_HEAD + "\n".join(render(turns[i], True) for i in indices)
        original = packet(selected)
        if original != saved[qid]["context"]:
            raise ValueError(f"Baseline packet mismatch for {qid}")
        route = advice_request(question, "assistant")
        chosen, added = selected, None
        if route:
            sparse = SparseIndex()
            sparse.add([pair_text(t) for t in turns])
            costs = [ntok(render(t)) + 1 for t in turns]
            chosen, added = recover_user_turn(question, turns, selected, costs, sparse, 1500)
            if sum(costs[i] for i in chosen) > 1500:
                raise ValueError("Packet overflow")
        evidence = set(item["evidence"])
        after = {turns[i]["dia"] for i in chosen}
        output.append({"qid": qid, "suite": "lme", "family": qid, "type": item["type"],
                       "question": question, "gold": item["gold"], "route": route, "added": added,
                       "abs": item["abs"], "base_score": saved[qid]["correct_mean"],
                       "coverage_before": evidence <= set(expected[qid][3]) if evidence else None,
                       "coverage_after": evidence <= after if evidence else None,
                       "arms": {mode: messages(question, item["date"], packet(chosen) if mode in
                               ("lookup", "both") else original, mode)
                                for mode in ("off", "reader", "lookup", "both")} if route else {}})
    return output


def external(directory):
    """Two rows per topic by stable hash, not selected on route, content, or model output."""
    files = sorted(directory.glob("*.json"))
    if len(files) != 20:
        raise ValueError("Expected 20 PrefEval explicit preference topics")
    rows = []
    for file in files:
        cases = json.loads(file.read_text())
        for i, case in enumerate(sorted(cases, key=lambda c: hashlib.sha256(
                c["question"].encode()).digest())[:2]):
            family = f"{file.stem}-{i}"
            question, pref = case["question"], case["preference"]
            for variant, line in [("supported", "user: " + pref),
                                  ("other", "user: My friend wrote this about themselves: " + pref),
                                  ("missing", "user: I have a free afternoon tomorrow.")]:
                ctx = PACKET_HEAD + "[m:s1:1] (5 May 2025) " + line
                rows.append({"qid": f"{family}-{variant}", "suite": "external", "family": family,
                             "type": variant, "question": question, "gold": pref,
                             "route": advice_request(question, "assistant"),
                             "arms": {m: messages(question, "6 May 2025", ctx, m) for m in ("off", "reader")}})
    return rows


def main():
    p = argparse.ArgumentParser()
    for k in ("release", "lme", "prefeval", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--manifest", type=Path, help="Optional compressed input file for the local quantized-reader check")
    a = p.parse_args()
    rows = natural(a) + external(a.prefeval)
    a.output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
    compressed = gzip.compress(payload, mtime=0)
    if a.manifest:
        a.manifest.write_bytes(compressed)
    packed = base64.b64encode(compressed).decode()
    runner = Path(__file__).with_name("run_gpu.py").read_text()
    (a.output / "astra_gpu.py").write_text(runner.replace("__PACKED_INPUTS__", packed))
    print("payload sha256", hashlib.sha256(payload).hexdigest(), "rows", len(rows),
          "script bytes", (a.output / "astra_gpu.py").stat().st_size)
    print("LME", len([r for r in rows if r["suite"] == "lme"]), "parity verified")

if __name__ == "__main__":
    main()
