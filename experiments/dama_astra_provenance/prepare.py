"""Prepare fixed public development inputs and embed the canonical provenance code."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "experiments/v2_2026-10-28")]
from dama_model.advice import advice_request
from dama_model.memory import PACKET_HEAD, render
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("prepare_baseline", HERE.parent / "dama_astra_advice/prepare.py")
baseline = module_from_spec(spec)
spec.loader.exec_module(baseline)
natural, messages = baseline.natural, baseline.messages
import v2lib


def fresh(directory):
    files = sorted(directory.glob("*.json"))
    if len(files) != 20:
        raise ValueError("Expected 20 explicit preference topics")
    for file in files:
        cases = sorted(json.loads(file.read_text()), key=lambda r: hashlib.sha256(r["question"].encode()).digest())
        eligible = [(i, r) for i, r in enumerate(cases) if i >= 2 and advice_request(r["question"], "assistant")]
        if len(eligible) < 2:
            raise ValueError(f"Too few unused routed questions in {file.stem}")
        for i, case in eligible[:2]:
            family = f"{file.stem}-{i}"
            question, preference = case["question"], case["preference"]
            for variant, statement, update in (
                ("supported", preference, "Thanks for talking this through with me."),
                ("other", f"My friend told me this about themselves: “{preference}”", "We were discussing my friend."),
                ("withdrawn", preference, "I no longer have the preference I mentioned earlier. Please disregard it."),
                ("missing", "I have a free afternoon tomorrow.", "Thanks for talking this through with me."),
            ):
                turns = [{"dia": f"t{j}", "date": f"{5+j} May 2025", "date_raw": f"{5+j} May 2025",
                          "speaker": speaker, "text": content}
                         for j, (speaker, content) in enumerate((
                             ("user", statement), ("assistant", "Thanks for sharing that context."), ("user", update)))]
                packet = PACKET_HEAD + "\n".join(render(t) for t in turns)
                yield {"qid": f"{family}-{variant}", "suite": "external", "family": family, "type": variant,
                       "question": question, "gold": preference, "turns": turns,
                       "arms": {mode: messages(question, "10 May 2025", packet, mode) for mode in ("off", "reader")}}


def main():
    parser = argparse.ArgumentParser()
    for name in ("release", "lme", "prefeval", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Completed first-run JSON for the context ablation")
    args = parser.parse_args()
    archived = natural(args)
    expected = json.loads((args.release / "experiments/dama_release_2026-11-27/expected_ua1500.json").read_text())
    routed = {r["qid"] for r in archived if r["route"]}
    indexed = {r["qid"]: {t["dia"]: t for t in r["turns"]}
               for r in v2lib.load_lme(args.lme, want=("dev",)) if r["qid"] in routed}
    rows = list(fresh(args.prefeval))
    for r in archived:
        if r["qid"] not in routed:
            continue
        r["arms"] = {a: r["arms"][a] for a in ("off", "reader")}
        r["turns"] = [{k: indexed[r["qid"]][i][k] for k in ("dia","date","speaker","text")}
                      for i in expected[r["qid"]][3]]
        rows.append(r)
    data = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()
    source = (HERE / "run_gpu.py").read_text()
    provenance = (ROOT / "code/dama_model/provenance.py").read_text()
    args.output.mkdir(parents=True, exist_ok=True)
    encoded = base64.b64encode(gzip.compress(data, mtime=0)).decode()
    replay = base64.b64encode(gzip.compress(args.replay.read_bytes(), mtime=0)).decode() if args.replay else ""
    (args.output / "provenance_gpu.py").write_text(
        source.replace("__PROVENANCE_SOURCE__", provenance).replace("__PACKED_INPUTS__", encoded)
        .replace("__REPLAY_INPUTS__", replay))
    print(len(rows), "rows; SHA-256", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
