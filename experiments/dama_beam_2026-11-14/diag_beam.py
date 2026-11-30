"""Run A's diagnostics (README "Run A", rule D6 and the pool / packet evidence shares). numpy only:

    python diag_beam.py OUT_DIR [--report PATH]

Reads OUT_DIR/**/beam_<tag>_packets.jsonl (the `diag` field per question) and the judged rows, and the BEAM questions
for their types (from the pinned parquet, downloaded to OUT_DIR/beam_data if needed). The paired comparisons of
rules C2 and D1-D5 come from merge_beam.py --comps.
"""
import argparse
import glob
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from dmbm import beam as BE


def auroc(pos, neg):
    """P(score of a random positive > score of a random negative), ties count half. None if a side is empty."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--report"); ap.add_argument("--scorer", default="synth_ua")
    a = ap.parse_args(argv)
    pk = [json.loads(l) for f in glob.glob(f"{a.dir}/**/beam_*_packets.jsonl", recursive=True) for l in open(f)]
    data = Path(a.dir) / "beam_data"; data.mkdir(exist_ok=True)
    qtype, has_ev = {}, {}
    for split in sorted({r["qid"].split(":")[0].replace("beam", "") for r in pk}):
        rows = BE.load(BE.download(split, data))
        for row in rows:
            for q in BE.questions(row, f"beam{split}:{row['conversation_id']}"):
                qtype[q["qid"]], has_ev[q["qid"]] = q["type"], bool(q["evidence"])
    pk = [r for r in pk if r.get("diag") and r["qid"] in qtype]
    out = [f"# Run A diagnostics ({len(pk)} questions)", ""]
    for name, f in (("abstention questions vs the rest", lambda r: qtype[r["qid"]] == "abstention"),
                    ("questions without evidence vs the rest", lambda r: not has_ev[r["qid"]])):
        out.append(f"## D6: {name} (scorer `{a.scorer}`; AUROC = P(answerable scores higher))")
        for key in ("win_max", "max", "top5"):
            pos = [r["diag"][a.scorer][key] for r in pk if not f(r) and r["diag"][a.scorer].get(key) is not None]
            neg = [r["diag"][a.scorer][key] for r in pk if f(r) and r["diag"][a.scorer].get(key) is not None]
            au = auroc(pos, neg)
            out.append(f"- {key}: AUROC {au:.3f} (n {len(pos)} / {len(neg)}); median {np.median(pos):.3f} vs {np.median(neg):.3f}" if au is not None
                       else f"- {key}: not available")
        out.append("")
    ev = [r for r in pk if has_ev[r["qid"]]]
    mean = lambda k: 100 * float(np.mean([r["diag"][k] for r in ev if r["diag"].get(k) is not None]))
    out += ["## Evidence messages reached (evidence questions)", "", f"- pool {mean('pool_evidence'):.1f}%, lines the selector reads "
            f"{mean('read_evidence'):.1f}%"]
    for arm in sorted({k for r in pk for k in (r.get("lines") or {})}):
        n = sum(1 for r in ev if (r.get("lines") or {}).get(arm) is not None)
        out.append(f"- `{arm}`: lines for {n} questions")
    out.append(f"- gold lines cut at the cap: {sum(bool(r['diag'].get('gold_cut')) for r in pk)}")
    text = "\n".join(out) + "\n"
    if a.report:
        Path(a.report).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
