"""Baseline (2026-11-29): Qwen3.5-9B searches the history itself (SEARCH / READ / ANSWER), on run 3's 518 dev questions.

README rules. Reader and judges as e2e run 3. Local dry run (no /kaggle): DAMA_GREP_FAKE=1 uses a scripted fake reader,
DAMA_GREP_N questions per bench, DAMA_GREP_LME / DAMA_GREP_LOCOMO paths, no judges.
"""
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

CONFIG = {"limit_h": 6.0, "max_actions": 10, "max_prompt": 16000, "step_new": 400, "hits": 15, "read_max": 30, "cut": 300}
_OVR = os.environ.get("DAMA_GREP_CONFIG") or r'''__CONFIG__'''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
EXPECT = json.loads(r'''__QIDS__''') if not os.environ.get("DAMA_GREP_QIDS") else json.loads(Path(os.environ["DAMA_GREP_QIDS"]).read_text())
KAGGLE = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) and not os.environ.get("DAMA_GREP_OUT")
OUT = Path("/kaggle/working") if KAGGLE else Path(os.environ.get("DAMA_GREP_OUT", "out_local"))
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R = {"config": CONFIG, "errors": {}, "notes": [], "settings": {}}


def hours():
    return (time.time() - T0) / 3600


def log(*a):
    msg = f"[{(time.time() - T0) / 60:7.1f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "run.log", "a") as f:
        f.write(msg + "\n")


def save():
    (OUT / "results_grep.json").write_text(json.dumps(R, indent=1, default=str))


def code_root():
    hits = glob.glob("/kaggle/input/**/dama_model/memory.py", recursive=True)
    return Path(min(hits, key=len)).parents[1] if hits else Path(__file__).resolve().parents[2]


root = code_root()
code = root / "code" if (root / "code").exists() else root
sys.path.insert(0, str(code))
exp = root / "experiments" if (root / "experiments").exists() else Path(glob.glob("/kaggle/input/**/experiments", recursive=True)[0])
sys.path.insert(0, str(exp / "v2_2026-10-28"))
import numpy as np                                                      # noqa: E402
import v2lib as L                                                       # noqa: E402
from dama_model.memory import READER_MAX_NEW, READER_RULES, ntok, parse_answer, render   # noqa: E402

TOOLS = """You cannot see the conversation history directly. It is a numbered list of lines (L1, L2, ...), one per message, in time order; each line is "[m:<id>] (<date>) <speaker>: <text>". The first message tells you how many lines there are and which dates they cover.
Find what you need with these actions. End every reply with exactly one action line, then stop and wait for its result (only the first action line of a reply is run):
SEARCH: <pattern>   lines that match the pattern (a case-insensitive regular expression, for example: pottery|ceramic|clay), at most 15
READ: <a>-<b>       lines a to b, at most 30 (for example READ: 120-140, to see the messages around a match)
ANSWER: <answer>    your final answer; before it, write NOTES as the rules below say
You have at most 10 actions. Messages may word things differently from the question, so search with several different words. The MEMORY in the rules below is every line you have read with SEARCH and READ.

"""
FORCE = "Stop searching now. Using only the lines you have read, write NOTES and then the final line that starts with \"ANSWER:\"."
NUDGE = "RESULT: You have not searched the history yet. Use SEARCH (and READ) to find the relevant lines before you answer. One action per reply."
ACT = re.compile(r"^\s*(SEARCH|READ|ANSWER)\s*:\s*(.*)$", re.I)


def data():
    loc = Path(os.environ.get("DAMA_GREP_LOCOMO", "/tmp/locomo10.json"))
    if not loc.exists():
        import urllib.request
        urllib.request.urlretrieve("https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json", loc)
    convs, lq = L.load_locomo(loc)
    loco = [dict(q, turns=convs[q["ci"]]["turns"], style="two_people", date=None) for q in lq if EXPECT.get(q["qid"]) == "locomo"]
    lp = Path(os.environ.get("DAMA_GREP_LME", "/tmp/longmemeval_s_cleaned.json"))
    if not lp.exists():
        import urllib.request
        urllib.request.urlretrieve(L.LME_URL, lp)
    lme = [dict(it, style="assistant") for it in L.load_lme(lp, want=("dev",)) if EXPECT.get(it["qid"]) == "lme"]
    n = int(os.environ.get("DAMA_GREP_N", 10**9))
    loco, lme = loco[:n], lme[:n]
    R["settings"]["items"] = {"locomo": len(loco), "lme": len(lme)}
    return lme, loco


class Episode:
    def __init__(self, q):
        self.q, self.lines = q, [render(t, True) for t in q["turns"]]
        self.low = [x.lower() for x in self.lines]
        self.ev = {j for j, t in enumerate(q["turns"]) if t["dia"] in set(q["evidence"])}
        ts = q["turns"]
        head = f"The history has {len(ts)} lines (L1 to L{len(ts)}), from {ts[0]['date']} to {ts[-1]['date']}.\n"
        date = f"CURRENT DATE: {q['date']}\n" if q["style"] == "assistant" else ""
        self.msgs = [{"role": "system", "content": TOOLS + READER_RULES[q["style"]]},
                     {"role": "user", "content": f"{head}{date}QUESTION: {q['question']}"}]
        self.seen, self.actions, self.ptoks, self.peak, self.done, self.raw, self.forced = set(), [], 0, 0, False, "", None
        self.multi, self.nudged = 0, False

    def show(self, js):
        self.seen |= set(js)
        return "\n".join(f"L{j + 1}: {self.lines[j][:CONFIG['cut']]}" for j in js)

    def act(self, kind, arg):
        if kind == "SEARCH":
            pat = arg.strip().strip("`\"'")
            try:
                rx = re.compile(pat, re.I)
            except re.error:
                rx = re.compile(re.escape(pat), re.I)
            hit = [j for j, x in enumerate(self.lines) if rx.search(x)] if pat else []
            more = len(hit) - CONFIG["hits"]
            body = self.show(hit[:CONFIG["hits"]]) or "(no matching lines)"
            return f"RESULT ({len(hit)} matching lines):\n{body}" + (f"\n... {more} more matching lines; use a more specific pattern or READ." if more > 0 else "")
        m = re.match(r"\s*L?(\d+)\s*[-–:,\s]\s*L?(\d+)", arg) or re.match(r"\s*L?(\d+)", arg)
        if not m:
            return "RESULT: READ needs a line range, for example READ: 10-25."
        a = int(m.group(1)); b = int(m.group(2)) if m.lastindex and m.lastindex >= 2 else a
        a, b = max(1, min(a, b)), min(len(self.lines), max(a, b), max(1, min(a, b)) + CONFIG["read_max"] - 1)
        return f"RESULT (L{a} to L{b}):\n{self.show(range(a - 1, b)) or '(no lines)'}"

    def step(self, reply, ptok):
        self.ptoks += ptok; self.peak = max(self.peak, ptok)
        reply = reply or ""
        self.msgs.append({"role": "assistant", "content": reply})
        if self.forced is not None:
            self.done, self.raw = True, reply; return
        lines = reply.strip().split("\n")
        first = next((k for k, l in enumerate(lines) if ACT.match(l)), None)
        if first is None:                                   # no action line: the reply is the final answer
            self.done, self.raw = True, reply; return
        self.multi += sum(1 for l in lines[first + 1:] if ACT.match(l)) > 0
        kind, arg = ACT.match(lines[first]).group(1).upper(), ACT.match(lines[first]).group(2)
        reply = "\n".join(lines[:first + 1])               # only the first action runs; the rest of the reply is cut
        self.msgs[-1] = {"role": "assistant", "content": reply}
        if kind == "ANSWER":
            if not self.actions and not self.nudged:        # one nudge: search before answering
                self.nudged = True
                self.msgs.append({"role": "user", "content": NUDGE}); return
            self.done, self.raw = True, reply; return
        self.actions.append(kind)
        self.msgs.append({"role": "user", "content": self.act(kind, arg)})

    def need_force(self):
        est = (self.peak or 0) + ntok(self.msgs[-1]["content"]) + ntok(self.msgs[-2]["content"]) + 50
        return len(self.actions) >= CONFIG["max_actions"] or est > CONFIG["max_prompt"]

    def row(self):
        q = self.q
        r = {"method": "grep_agent", "qid": q["qid"], "bench": q["bench"], "question": q["question"], "gold": q["gold"],
             "raw": self.raw, "answer": parse_answer(self.raw), "parsed": "ANSWER:" in self.raw, "steps": len(self.actions),
             "searches": self.actions.count("SEARCH"), "reads": self.actions.count("READ"), "forced": self.forced, "nudged": self.nudged, "multi_action_replies": self.multi,
             "prompt_tokens_total": self.ptoks, "prompt_tokens_peak": self.peak, "lines_seen": len(self.seen),
             "evidence_seen_all": (self.ev <= self.seen) if self.ev else None,
             "evidence_seen_share": round(len(self.ev & self.seen) / len(self.ev), 3) if self.ev else None, "done": self.done}
        if q["bench"] == "locomo":
            r.update(ci=q["ci"], cat=q["cat"])
        else:
            r.update(type=q["type"], abs=q["abs"])
        return r


class FakeCli:
    """Dry run: search the question's longest word, read around the first hit, then answer."""
    def __call__(self, convs, max_new=40, **kw):
        out = []
        for c in convs:
            k = sum(m["role"] == "assistant" for m in c)
            w = max(re.findall(r"[A-Za-z]{4,}", c[1]["content"].split("QUESTION:")[-1]) or ["the"], key=len)
            hit = re.search(r"^L(\d+):", c[-1]["content"], re.M) if k else None
            if k == 0 and len(c[1]["content"]) % 2:                       # answers at once: tests the nudge
                out.append("NOTES: none\nANSWER: Not mentioned in the conversation."); continue
            nudged = c[-1]["content"] == NUDGE
            out.append(f"NOTES: none\nANSWER: unknown" if (k >= 2 and not nudged) or k >= 3 or c[-1]["content"].endswith(FORCE) else
                       (f"SEARCH: {w}\nREAD: 1-30\nRESULT: invented\nANSWER: invented" if k == 0 or nudged else
                        f"READ: {int(hit.group(1))}-{int(hit.group(1)) + 3}" if hit else "ANSWER: unknown"))
        return out, [sum(ntok(m["content"]) for m in c) for c in convs], [1.0] * len(convs)


def run_bench(cli, items, stop_h):
    eps, t = [Episode(q) for q in items], time.time()
    for k in range(CONFIG["max_actions"] + 3):
        live = [e for e in eps if not e.done]
        if not live:
            break
        if hours() > stop_h:
            R["notes"].append(f"{items[0]['bench']}: stopped at step {k} with {len(live)} episodes open: time"); break
        for e in live:
            if e.forced is None and k > 0 and e.need_force():
                e.forced = "actions" if len(e.actions) >= CONFIG["max_actions"] else "tokens"
                e.msgs[-1] = {"role": "user", "content": e.msgs[-1]["content"] + "\n\n" + FORCE}
        for final in (False, True):
            grp = [e for e in live if (e.forced is not None) == final]
            if not grp:
                continue
            cap = READER_MAX_NEW[grp[0].q["style"]] if final else CONFIG["step_new"]
            texts, ptoks, _ = cli([e.msgs for e in grp], max_new=cap)
            for e, x, p in zip(grp, texts, ptoks):
                e.step(x, p)
        log(f"{items[0]['bench']} step {k}: {sum(e.done for e in eps)}/{len(eps)} done")
    rows = [e.row() for e in eps if e.done]
    R["settings"].setdefault("bench", {})[items[0]["bench"]] = {"done": len(rows), "of": len(eps), "minutes": round((time.time() - t) / 60, 1),
                                                                "wall_s_per_question": round((time.time() - t) / max(1, len(eps)), 2)}
    return rows


def write_rows(rows):
    with open(OUT / "grep_agent.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    lme, loco = data()
    log("items:", R["settings"]["items"]); save()
    rows = []
    if os.environ.get("DAMA_GREP_FAKE"):
        for items in (lme, loco):
            rows += run_bench(FakeCli(), items, CONFIG["limit_h"])
        write_rows(rows); save(); log("dry run done"); return
    sys.path.insert(0, str(exp / "v3b_2026-11-01"))
    import dama_paper_v3b as B3
    if not B3.Bm.install_vllm(B3.VLLM):
        R["errors"]["vllm"] = "install failed"; save(); return
    srv = B3.Srv("Qwen/Qwen3.5-9B", "0,1", 8016, max_len=40960, util=0.92, max_seqs=64)
    if not srv.start():
        R["errors"]["reader"] = "did not serve"; save(); return
    try:
        cli = B3.Cli("Qwen/Qwen3.5-9B", 8016, conc=48)
        rows += run_bench(cli, lme, CONFIG["limit_h"] - 1.6)
        write_rows(rows); save()
        rows += run_bench(cli, loco, CONFIG["limit_h"] - 0.9)
        write_rows(rows); save()
    finally:
        srv.stop()
    judges = {"qwen": B3.JUDGE_ID, "llama": "unsloth/Llama-3.1-8B-Instruct"}
    for jk, model in judges.items():
        j = B3.Srv(model, "0,1", 8016, max_len=8192, util=0.90, max_seqs=128)
        if not j.start():
            R["errors"][f"judge_{jk}"] = f"{model} did not serve"; continue
        try:
            B3.Bm.judge(B3.Cli(model, 8016, conc=64), rows)
            for r in rows:
                r[f"{jk}_label"] = bool(r["qwen_correct"])
        finally:
            j.stop()
    for r in rows:
        got = [r[f"{jk}_label"] for jk in judges if f"{jk}_label" in r]
        r["correct_mean"] = float(np.mean(got)) if got else None
    R["settings"]["judges"] = judges
    write_rows(rows); save()
    log("grep done; errors:", R["errors"] or "none")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        R["errors"]["main"] = traceback.format_exc()[-3000:]
        log("ERROR", R["errors"]["main"])
        save()
        raise
