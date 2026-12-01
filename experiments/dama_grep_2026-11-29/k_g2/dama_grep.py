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
_OVR = os.environ.get("DAMA_GREP_CONFIG") or r''''''
CONFIG.update(json.loads(_OVR) if _OVR.startswith("{") else {})
EXPECT = json.loads(r'''{"conv-41:q32": "locomo", "conv-41:q64": "locomo", "conv-30:q38": "locomo", "conv-41:q3": "locomo", "conv-26:q150": "locomo", "conv-30:q78": "locomo", "conv-30:q39": "locomo", "conv-26:q133": "locomo", "conv-26:q72": "locomo", "conv-42:q159": "locomo", "conv-30:q67": "locomo", "conv-41:q68": "locomo", "conv-26:q30": "locomo", "conv-42:q56": "locomo", "conv-26:q129": "locomo", "conv-26:q14": "locomo", "conv-41:q49": "locomo", "conv-42:q194": "locomo", "conv-26:q86": "locomo", "conv-41:q35": "locomo", "conv-42:q76": "locomo", "conv-42:q62": "locomo", "conv-26:q142": "locomo", "conv-41:q29": "locomo", "conv-41:q131": "locomo", "conv-41:q6": "locomo", "conv-42:q113": "locomo", "conv-42:q54": "locomo", "conv-41:q139": "locomo", "conv-42:q55": "locomo", "conv-41:q88": "locomo", "conv-26:q120": "locomo", "conv-41:q121": "locomo", "conv-41:q36": "locomo", "conv-42:q74": "locomo", "conv-26:q138": "locomo", "conv-42:q65": "locomo", "conv-42:q69": "locomo", "conv-30:q28": "locomo", "conv-41:q67": "locomo", "conv-30:q55": "locomo", "conv-30:q31": "locomo", "conv-42:q150": "locomo", "conv-42:q174": "locomo", "conv-41:q26": "locomo", "conv-41:q147": "locomo", "conv-42:q85": "locomo", "conv-42:q179": "locomo", "conv-41:q53": "locomo", "conv-42:q20": "locomo", "conv-42:q191": "locomo", "conv-42:q117": "locomo", "conv-41:q8": "locomo", "conv-42:q146": "locomo", "conv-30:q47": "locomo", "conv-41:q142": "locomo", "conv-26:q134": "locomo", "conv-26:q75": "locomo", "conv-42:q169": "locomo", "conv-42:q89": "locomo", "conv-42:q14": "locomo", "conv-26:q2": "locomo", "conv-42:q49": "locomo", "conv-26:q44": "locomo", "conv-42:q193": "locomo", "conv-26:q145": "locomo", "conv-42:q124": "locomo", "conv-42:q70": "locomo", "conv-42:q154": "locomo", "conv-30:q11": "locomo", "conv-42:q38": "locomo", "conv-41:q24": "locomo", "conv-41:q126": "locomo", "conv-26:q103": "locomo", "conv-41:q128": "locomo", "conv-42:q52": "locomo", "conv-41:q89": "locomo", "conv-42:q192": "locomo", "conv-41:q33": "locomo", "conv-41:q133": "locomo", "conv-41:q103": "locomo", "conv-26:q70": "locomo", "conv-42:q178": "locomo", "conv-42:q112": "locomo", "conv-41:q127": "locomo", "conv-41:q75": "locomo", "conv-26:q121": "locomo", "conv-41:q137": "locomo", "conv-41:q21": "locomo", "conv-26:q108": "locomo", "conv-42:q185": "locomo", "conv-41:q83": "locomo", "conv-26:q21": "locomo", "conv-42:q197": "locomo", "conv-42:q126": "locomo", "conv-41:q69": "locomo", "conv-26:q19": "locomo", "conv-42:q157": "locomo", "conv-41:q65": "locomo", "conv-42:q170": "locomo", "conv-41:q58": "locomo", "conv-30:q22": "locomo", "conv-26:q93": "locomo", "conv-26:q151": "locomo", "conv-26:q98": "locomo", "conv-26:q84": "locomo", "conv-42:q18": "locomo", "conv-41:q117": "locomo", "conv-41:q51": "locomo", "conv-26:q57": "locomo", "conv-42:q116": "locomo", "conv-26:q115": "locomo", "conv-26:q85": "locomo", "conv-26:q35": "locomo", "conv-42:q188": "locomo", "conv-41:q96": "locomo", "conv-41:q71": "locomo", "conv-42:q90": "locomo", "conv-42:q28": "locomo", "conv-41:q45": "locomo", "conv-41:q122": "locomo", "conv-42:q102": "locomo", "conv-30:q73": "locomo", "conv-42:q37": "locomo", "conv-30:q23": "locomo", "conv-41:q97": "locomo", "conv-26:q47": "locomo", "conv-42:q165": "locomo", "conv-26:q1": "locomo", "conv-26:q64": "locomo", "conv-30:q7": "locomo", "conv-26:q62": "locomo", "conv-30:q56": "locomo", "conv-30:q2": "locomo", "conv-26:q137": "locomo", "conv-41:q56": "locomo", "conv-41:q72": "locomo", "conv-41:q124": "locomo", "conv-26:q39": "locomo", "conv-41:q7": "locomo", "conv-41:q34": "locomo", "conv-30:q35": "locomo", "conv-42:q51": "locomo", "conv-42:q42": "locomo", "conv-26:q18": "locomo", "conv-42:q137": "locomo", "conv-42:q129": "locomo", "conv-30:q19": "locomo", "conv-26:q79": "locomo", "conv-42:q110": "locomo", "conv-42:q156": "locomo", "conv-41:q39": "locomo", "conv-41:q31": "locomo", "conv-42:q75": "locomo", "conv-41:q9": "locomo", "conv-26:q114": "locomo", "conv-41:q109": "locomo", "conv-26:q106": "locomo", "conv-42:q95": "locomo", "conv-42:q23": "locomo", "conv-26:q16": "locomo", "conv-30:q40": "locomo", "conv-41:q23": "locomo", "conv-41:q132": "locomo", "conv-26:q80": "locomo", "conv-41:q145": "locomo", "conv-26:q74": "locomo", "conv-26:q132": "locomo", "conv-30:q65": "locomo", "conv-42:q91": "locomo", "conv-26:q110": "locomo", "conv-42:q31": "locomo", "conv-42:q30": "locomo", "conv-42:q187": "locomo", "conv-42:q167": "locomo", "conv-30:q30": "locomo", "conv-42:q10": "locomo", "conv-26:q125": "locomo", "conv-41:q70": "locomo", "conv-26:q147": "locomo", "conv-42:q84": "locomo", "conv-26:q104": "locomo", "conv-41:q95": "locomo", "conv-30:q27": "locomo", "conv-42:q26": "locomo", "conv-42:q77": "locomo", "conv-30:q10": "locomo", "conv-30:q51": "locomo", "conv-41:q2": "locomo", "conv-42:q135": "locomo", "conv-42:q152": "locomo", "conv-42:q3": "locomo", "conv-26:q23": "locomo", "conv-41:q74": "locomo", "conv-42:q53": "locomo", "conv-41:q101": "locomo", "conv-30:q4": "locomo", "conv-26:q97": "locomo", "conv-42:q134": "locomo", "conv-41:q13": "locomo", "conv-41:q50": "locomo", "conv-42:q144": "locomo", "conv-30:q18": "locomo", "conv-26:q31": "locomo", "conv-26:q148": "locomo", "conv-41:q37": "locomo", "conv-30:q70": "locomo", "conv-42:q147": "locomo", "conv-42:q141": "locomo", "conv-26:q26": "locomo", "conv-42:q139": "locomo", "conv-30:q36": "locomo", "conv-42:q34": "locomo", "conv-26:q111": "locomo", "conv-30:q5": "locomo", "conv-30:q3": "locomo", "conv-42:q172": "locomo", "conv-30:q46": "locomo", "conv-41:q146": "locomo", "conv-26:q17": "locomo", "conv-30:q25": "locomo", "conv-26:q65": "locomo", "conv-26:q51": "locomo", "conv-30:q32": "locomo", "conv-41:q18": "locomo", "conv-30:q74": "locomo", "conv-41:q66": "locomo", "conv-42:q100": "locomo", "conv-41:q144": "locomo", "conv-26:q22": "locomo", "conv-42:q15": "locomo", "conv-41:q40": "locomo", "conv-42:q40": "locomo", "conv-26:q66": "locomo", "conv-26:q25": "locomo", "conv-30:q13": "locomo", "conv-42:q86": "locomo", "conv-41:q46": "locomo", "conv-42:q161": "locomo", "conv-42:q4": "locomo", "conv-26:q127": "locomo", "conv-26:q76": "locomo", "conv-26:q45": "locomo", "conv-41:q12": "locomo", "conv-42:q196": "locomo", "conv-26:q36": "locomo", "conv-30:q24": "locomo", "conv-26:q135": "locomo", "conv-26:q109": "locomo", "conv-26:q24": "locomo", "conv-30:q94": "locomo", "conv-42:q257": "locomo", "conv-30:q95": "locomo", "conv-42:q220": "locomo", "conv-42:q199": "locomo", "conv-30:q83": "locomo", "conv-42:q233": "locomo", "conv-41:q181": "locomo", "conv-42:q245": "locomo", "conv-26:q165": "locomo", "conv-42:q227": "locomo", "conv-42:q250": "locomo", "conv-26:q181": "locomo", "conv-42:q244": "locomo", "conv-26:q187": "locomo", "conv-42:q223": "locomo", "conv-41:q175": "locomo", "conv-42:q246": "locomo", "conv-41:q182": "locomo", "conv-41:q157": "locomo", "conv-26:q190": "locomo", "conv-42:q226": "locomo", "conv-42:q240": "locomo", "conv-30:q100": "locomo", "conv-26:q174": "locomo", "conv-41:q176": "locomo", "conv-42:q248": "locomo", "conv-26:q159": "locomo", "conv-26:q194": "locomo", "conv-26:q155": "locomo", "conv-26:q179": "locomo", "conv-42:q221": "locomo", "conv-30:q103": "locomo", "conv-26:q175": "locomo", "conv-41:q166": "locomo", "conv-41:q189": "locomo", "conv-26:q193": "locomo", "conv-41:q155": "locomo", "conv-26:q162": "locomo", "conv-26:q180": "locomo", "conv-26:q176": "locomo", "conv-41:q159": "locomo", "conv-41:q184": "locomo", "conv-41:q180": "locomo", "conv-42:q207": "locomo", "conv-42:q216": "locomo", "conv-26:q186": "locomo", "conv-26:q171": "locomo", "conv-42:q252": "locomo", "conv-42:q212": "locomo", "1e043500": "lme", "f8c5f88b": "lme", "5d3d2817": "lme", "3b6f954b": "lme", "66f24dbb": "lme", "21436231": "lme", "0862e8bf": "lme", "853b0a1d": "lme", "a06e4cfe": "lme", "25e5aa4f": "lme", "86b68151": "lme", "ccb36322": "lme", "b320f3f8": "lme", "4fd1909e": "lme", "8e9d538c": "lme", "4100d0a0": "lme", "faba32e5": "lme", "c14c00dd": "lme", "bc8a6e93_abs": "lme", "29f2956b_abs": "lme", "0a995998": "lme", "dd2973ad": "lme", "c4a1ceb8": "lme", "gpt4_a56e767c": "lme", "60bf93ed": "lme", "9d25d4e0": "lme", "a9f6b44c": "lme", "c2ac3c61": "lme", "gpt4_2f91af09": "lme", "80ec1f4f_abs": "lme", "edced276_abs": "lme", "8a2466db": "lme", "06878be2": "lme", "75832dbd": "lme", "0edc2aef": "lme", "35a27287": "lme", "32260d93": "lme", "afdc33df": "lme", "caf03d32": "lme", "54026fce": "lme", "6b7dfb22": "lme", "09d032c9": "lme", "d24813b1": "lme", "57f827a0": "lme", "505af2f5": "lme", "75f70248": "lme", "d6233ab6": "lme", "a89d7624": "lme", "1d4e3b97": "lme", "1c0ddc50": "lme", "0a34ad58": "lme", "cc06de0d": "lme", "3fdac837": "lme", "27016adc": "lme", "77eafa52": "lme", "92a0aa75": "lme", "60159905": "lme", "bc149d6b": "lme", "c18a7dc8": "lme", "2311e44b_abs": "lme", "gpt4_59149c77": "lme", "gpt4_fa19884c": "lme", "0bc8ad92": "lme", "af082822": "lme", "gpt4_4929293a": "lme", "gpt4_b5700ca9": "lme", "gpt4_e072b769": "lme", "0db4c65d": "lme", "gpt4_7f6b06db": "lme", "gpt4_8279ba02": "lme", "gpt4_18c2b244": "lme", "gpt4_a1b77f9c": "lme", "gpt4_7a0daae1": "lme", "gpt4_4fc4f797": "lme", "gpt4_61e13b3c": "lme", "gpt4_45189cb4": "lme", "gpt4_8e165409": "lme", "gpt4_74aed68e": "lme", "bcbe585f": "lme", "gpt4_21adecb5": "lme", "gpt4_98f46fc6": "lme", "eac54adc": "lme", "gpt4_a2d1d1f6": "lme", "gpt4_85da3956": "lme", "gpt4_68e94287": "lme", "gpt4_e414231e": "lme", "gpt4_e061b84g": "lme", "71017277": "lme", "b46e15ee": "lme", "gpt4_d6585ce9": "lme", "gpt4_1e4a8aec": "lme", "gpt4_59149c78": "lme", "gpt4_e414231f": "lme", "gpt4_4929293b": "lme", "4dfccbf8": "lme", "0bc8ad93": "lme", "gpt4_8279ba03": "lme", "gpt4_2655b836": "lme", "gpt4_2487a7cb": "lme", "gpt4_2312f94c": "lme", "0bb5a684": "lme", "gpt4_385a5000": "lme", "bbf86515": "lme", "gpt4_5dcc0aab": "lme", "f0853d11": "lme", "gpt4_6ed717ea": "lme", "a3838d2b": "lme", "gpt4_65aabe59": "lme", "e4e14d04": "lme", "gpt4_2c50253f": "lme", "dcfa8644": "lme", "gpt4_9a159967": "lme", "gpt4_d9af6064": "lme", "993da5e2": "lme", "a3045048": "lme", "gpt4_d31cdae3": "lme", "b29f3365": "lme", "gpt4_213fd887": "lme", "gpt4_c27434e8": "lme", "982b5123_abs": "lme", "6a1eabeb": "lme", "6aeb4375": "lme", "830ce83f": "lme", "852ce960": "lme", "945e3d21": "lme", "d7c942c3": "lme", "71315a70": "lme", "89941a93": "lme", "ce6d2d27": "lme", "9ea5eabc": "lme", "07741c44": "lme", "a1eacc2a": "lme", "184da446": "lme", "031748ae": "lme", "4d6b87c8": "lme", "0f05491a": "lme", "08e075c7": "lme", "f9e8c073": "lme", "41698283": "lme", "2698e78f": "lme", "b6019101": "lme", "45dc21b6": "lme", "5a4f22c0": "lme", "6071bd76": "lme", "e493bb7c": "lme", "618f13b2": "lme", "72e3ee87": "lme", "c4ea545c": "lme", "01493427": "lme", "6a27ffc2": "lme", "2133c1b5": "lme", "18bc8abd": "lme", "db467c8c": "lme", "7a87bd0c": "lme", "e61a7584": "lme", "1cea1afa": "lme", "ed4ddc30": "lme", "8fb83627": "lme", "b01defab": "lme", "22d2cb42": "lme", "0e4e4c46": "lme", "4b24c848": "lme", "7e974930": "lme", "603deb26": "lme", "59524333": "lme", "5831f84d": "lme", "eace081b": "lme", "affe2881": "lme", "50635ada": "lme", "e66b632c": "lme", "0ddfec37": "lme", "f685340e": "lme", "cc5ded98": "lme", "dfde3500": "lme", "69fee5aa": "lme", "7401057b": "lme", "cf22b7bf": "lme", "a2f3aa27": "lme", "c7dc5443": "lme", "06db6396": "lme", "3ba21379": "lme", "9bbe84a2": "lme", "10e09553": "lme", "dad224aa": "lme", "ba61f0b9": "lme", "42ec0761": "lme", "5c40ec5b": "lme", "c6853660": "lme", "26bdc477": "lme", "0977f2af": "lme", "6aeb4375_abs": "lme", "031748ae_abs": "lme", "2698e78f_abs": "lme", "2133c1b5_abs": "lme", "0ddfec37_abs": "lme", "f685340e_abs": "lme", "89941a94": "lme", "07741c45": "lme", "89527b6b": "lme", "4c36ccef": "lme", "6ae235be": "lme", "1903aded": "lme", "0e5e2d1a": "lme", "fea54f57": "lme", "cc539528": "lme", "18dcd5a5": "lme", "1d4da289": "lme", "71a3fd6b": "lme", "1568498a": "lme", "6222b6eb": "lme", "e982271f": "lme", "352ab8bd": "lme", "a40e080f": "lme", "41275add": "lme", "4baee567": "lme", "c8f1aeed": "lme", "eaca4986": "lme", "e48988bc": "lme"}''') if not os.environ.get("DAMA_GREP_QIDS") else json.loads(Path(os.environ["DAMA_GREP_QIDS"]).read_text())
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
