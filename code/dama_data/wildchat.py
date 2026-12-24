"""Long user-assistant histories from WildChat-1M (Zhao et al., ICLR 2024; ODC-BY; Hugging Face `allenai/WildChat-1M`).

DAMA-M's first selector (`synth`) was trained on two-person small talk only (Conversation Chronicles) and is below
today's ranker on LongMemEval, which is user-assistant chat with long assistant turns (M1, M5). WildChat is real
user-ChatGPT conversations with timestamps and a hashed IP per user. Neither LongMemEval (ShareGPT / UltraChat
filler + written evidence sessions) nor BEAM (generated) is built from it; the leakage guard checks anyway.

make_histories(): conversations of one hashed IP in time order form a history (one conversation = one session =
one teacher episode); a user with too few conversations is topped up with conversations of other users, in time
order. Every history is cut into lines one of two ways, alternating: "chunk" (messages cut into lines of at most
320 characters, as the BEAM adapter does) or "turn" (one line per message, cut at 2,000 characters, as DAMA's
LongMemEval loader does), so the selector sees both line shapes it meets at test time.
Turn fields match v2lib.build_reader / render() and the M1 pipeline: i, dia, speaker, text, date, date_raw, session,
episode.
"""
from __future__ import annotations
import random
import re
from collections import defaultdict
from datetime import datetime

from dmbm.beam import chunks

REVISION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"
SHARDS = {0: "abec2a13129db8c0e6a2d3a51ff12644873c748205a6fdf6551fbcb34430e51c",
          1: "f10fa35bb52703baad5e3177d3382d63b855fce9e9d1b9ab1fe2f0e762464f2a"}
URL = "https://huggingface.co/datasets/allenai/WildChat-1M/resolve/{rev}/data/train-{k:05d}-of-00014.parquet"
MONTHS = "January February March April May June July August September October November December".split()
TURN_CHARS = 2000
JAILBREAK = re.compile(r"ignore (all |any )?(the |your )?(previous |prior |above )?(instructions|prompts)|\bDAN\b|jailbreak|developer mode"
                       r"|do anything now|no (ethical|moral) (guidelines|restrictions)", re.I)


def fmt(ts) -> str:
    d = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def keep(row, min_chars=300, max_chars=12000, max_turns=8) -> bool:
    """English, not toxic, not redacted, no message flagged by moderation, no jailbreak prompt, 1-8 user turns, every
    message non-empty and the whole conversation 300-12,000 characters (one teacher prompt)."""
    conv = row.get("conversation") or []
    if row.get("language") != "English" or row.get("toxic") or row.get("redacted") or not (1 <= int(row.get("turn") or 0) <= max_turns):
        return False
    if not conv or conv[0].get("role") != "user" or any(not (m.get("content") or "").strip() for m in conv):
        return False
    if any((m or {}).get("flagged") for m in (row.get("openai_moderation") or [])):
        return False
    if any(JAILBREAK.search(m["content"]) for m in conv if m.get("role") == "user"):
        return False
    n = sum(len(m["content"]) for m in conv)
    return min_chars <= n <= max_chars


def conversations(rows) -> list[dict]:
    out = []
    for r in rows:
        if keep(r):
            conv = r["conversation"]
            out.append({"hash": r["conversation_hash"], "ts": r["timestamp"], "ip": conv[0].get("hashed_ip") or r["conversation_hash"],
                        "msgs": [(m["role"], m["content"].strip()) for m in conv]})
    return out


def read_shard(path) -> list[dict]:
    import pyarrow.parquet as pq
    cols = ["conversation_hash", "timestamp", "conversation", "turn", "language", "toxic", "redacted", "openai_moderation"]
    return conversations(pq.read_table(str(path), columns=cols).to_pylist())


def _lines(text: str, mode: str) -> list[str]:
    return (chunks(text) or [text[:320]]) if mode == "chunk" else [text[:TURN_CHARS]]


def make_history(hid: str, convs, mode: str) -> dict:
    turns = []
    convs = sorted(convs, key=lambda c: str(c["ts"]))
    for s, c in enumerate(convs):
        date, j = fmt(c["ts"]), 0
        for role, text in c["msgs"]:
            for line in _lines(text, mode):
                j += 1
                turns.append({"i": len(turns), "dia": f"D{s + 1}:{j}", "speaker": role, "text": line, "date": date, "date_raw": date,
                              "session": s + 1, "episode": s})
    episode_ips = [c["ip"] for c in convs]
    users = len(set(episode_ips))
    return {"hid": hid, "speakers": ["user", "assistant"], "turns": turns, "episodes": len(convs), "mode": mode,
            "users": users, "conversations": [c["hash"] for c in convs],
            "episode_ips": episode_ips, "single_user": users == 1}


def single_user_histories(histories) -> list[dict]:
    """Keep histories marked as single-user, preferring the explicit user count."""
    return [h for h in histories if h.get("users") == 1
            or (h.get("users") is None and h.get("single_user") is True)]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def dedup(convs) -> list[dict]:
    """Drop every conversation whose first user message (case and spacing ignored) appeared in an earlier one (by
    timestamp). Audit 2026-11-16: in M6's histories 19.5% of sessions repeated an earlier session's first message."""
    seen, out = set(), []
    for c in sorted(convs, key=lambda c: (str(c["ts"]), c["hash"])):
        k = _norm(c["msgs"][0][1])
        if k not in seen:
            seen.add(k); out.append(c)
    return out


def make_histories(convs, n: int, seed: int = 13, sessions=(20, 40), drop_repeats: bool = True,
                   *, allow_topup: bool = True) -> list[dict]:
    """n histories of `sessions` conversations each; users with the most conversations first, topped up from users
    with few. Each conversation is used once. Set allow_topup=False to keep each history to one user.
    drop_repeats: dedup() first (M6 ran before it existed, with False)."""
    if drop_repeats:
        convs = dedup(convs)
    rng = random.Random(seed)
    by = defaultdict(list)
    for c in convs:
        by[c["ip"]].append(c)
    users = sorted(by, key=lambda u: (-len(by[u]), u))
    min_user_sessions = 3 if allow_topup else max(1, sessions[0])
    rich = [u for u in users if len(by[u]) >= min_user_sessions]
    filler = [c for u in users if len(by[u]) < 3 for c in by[u]] if allow_topup else []
    if not allow_topup:
        for u in rich:
            by[u].sort(key=lambda c: str(c["ts"]))
    rng.shuffle(filler)
    out = []
    for k in range(n):
        want = rng.randint(*sessions)
        mine = []
        while rich and len(mine) < want:
            u = rich.pop(0)
            need = want - len(mine)
            mine += by[u][:need]
            by[u] = by[u][need:]
            if len(by[u]) >= min_user_sessions:
                rich.insert(0, u)
            if not allow_topup:
                break
        while filler and len(mine) < want:
            mine.append(filler.pop())
        if len(mine) < sessions[0] or (not allow_topup and not mine):
            break
        out.append(make_history(f"wc{k}", mine, "chunk" if k % 2 == 0 else "turn"))
    return out
