"""Long two-person histories from Conversation Chronicles (Jang et al., EMNLP 2023; CC BY 4.0; Hugging Face
`jihyoung/ConversationChronicles`). One episode there is five short sessions between two roles ("Husband", "Wife")
with a time gap before each session. A LoCoMo conversation is 19-35 sessions between two named people over months.

make_history() joins several episodes into one history: the two roles of every episode become the same two first
names, sessions get absolute dates from the gaps, and turns get LoCoMo-style ids ("D<session>:<turn>"). The episodes
of one history are unrelated stories, so the history is not a coherent life; what matters for the selector is that a
question about one episode must be answered from a pool that also holds many other lines by the same two speakers.

Turn fields match what v2lib.build_reader and render() expect: i, dia, speaker, text, date, date_raw, session
(plus `episode`, the index of the source episode inside the history).
"""
from __future__ import annotations
import json
import random
from datetime import date, timedelta

URL = "https://huggingface.co/datasets/jihyoung/ConversationChronicles/resolve/main/{split}.jsonl"
SESSIONS = ("first", "second", "third", "fourth", "fifth")
MONTHS = "January February March April May June July August September October November December".split()
NAMES = ("Aaron Abby Adele Alan Alma Amir Anita Anton Ava Beth Boris Brenda Bruno Carla Cedric Chloe Clara Colin Dana Dario "
         "Delia Derek Diego Dina Edgar Elena Elias Elsa Emil Erin Esther Fatima Felix Fiona Frank Freya Gary Gemma Glen Greta "
         "Hana Hector Heidi Hugo Ida Igor Ines Irene Ivan Jade Jonas Judy Kai Kara Karim Keith Kira Lars Leah Leon Lila Lorna "
         "Luca Lydia Malik Mara Marco Marta Milan Mina Moses Nadia Naomi Neil Nico Nina Noel Nora Olga Omar Oscar Paula Pedro "
         "Petra Quinn Rafael Rhea Rita Robin Rosa Ruben Sadie Salma Simon Sonia Stefan Tara Tessa Theo Tina Tobias Uma Vera "
         "Victor Wanda Wes Yara Yusuf Zara Zoe").split()
GAP_DAYS = [("hour", (0, 0)), ("day", (2, 6)), ("week", (10, 30)), ("month", (45, 150)), ("year", (400, 800))]


def fmt(d: date) -> str:
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def gap_days(interval: str, rng: random.Random) -> int:
    s = (interval or "").lower()
    for word, (lo, hi) in GAP_DAYS:
        if word in s:
            return rng.randint(lo, hi)
    return 0 if "start" in s else rng.randint(3, 10)


def read_episodes(path, limit=None):
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


def episode_sessions(ep):
    """[(interval, [(role, text), ...]), ...]; an episode with a broken session (lengths differ, empty) returns []."""
    out = []
    gaps = ep.get("time_interval") or []
    for k, name in enumerate(SESSIONS):
        texts, roles = ep.get(f"{name}_session_dialogue") or [], ep.get(f"{name}_session_speakers") or []
        if not texts or len(texts) != len(roles):
            return []
        out.append((gaps[k] if k < len(gaps) else "", [(str(r).strip(), str(t).strip()) for r, t in zip(roles, texts) if str(t).strip()]))
    return out


def make_history(hid: str, episodes, rng: random.Random, start: date | None = None):
    """Join `episodes` into one dated history between two named people. Returns None if fewer than 2 episodes are usable."""
    a, b = rng.sample(NAMES, 2)
    day = start or date(2021, 1, 1) + timedelta(days=rng.randint(0, 900))
    turns, session, used = [], 0, 0
    for ep in episodes:
        sessions = episode_sessions(ep)
        roles = []
        for _, pairs in sessions:
            for r, _ in pairs:
                if r not in roles:
                    roles.append(r)
        if not sessions or len(roles) != 2:
            continue
        name = {roles[0]: a, roles[1]: b}
        if used:
            day += timedelta(days=rng.randint(5, 40))        # a gap between two source episodes
        for interval, pairs in sessions:
            day += timedelta(days=gap_days(interval, rng))
            session += 1
            for n, (r, text) in enumerate(pairs, 1):
                turns.append({"i": len(turns), "dia": f"D{session}:{n}", "speaker": name[r], "text": text, "date": fmt(day),
                              "date_raw": fmt(day), "session": session, "episode": used})
        used += 1
    if used < 2:
        return None
    return {"hid": hid, "speakers": [a, b], "episodes": used, "turns": turns}


def build_histories(episodes, n: int, seed: int = 13, per_history=(6, 10)):
    """n histories, each from a fresh draw of 6-10 episodes (an episode is used once)."""
    rng = random.Random(seed)
    order = list(range(len(episodes)))
    rng.shuffle(order)
    out, pos = [], 0
    while len(out) < n and pos < len(order):
        k = rng.randint(*per_history)
        h = make_history(f"cc{len(out):05d}", [episodes[i] for i in order[pos:pos + k]], rng)
        pos += k
        if h:
            out.append(h)
    return out
