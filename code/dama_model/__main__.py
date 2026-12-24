"""DAMA from the command line.

  python -m dama_model ask  HISTORY "question"  [--selector DIR] [--reader URL --model NAME]
  python -m dama_model chat HISTORY             [--selector DIR] [--reader URL --model NAME]

HISTORY is a JSON list of turns (or {"turns": [...]}, or JSON lines), in time order. Each turn has session, date,
speaker and text, plus optional id and date_raw. Without an id, a turn is named "<session>:<n>".
With no --selector, lines keep the pool's own order. With no --reader, only the memory packet is printed.
--reader is any OpenAI-compatible server (e.g. vLLM: http://localhost:8000/v1). The runs used Qwen/Qwen3.5-9B at
temperature 0 with thinking off. Example: python -m dama_model ask dama_model/example_history.json "What colour is the cat?"
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path


def read_history(path: str) -> list[dict]:
    text = Path(path).read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(l) for l in text.splitlines() if l.strip()]
    turns = data["turns"] if isinstance(data, dict) else data
    seen: dict[str, int] = {}
    out = []
    for t in turns:
        missing = [k for k in ("session", "date", "speaker", "text") if k not in t]
        if missing:
            raise SystemExit(f"turn {len(out)} lacks {missing}: {t}")
        s = str(t["session"])
        seen[s] = seen.get(s, 0) + 1
        out.append({**t, "session": s, "id": str(t.get("id") or f"{s}:{seen[s]}")})
    return out


def chat_reader(url: str, model: str, timeout: float = 300):
    """generate(messages, max_new) over an OpenAI-compatible /chat/completions endpoint (temperature 0, no thinking)."""
    def generate(messages, max_new):
        body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_new,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)["choices"][0]["message"]["content"]
    return generate


def answer(mem, q: str, args, generate) -> None:
    pk = mem.packet(q, args.style)
    if args.show_packet or generate is None:
        print(pk["text"]); print()
    ev = "" if pk["evidence_p"] is None else f", evidence probability {pk['evidence_p']:.2f}"
    deg = ", degraded" if pk.get("degraded") else ""
    ms = pk["ms"]
    print(f"[{len(pk['ids'])} lines, {pk['tokens']} tokens{ev}{deg}; "
          f"{ms['embed_query'] + ms['pool'] + ms['select'] + ms['pack']:.0f} ms (+{ms['index']:.0f} ms index)]")
    if generate is not None:
        print("ANSWER:", mem.ask(q, generate, args.style, args.current_date, packet=pk)["answer"])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m dama_model", description=__doc__.split("\n\n")[0])
    p.add_argument("mode", choices=["ask", "chat"])
    p.add_argument("history")
    p.add_argument("question", nargs="?")
    p.add_argument("--selector", help="a saved DAMA-M selector folder (e.g. synth_ua/model)")
    p.add_argument("--fast", help="a saved DAMA-fast folder")
    p.add_argument("--onnx", help="directory for CPU ONNX query caches")
    p.add_argument("--onnx-quant", choices=["fp32", "int8"], default="fp32",
                   help="ONNX query quantization (fp32 or int8)")
    p.add_argument("--unified-dense", action=argparse.BooleanOptionalAction, default=None,
                   help="override the DAMA-fast checkpoint's dense retrieval mode")
    p.add_argument("--deadline-ms", type=float, default=None, help="fail open to pool order if selection exceeds this ms")
    p.add_argument("--device", default=None, help="cuda or cpu (default: what torch finds)")
    p.add_argument("--reader", help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--style", default="two_people", choices=["two_people", "assistant"],
                   help="two_people: a chat between two people; assistant: a user and an AI assistant")
    p.add_argument("--current-date", default=None, help="for --style assistant")
    p.add_argument("--budget", type=int, default=None, help="packet tokens (default 1500)")
    p.add_argument("--show-packet", action="store_true")
    from dama_model.advice import ADVICE_MODES
    p.add_argument("--advice-mode", choices=ADVICE_MODES, default="off")
    args = p.parse_args(argv)
    if args.mode == "ask" and not args.question:
        p.error("ask needs a question")
    if args.unified_dense and not args.fast:
        p.error("--unified-dense requires --fast")
    if args.selector and args.fast:
        p.error("cannot combine --selector and --fast")
    if args.onnx_quant != "fp32" and not args.onnx:
        p.error("--onnx-quant requires --onnx")

    from dama_model.memory import DamaMemory
    mem = DamaMemory.load(args.selector, device=args.device, fast_dir=args.fast, onnx_dir=args.onnx,
                          unified_dense=args.unified_dense, deadline_ms=args.deadline_ms,
                          advice_mode=args.advice_mode,
                          **({"onnx_quant": args.onnx_quant} if args.onnx else {}),
                          **({"budget": args.budget} if args.budget else {}))
    mem.add(read_history(args.history))
    generate = chat_reader(args.reader, args.model) if args.reader else None
    if args.fast and getattr(mem, "unified_dense", args.unified_dense):
        mode_note = "; DAMA-fast (unified)"
    elif args.fast:
        mode_note = "; DAMA-fast"
    elif args.selector:
        mode_note = "; selector"
    else:
        mode_note = "; no selector: pool order"
    print(f"[{len(mem.turns)} turns loaded{mode_note}]", file=sys.stderr)
    if args.mode == "ask":
        answer(mem, args.question, args, generate)
        return
    while True:
        try:
            q = input("question> ").strip()
        except EOFError:
            break
        if q in ("", "quit", "exit"):
            break
        answer(mem, q, args, generate)


if __name__ == "__main__":
    main()
