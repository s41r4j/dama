"""Tests for Mem0 session-date prompt override, chronological sorting, and duplicate-ID rejection."""
from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import pytest

from dmbm.systems.thirdparty import _patch_mem0_prompt_date


def test_patch_mem0_prompt_date_replaces_wall_clock_in_both_modules():
    prompts_mod = types.SimpleNamespace(
        FACT_RETRIEVAL_PROMPT="Header\n- Today's date is 2026-12-31.\nFooter",
        USER_MEMORY_EXTRACTION_PROMPT="User\n- Today's date is 2026-12-31.\nEnd",
        AGENT_MEMORY_EXTRACTION_PROMPT="Agent\n- Today's date is 2026-12-31.\nEnd",
    )
    utils_mod = types.SimpleNamespace(
        FACT_RETRIEVAL_PROMPT=prompts_mod.FACT_RETRIEVAL_PROMPT,
        USER_MEMORY_EXTRACTION_PROMPT=prompts_mod.USER_MEMORY_EXTRACTION_PROMPT,
        AGENT_MEMORY_EXTRACTION_PROMPT=prompts_mod.AGENT_MEMORY_EXTRACTION_PROMPT,
    )

    iso = _patch_mem0_prompt_date("2023/05/20 (Sat) 00:44", prompts_mod=prompts_mod, utils_mod=utils_mod)
    assert iso == "2023-05-20"
    for mod in (prompts_mod, utils_mod):
        for attr in ("FACT_RETRIEVAL_PROMPT", "USER_MEMORY_EXTRACTION_PROMPT", "AGENT_MEMORY_EXTRACTION_PROMPT"):
            text = getattr(mod, attr)
            assert "- Today's date is 2023-05-20." in text
            assert "2026-12-31" not in text

    # Sequential session updates must overwrite the previous session date cleanly
    iso2 = _patch_mem0_prompt_date("2023/06/04 (Sun) 19:10", prompts_mod=prompts_mod, utils_mod=utils_mod)
    assert iso2 == "2023-06-04"
    assert "- Today's date is 2023-06-04." in utils_mod.USER_MEMORY_EXTRACTION_PROMPT
    assert "2023-05-20" not in utils_mod.USER_MEMORY_EXTRACTION_PROMPT


def test_judge_sealed_rejects_duplicate_qid(tmp_path, monkeypatch):
    mod_path = Path(__file__).resolve().parents[2] / "experiments/dama_market_2026-12-24/judge_sealed.py"
    spec = importlib.util.spec_from_file_location("judge_sealed_test", mod_path)
    js = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(js)

    for shard in ("out_mem0_fixed_s0", "out_mem0_fixed_s1"):
        res = tmp_path / shard / "results"
        res.mkdir(parents=True)
        (res / "q1.json").write_text(json.dumps({
            "qid": "q1", "done": 2, "sessions": 2, "truncated": False,
            "input_tokens": 100, "raw": "ANSWER: yes", "parsed": "yes",
        }))

    monkeypatch.setattr(js, "HERE", tmp_path)
    monkeypatch.setattr(js, "load_ref", lambda: {"q1": {"qid": "q1", "question": "Q?", "type": "t", "gold": "yes"}})
    with pytest.raises(ValueError, match="duplicate qid q1"):
        js.collect_method("mem0_fixed")
