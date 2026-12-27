"""Use the existing benchmark judge calls. Return only fingerprints and verdicts."""
import json
from pathlib import Path
import re


def strict_client(client):
    def call(messages, **kwargs):
        response = client(messages, **kwargs)
        outputs = response[0]
        if len(outputs) != len(messages) or any(not re.fullmatch(r"(?i)\s*(yes|no)[.!]?\s*", o or "") for o in outputs):
            raise ValueError("Missing or ambiguous judge verdict")
        return response
    return call


def main():
    import torch
    import dama_paper_v3b as runner
    rows = json.loads(Path(__file__).with_name("jobs.json").read_text())
    assert torch.cuda.device_count() == 2 and 4 <= len(rows) <= 5
    assert all(r["bench"] == "lme" and r["qid"] in ("01493427","0a995998") for r in rows)
    if not runner.Bm.install_vllm(runner.VLLM):
        raise RuntimeError("vLLM setup failed")
    labels = [dict(digest=r["digest"]) for r in rows]
    for name, model in (("qwen", runner.JUDGE_ID), ("llama", "unsloth/Llama-3.1-8B-Instruct")):
        server = runner.Srv(model, "0,1", 8016, max_len=8192, util=0.90, max_seqs=48)
        try:
            if not server.start():
                raise RuntimeError("Judge startup failed")
            client = runner.Cli(model, 8016, conc=48)
            runner.Bm.judge(strict_client(client), rows)
            assert not client.failed
            for r, label in zip(rows, labels, strict=True):
                label[name] = int(r.pop("qwen_correct"))
        finally:
            server.stop(drop_weights=True)
    Path("/kaggle/working/labels.json").write_text(json.dumps(labels))


if __name__ == "__main__":
    main()
