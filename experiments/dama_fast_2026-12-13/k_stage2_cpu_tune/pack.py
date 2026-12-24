"""Assemble the Kaggle script from the repository without copying model weights."""
import argparse
import ast
import base64
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sweep", choices=["parallel_2", "split_2", "split_3", "spin_2", "spin_3"])
    parser.add_argument("--beam-only", action="store_true")
    parser.add_argument("--multi", choices=["cpu", "t4"])
    parser.add_argument("--dual", action="store_true")
    parser.add_argument("--cpu-profile", action="store_true")
    parser.add_argument("--both-int8", action="store_true")
    parser.add_argument("--colab-cpu", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--rank", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--cross", action="store_true", help="Matched LoCoMo and BEAM follow-up")
    parser.add_argument("--compact-live", action="store_true",
                        help="Fresh adaptive reads with compact IDs on all pinned dev sets")
    parser.add_argument("--hot", action="store_true", help="CPU hot-scope test on restored LoCoMo indexes")
    parser.add_argument("--prepared", action="store_true", help="Paired standalone annotation timing")
    args = parser.parse_args()
    if args.prepared:
        args.compact_live = True
    if args.hot:
        if args.multi or args.both_int8 or args.cpu_profile or args.colab_cpu:
            parser.error("Use --hot alone")
        args.multi = "cpu"
    if args.compact_live:
        args.cross = True
    if args.cross:
        args.matched = True
    if args.matched:
        if args.adaptive or args.rank:
            parser.error("Use --matched alone")
        args.recovery = True
    if args.adaptive:
        if args.rank:
            parser.error("Use --adaptive alone")
        args.recovery = True
    if args.rank:
        args.recovery = True
    if args.recovery:
        if args.multi or args.sweep or args.beam_only:
            parser.error("Use --recovery alone")
        args.sweep = "spin_2"
    if args.colab_cpu and (args.multi != "cpu" or args.cpu_profile or args.both_int8):
        parser.error("--colab-cpu requires --multi cpu without profiling or grouped INT8")
    if args.both_int8 and (args.multi != "cpu" or args.cpu_profile):
        parser.error("--both-int8 requires --multi cpu without --cpu-profile")
    if args.cpu_profile and args.multi != "cpu":
        parser.error("--cpu-profile requires --multi cpu")
    if args.dual and args.multi != "t4":
        parser.error("--dual requires --multi t4")
    if args.multi:
        args.sweep = "spin_2"
    destination = args.destination
    destination.mkdir(parents=True, exist_ok=True)
    parts = []
    for module in ("fast", "hub", "memory", "hybrid", "adaptive", "advice"):
        original = (ROOT / "code/dama_model" / f"{module}.py").read_bytes()
        parts.append(f"{module.upper()}_SOURCE = {base64.b64encode(original).decode()!r}")
    metadata = json.loads((HERE / "kernel-metadata.json").read_text())
    parts.append(f"SWEEP_MODE = {args.sweep!r}")
    parts.append(f"COLAB_CPU = {args.colab_cpu!r}")
    if args.multi:
        metadata.update(id=f"anonymousus3r/dama-stage-2-multi-{args.multi}",
                        title=f"DAMA Stage 2 Multi {args.multi.upper()}",
                        enable_gpu=args.multi == "t4",
                        kernel_sources=["anonymousus3r/dama-stage-2-dev-index"])
        if args.multi == "t4":
            metadata["machine_shape"] = "NvidiaTeslaT4"
        parts.append(f"GPU = {args.multi == 't4'}")
        parts.append((HERE.parents[1] / "dama_multi_2026-12-12/stage2_multi.py").read_text())
        if args.multi == "cpu":
            parts.append(f"BOTH_INT8 = {args.both_int8!r}")
            parts.append((HERE.parents[1] / "dama_multi_2026-12-12/row_int8.py").read_text())
        if args.hot:
            metadata.update(id="anonymousus3r/dama-lexical-cpu",title="DAMA Lexical CPU")
            parts.append((HERE.parents[1]/"dama_multi_2026-12-12/hot_scope.py").read_text())
        if args.cpu_profile:
            parts.append((HERE.parents[1] / "dama_multi_2026-12-12/cpu_profile.py").read_text())
        if args.dual:
            metadata.update(id="anonymousus3r/dama-stage-2-multi-dual", title="DAMA Stage 2 Multi Dual")
            parts.append((HERE.parents[1] / "dama_multi_2026-12-12/dual.py").read_text())
    elif args.recovery:
        metadata.update(id="anonymousus3r/dama-recovery-screen", title="DAMA Recovery Screen",
                        kernel_sources=["anonymousus3r/dama-stage-2-dev-index"])
        frozen = json.loads((HERE.parent / "out_colab_stage1b/lme_qids.json").read_text())
        parts.extend(["GPU = False", f"FROZEN = {frozen!r}", (HERE / "recovery.py").read_text()])
    elif args.sweep:
        metadata.update(id="anonymousus3r/dama-stage-2-cpu-sweep", title="DAMA Stage 2 CPU Sweep")
        suffix = "-spin" if args.sweep.startswith("spin") else ""
        beam_id = "anonymousus3r/dama-stage-2-beam-sweep" + suffix
        if args.beam_only:
            metadata.update(id=beam_id, title="DAMA Stage 2 BEAM Sweep" + suffix)
        else:
            metadata["kernel_sources"].extend(["anonymousus3r/dama-stage-2-dev-index",
                                                beam_id])
        frozen = {bench: json.loads((HERE.parent / "out_colab_stage1b" / f"{bench}_qids.json").read_text())
                  for bench in ("lme", "locomo", "beam")}
        if args.beam_only:
            frozen = {"beam": frozen["beam"]}
        parts.append(f"FROZEN = {frozen!r}")
        parts.append((HERE / "sweep.py").read_text())
    if args.rank:
        metadata.update(id="anonymousus3r/dama-rank-screen", title="DAMA Rank Screen")
        parts.append((HERE / "rank.py").read_text())
    if args.adaptive:
        metadata.update(id="anonymousus3r/dama-adaptive-validation", title="DAMA Adaptive Validation",
                        kernel_sources=["anonymousus3r/dama-stage-2-dev-index", "anonymousus3r/dama-stage-2-cpu-sweep"])
        parts.append((HERE / "adaptive_validation.py").read_text())
    if args.matched:
        metadata.update(id="anonymousus3r/dama-matched-warmups", title="DAMA Matched Warmups")
        if args.cross:
            metadata.update(id="anonymousus3r/dama-matched-cross", title="DAMA Matched Cross")
            metadata["kernel_sources"].append("anonymousus3r/dama-stage-2-index-profile")
            frozen = {name: json.loads((HERE.parent / "out_colab_stage1b" / f"{name}_qids.json").read_text())
                      for name in ("locomo", "beam")}
            if args.compact_live:
                metadata.update(id="anonymousus3r/dama-compact-live", title="DAMA Compact Live")
                frozen["lme"] = json.loads((HERE.parent / "out_colab_stage1b/lme_qids.json").read_text())
            parts.append(f"FROZEN = {frozen!r}")
        if args.prepared:
            metadata.update(id="anonymousus3r/dama-compact-prepared", title="DAMA Compact Prepared")
        parts.append(f"PREPARED = {args.prepared!r}")
        parts.append(f"COMPACT_LIVE = {args.compact_live!r}")
        parts.append((HERE / "matched.py").read_text())
    parts.append((HERE / "cpu_tune.py").read_text())
    script = "\n".join(parts)
    if args.colab_cpu:
        script = script.replace("/kaggle/", "/content/dama/")
    ast.parse(script)
    (destination / "run_cpu_tune.py").write_text(script)
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata))


if __name__ == "__main__":
    main()
