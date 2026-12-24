"""Stage 2 Arm B multi-agent benchmark with warm LongMemEval dev scopes."""
from concurrent.futures import ThreadPoolExecutor
import threading


def burst(calls):
    barrier = threading.Barrier(len(calls) + 1)

    def timed(call):
        barrier.wait(timeout=30)
        start = time.perf_counter()
        result = call()
        return result, (time.perf_counter() - start) * 1000

    with ThreadPoolExecutor(len(calls)) as pool:
        jobs = [pool.submit(timed, call) for call in calls]
        start = time.perf_counter()
        barrier.wait(timeout=30)
        results = [job.result() for job in jobs]
        return results, time.perf_counter() - start


def check_writes(hub):
    scope = "private"
    owner = hub.agent("owner", write=[scope])
    guest = hub.agent("guest", read=["other"])
    for call in (lambda: guest.packet(scope, "city"), lambda: guest.add(scope, []),
                 lambda: guest.delete(scope, ["before"])):
        try:
            call()
        except PermissionError:
            continue
        raise AssertionError("Cross-scope access allowed")

    def add(key):
        owner.add(scope, [dict(id=key, session="s", date="2026-12-20", speaker="user", text="city " + key)])

    add("before")
    read = lambda: owner.packet(scope, "city")["ids"]
    assert read() == ["before"]
    for write, old, new in [(lambda: add("after"), ["before"], ["before", "after"]),
                            (lambda: owner.delete(scope, ["before"]), ["before", "after"], ["after"])]:
        results, _ = burst([write] + [read] * 16)
        assert all(ids in (old, new) for ids, _ in results[1:])
        assert read() == new


def sweep(mode, work, data, root):
    import numpy as np
    import torch
    from dama_model.hub import DamaHub
    from dama_model.memory import DamaMemory

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = "cuda" if GPU else "cpu"
    options = {} if GPU else dict(onnx_dir=work / "ort", onnx_quant="int8", bge_threads=1, colbert_spin=False)
    model = DamaMemory.load(fast_dir=work / "B", device=device, **options)
    path, = Path("/kaggle/input").rglob("dev_index_manifest.json")
    manifest = json.loads(path.read_text())
    assert model.fast.fingerprint() == manifest["model"]
    scopes, pairs, reference = {}, [], {}
    for e in [x for x in manifest["histories"] if x["bench"] == "lme"][:32]:
        folder = path.parent / "dev_indexes" / e["directory"]
        turns, questions = json.loads((folder / "inputs.json").read_text())
        assert hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest() == e["turns_sha256"]
        name = e["hid"]
        memory = DamaMemory(model.encode_docs, model.encode_query, fast=model.fast)
        memory.add(turns)
        DamaHub._restore_indexes(memory, folder, e)
        assert not memory._needs_build()
        scopes[name] = memory
        question = questions[0][1]
        pairs.append((name, question))
        reference[name] = memory.packet(question, "assistant")
    assert len(scopes) == 32
    output = {"device": torch.cuda.get_device_name() if GPU else device, "results": []}
    base = dict(parallel_queries=True, fast_wait_ms=1 if GPU else 0, encoder_batch_size=32 if GPU else 1)
    if GPU:
        common = dict(gpu_index_mb=6000, pool_workers=1)
        common.update(cache_annotations=True, batch_maxsim=True, parallel_queries=True)
        configs = {"staged": dict(common, staged_queries=True, fast_wait_ms=2),
                   "graph_staged": dict(common, staged_queries=True, fast_wait_ms=2),
                   "graph_parallel": dict(common, fast_wait_ms=2),
                   "graph_joint": dict(common, parallel_queries=False, joint_queries=True, fast_wait_ms=2)}
    else:
        common = dict(cache_annotations=True, pool_workers=1, encoder_batch_size=1, parallel_queries=True)
        configs = {"two": dict(common, token_workers=2),
                   "gte2": dict(common, token_batch_size=2, token_workers=2),
                   "gte4": dict(common, token_batch_size=4, token_workers=2)}
        if globals().get("BOTH_INT8", False):
            configs = {"two": configs["two"],
                       "row4": dict(common, encoder_batch_size=8, fast_wait_ms=2, token_workers=2),
                       "row8": dict(common, encoder_batch_size=16, fast_wait_ms=2)}
        if globals().get("COLAB_CPU", False):
            configs = {"baseline": dict(common, token_workers=2),
                       "split": dict(common, query_workers=2, token_workers=4),
                       "wide": dict(common, query_workers=2, token_workers=5),
                       "joint": dict(common, parallel_queries=False, joint_queries=True, query_workers=6)}
        dense_session = model.encode_query.session
        token_session = model.fast.colbert._q_sess
        output["row_test"] = {}
    output["prep"] = {}
    output["affinity"] = len(os.sched_getaffinity(0))
    output["cuda_count"] = torch.cuda.device_count()
    limit = Path("/sys/fs/cgroup/cpu.max")
    output["cpu_max"] = limit.read_text().strip() if limit.exists() else None
    output["threads"] = torch.get_num_threads()
    output["spin"] = False
    output["configs"] = configs
    for config, kwargs in configs.items():
        if config.startswith(("row","gte")):
            import traceback
            size = int(config[3:])
            cb = model.fast.colbert
            model.encode_query.session, cb._q_sess = dense_session, token_session
            sample = [q for _, q in pairs]
            serial = [np.concatenate([fn([q]) for q in sample]) for fn in (model.encode_query,cb.queries)]
            try:
                if config.startswith("row"):
                    model.encode_query.session = RowSession(dense_session, next((work/"ort").glob("bge*.onnx")),size)
                cb._q_sess = RowSession(token_session, next((work/"ort").glob("colbert*.onnx")),size)
                dense = model.encode_query(sample) if config.startswith("row") else np.concatenate(
                    [model.encode_query([q]) for q in sample])
                diffs = [np.abs(dense-serial[0]), np.abs(cb.queries(sample)-serial[1])]
                output["row_test"][config] = [dict(max=float(d.max()),mean=float(d.mean())) for d in diffs]
            except Exception:
                output["row_test"][config] = traceback.format_exc()[-1800:]
                (OUT/"multi.json").write_text(json.dumps(output,indent=2))
                break
        if config == "graph_staged":
            cb = model.fast.colbert
            samples = {n: ["What was my meeting about?" if i%2 else "Where?" for i in range(n)]
                       for n in (1, 2, 4, 8, 16)}
            expected = {n: cb.queries(batch) for n, batch in samples.items()}
            started = time.perf_counter()
            try:
                cb.prepare_query_graphs()
                errors = {n: float(np.abs(cb.queries(batch) - expected[n]).max()) for n, batch in samples.items()}
                if not all(v < .005 for v in errors.values()):
                    raise ValueError(f"Unexpected CUDA graph differences: {errors}")
                output["capture"] = dict(seconds=time.perf_counter()-started, errors=errors,
                                         allocated=torch.cuda.memory_allocated())
            except Exception as exc:
                output["capture"] = dict(error=str(exc)[:1000])
                (OUT / "multi.json").write_text(json.dumps(output, indent=2))
                print(output["capture"], flush=True)
                break
        query = model.encode_query
        with DamaHub(model.encode_docs, query, fast=model.fast, cache_size=0, **kwargs) as hub:
            hub._scopes.update(scopes)
            check_writes(hub)
            agents = [hub.agent(str(i), read=scopes) for i in range(16)]
            workers = {k: v for k, v in (("query", hub._qbatch), ("token", hub._token_batch),
                                         ("scorer", hub._fast)) if v is not None}
            import resource
            for m in scopes.values():
                m._annotations = {}
            started = time.perf_counter()
            n_lines = sum(hub.prepare_annotations(name) for name in scopes)
            prep = output["prep"][config] = dict(lines=n_lines, seconds=time.perf_counter()-started,
                bytes=sum(len(line.encode()) for m in scopes.values() for line in m._annotations.values()),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            # Populate the CUDA index without submitting any evaluation question.
            warmup = "Which plans did we make for the weekend?"
            assert all(q != warmup for _, q in pairs)
            for name, _ in pairs:
                hub.packet(name, warmup, "assistant")
            fresh = []
            first_mismatches = 0
            for i in (0, 16):
                group = pairs[i:i+16]
                results, _ = burst([lambda j=j, s=s, q=q: agents[j].packet(s, q, "assistant")
                                    for j, (s, q) in enumerate(group)])
                for (pk, ms), (name, _) in zip(results, group):
                    assert not pk["cached"] and not pk["degraded"]
                    first_mismatches += any(pk[k] != reference[name][k] for k in ("text", "tokens", "rendered_tokens", "ids"))
                    fresh.append(ms)
            prep.update(first_mismatches=first_mismatches, first_reads=len(fresh), first_p95=float(np.percentile(fresh, 95)))
            for n in (1, 4, 8, 16):
                for kind in ("team", "distinct", "writes"):
                    times, wall, mismatches, stages = [], 0, 0, []
                    cpu_start = time.process_time()
                    before = {k: v.timings() for k, v in workers.items()}
                    for rnd in range(32 if n == 1 and kind != "writes" else 8):
                        selected = [pairs[(rnd * 5 + (i % 2 if kind == "team" else i)) % len(pairs)] for i in range(n)]
                        calls = [lambda i=i, s=s, q=q: agents[i].packet(s, q, "assistant")
                                 for i, (s, q) in enumerate(selected)]
                        if kind == "writes":
                            calls.append(lambda: hub.add("writer", [dict(session="w", date="2026-12-20",
                                                                          speaker="user", text=f"writer {n} {rnd}")]))
                        results, elapsed = burst(calls)
                        wall += elapsed
                        for (packet, latency), (name, _) in zip(results[:n], selected):
                            assert not packet["degraded"]
                            assert set(packet["ids"]) <= scopes[name]._turn_by_id.keys()
                            times.append(latency)
                            stages.append(packet["ms"])
                            mismatches += any(packet[k] != reference[name][k] for k in ("text", "tokens", "rendered_tokens", "ids"))
                    row = dict(config=config, n=n, kind=kind, reads=len(times), mismatches=mismatches,
                               p50=float(np.median(times)), p95=float(np.percentile(times, 95)), rps=len(times)/wall)
                    row["mean_ms"] = {k: float(np.mean([s[k] for s in stages])) for k in stages[0]}
                    row["cpu_ms_per_read"] = 1000*(time.process_time()-cpu_start)/len(times)
                    row["workers"] = {}
                    for k, v in workers.items():
                        count, calls, wait, service = [x-y for x, y in zip(v.timings(), before[k])]
                        row["workers"][k] = dict(batch=count/calls, queue_ms=1000*wait/count,
                                                  service_ms=1000*service/count)
                    output["results"].append(row)
                    print(row, flush=True)
        measurements = [row for row in output["results"] if row["config"] == config]
        p95 = {(row["kind"], row["n"]): row["p95"] for row in measurements}
        ratios = {kind: p95[kind, 16] / p95[kind, 1] for kind in ("team", "distinct")}
        output.setdefault("checks", {})[config] = {
            "p95_ratio": ratios,
            "matched": sum(row["reads"] - row["mismatches"] for row in measurements),
            "read_count": sum(row["reads"] for row in measurements),
            "passed": first_mismatches == 0 and max(ratios.values()) <= 2 and not any(row["mismatches"] for row in measurements),
        }
        (OUT / "multi.json").write_text(json.dumps(output, indent=2))
