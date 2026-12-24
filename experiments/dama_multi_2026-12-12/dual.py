"""Two-process, scope-partitioned Kaggle trial. Bundled after stage2_multi.py by pack.py."""


def _serve(rank, work, pipes, configs):
    import torch
    from dama_model.hub import DamaHub
    from dama_model.memory import DamaMemory
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    model = DamaMemory.load(fast_dir=work / "B", device=f"cuda:{rank}")
    path, = Path("/kaggle/input").rglob("dev_index_manifest.json")
    manifest = json.loads(path.read_text())
    assert model.fast.fingerprint() == manifest["model"]
    entries = [e for e in manifest["histories"] if e["bench"] == "lme"][:32]
    scopes, info = {}, {}
    for i in range(rank, 32, 2):
        e = entries[i]
        folder = path.parent / "dev_indexes" / e["directory"]
        turns, questions = json.loads((folder / "inputs.json").read_text())
        assert hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest() == e["turns_sha256"]
        m = DamaMemory(model.encode_docs, model.encode_query, fast=model.fast)
        m.add(turns)
        DamaHub._restore_indexes(m, folder, e)
        assert not m._needs_build()
        q = questions[0][1]
        scopes[e["hid"]] = m
        info[i] = (e["hid"], q, dict(m.packet(q, "assistant")))
    pipes[0].send(info)
    captured = False
    for config, options in configs.items():
        if config.startswith("graph_") and not captured:
            model.fast.colbert.prepare_query_graphs()
            captured = True
        with DamaHub(model.encode_docs, model.encode_query, fast=model.fast, cache_size=0, **options) as hub:
            hub._scopes.update(scopes)
            check_writes(hub)
            for name in scopes:
                hub.prepare_annotations(name)
                hub.packet(name, "Which plans did we make for the weekend?", "assistant")

            def handle(i, pipe):
                agent = hub.agent(str(i), read=scopes, write=["writer"] if i == 16 else [])
                while True:
                    data = pipe.recv()
                    if data is None:
                        return
                    try:
                        if i == 16:
                            agent.add("writer", [dict(session="w", date="2026-12-20", speaker="user", text=data)])
                            pipe.send(True)
                        else:
                            name, question = data
                            packet = agent.packet(name, question, "assistant")
                            assert set(packet["ids"]) <= scopes[name]._turn_by_id.keys()
                            pipe.send(dict(packet))
                    except Exception as exc:
                        pipe.send(str(exc))

            with ThreadPoolExecutor(len(pipes)) as pool:
                tasks = [pool.submit(handle, i, pipe) for i, pipe in enumerate(pipes)]
                pipes[0].send(config)
                for task in tasks:
                    task.result()


def _receive(pipe, timeout=60):
    if not pipe.poll(timeout):
        raise TimeoutError("Shard did not reply")
    return pipe.recv()


def dual_sweep(mode, work, data, root):
    import multiprocessing as mp
    import numpy as np
    ctx = mp.get_context("spawn")
    common = dict(pool_workers=1, gpu_index_mb=6000, batch_maxsim=True, cache_annotations=True)
    configs = {f"graph_{wait}ms": dict(common, parallel_queries=True, staged_queries=True,
                                            fast_wait_ms=wait) for wait in (2, 1, 3)}
    configs = {"parallel": dict(common, parallel_queries=True, token_stream=True, fast_wait_ms=2), **configs}
    clients, processes, info = [], [], {}
    output = dict(configs=configs, results=[], checks={})
    try:
        for rank in range(2):
            parent, child = zip(*(ctx.Pipe() for _ in range(17)))
            proc = ctx.Process(target=_serve, args=(rank, work, child, configs))
            proc.start()
            processes.append(proc)
            clients.append(parent)
            for end in child:
                end.close()
        for parent in clients:
            info.update(_receive(parent[0], 420))
        assert len(info) == len({v[0] for v in info.values()}) == 32
        owners = {name: i % 2 for i, (name, _, _) in info.items()}

        def rpc(rank, i, payload):
            pipe = clients[rank][i]
            pipe.send(payload)
            reply = _receive(pipe)
            if isinstance(reply, str):
                raise RuntimeError(reply)
            return reply

        for config in configs:
            for parent in clients:
                assert _receive(parent[0], 240) == config
            p95, matched, reads = {}, 0, 0
            for n, kind in [(16, "first")] + [(n, k) for n in (1, 4, 8, 16) for k in ("team", "distinct", "writes")]:
                times, wall, miss = [], 0, 0
                rounds = 2 if kind == "first" else 32 if n == 1 and kind != "writes" else 12
                for rnd in range(rounds):
                    start = rnd * (16 if kind == "first" else 5)
                    chosen = [info[(start + (i % 2 if kind == "team" else i)) % 32] for i in range(n)]
                    calls = [lambda i=i, s=s, q=q: rpc(owners[s], i, (s, q)) for i, (s, q, _) in enumerate(chosen)]
                    if kind == "writes":
                        calls.append(lambda: rpc(rnd % 2, 16, f"writer {n} {rnd}"))
                    results, elapsed = burst(calls)
                    wall += elapsed
                    for (pk, ms), (_, _, ref) in zip(results[:n], chosen):
                        assert not pk["degraded"]
                        times.append(ms)
                        miss += any(pk[k] != ref[k] for k in ("ids", "text", "tokens", "rendered_tokens"))
                reads += len(times)
                matched += len(times) - miss
                p95[kind, n] = float(np.percentile(times, 95))
                row = dict(config=config, kind=kind, n=n, reads=len(times), mismatches=miss,
                           p50=float(np.median(times)), p95=p95[kind, n], rps=len(times)/wall)
                output["results"].append(row)
                print(row, flush=True)
            ratios = {k: p95[k, 16]/p95[k, 1] for k in ("team", "distinct")}
            output["checks"][config] = dict(p95_ratio=ratios, matched=matched, read_count=reads,
                                             passed=matched == reads and max(ratios.values()) <= 2)
            (OUT / "multi.json").write_text(json.dumps(output, indent=2))
            for parent in clients:
                for pipe in parent:
                    pipe.send(None)
        for proc in processes:
            proc.join(60)
            assert proc.exitcode == 0
    finally:
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join()


sweep = dual_sweep
