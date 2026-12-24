"""Inspect the exported query models and measure the cost of a 16-question burst."""
def sweep(mode, work, data, root):
    from collections import Counter
    import numpy as np
    import torch, onnx, onnxruntime as ort
    from dama_model.memory import DamaMemory, BGE_PREFIX
    from transformers import AutoTokenizer
    from dama_model.memory import EMBED_ID
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = work / "ort"
    model = DamaMemory.load(fast_dir=work / "B", device="cpu", onnx_dir=folder, onnx_quant="int8", bge_threads=1)
    path, = Path("/kaggle/input").rglob("dev_index_manifest.json")
    questions = [json.loads((path.parent/"dev_indexes"/e["directory"]/"inputs.json").read_text())[1][0][1]
                 for e in json.loads(path.read_text())["histories"] if e["bench"]=="lme"][:32]
    cpu = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    out = dict(cpu=[x for x in cpu.splitlines() if x.startswith("model name")], vnni="vnni" in cpu, ort=ort.__version__)
    for file in sorted(folder.glob("*.onnx")):
        graph = onnx.load(file).graph
        ops = Counter(n.op_type for n in graph.node)
        first = next((i for i,n in enumerate(graph.node) if n.op_type=="MatMulInteger"),0)
        info = out[file.name] = dict(ops=dict(ops), mb=file.stat().st_size/1e6,
            sample=[(n.op_type,list(n.input),list(n.output)) for n in graph.node[max(0,first-4):first+5]])
        del graph
        if "colbert" in file.name:
            def inputs(qs):
                ids, att = model.fast.colbert.q_batch(qs)
                width = int(att.sum(1).max())
                return dict(ids=ids[:,:width].numpy(),att=att[:,:width].numpy())
        else:
            tok = AutoTokenizer.from_pretrained(EMBED_ID)
            def inputs(qs):
                enc = tok([BGE_PREFIX+x for x in qs],padding=True,truncation=True,return_tensors="np")
                return dict(ids=enc["input_ids"],att=enc["attention_mask"])
        so=ort.SessionOptions()
        so.intra_op_num_threads=so.inter_op_num_threads=1
        so.enable_profiling=True
        so.profile_file_prefix=str(work/"profile")
        sess=ort.InferenceSession(str(file),so,providers=["CPUExecutionProvider"])
        for q in questions[:4]:
            sess.run(None,inputs([q]))
        events=json.loads(Path(sess.end_profiling()).read_text())
        durations=Counter()
        for e in events:
            if e.get("cat")=="Node":
                durations[e["args"].get("op_name")]+=e["dur"]
        info["profile_us"]=durations.most_common(12)
        feeds=[inputs([q]) for q in questions]
        info["widths"]=[x["ids"].shape[1] for x in feeds]
        for n in (1,2,4,8,16):
            batches=[inputs(questions[i:i+n]) for i in range(0,32,n)]
            times=[]
            for _ in range(3):
                t=time.perf_counter()
                for b in batches:
                    sess.run(None,b)
                times.append((time.perf_counter()-t)*500)
            info[str(n)]=float(np.median(times))
        del sess
        (OUT/"profile.json").write_text(json.dumps(out,indent=2))
