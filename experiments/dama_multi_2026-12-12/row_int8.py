"""Experimental ONNX per-question dynamic quantization for the two Arm B query encoders."""
def independent_scales(path, batch):
    """Keep one activation scale per sequence and share the packed weight multiply."""
    import onnx
    import numpy as np
    from onnx import helper, numpy_helper, TensorProto
    model = onnx.load(path)
    graph = model.graph
    weights = {t.name:t for t in graph.initializer}
    nodes, zero_points = [], {}

    def constant(name, x):
        graph.initializer.append(numpy_helper.from_array(np.asarray(x), name))
        return name

    def op(kind, args, out, **kw):
        outputs = [out] if isinstance(out, str) else out
        nodes.append(helper.make_node(kind, args, outputs, **kw))
        return out

    axes = constant("rq_axes", np.array([2], np.int64))
    shape = constant("rq_shape", np.array([1,1,1],np.int64))
    split = constant("rq_split", np.ones(batch, np.int64))
    zero = constant("rq_zero",np.float32(0))
    mask = op("Cast", [op("Unsqueeze", ["att",axes], "rq_att")], "rq_mask", to=TensorProto.BOOL)
    for i, node in enumerate(graph.node):
        prefix = f"rq_{i}_"
        if node.op_type == "DynamicQuantizeLinear":
            # Mask padding at each linear input. It must not affect a sequence's range.
            x = op("Where",[mask,node.input[0],zero],prefix+"masked")
            rows = op("Split",[x,split],[prefix+str(j) for j in range(batch)],axis=0)
            triples = [op("DynamicQuantizeLinear",[row],[row+s for s in ("q","s","z")]) for row in rows]
            for k, target in enumerate(node.output):
                parts = [triple[k] for triple in triples]
                if k:
                    parts = [op("Reshape",[v,shape],v+"_3d") for v in parts]
                op("Concat",parts,target,axis=0)
            zero_points[node.output[0]] = node.output[2]
        elif node.op_type == "MatMulInteger" and node.input[0] in zero_points:
            x, weight, zp, wz = node.input
            assert zp == zero_points[x]
            w = numpy_helper.to_array(weights[weight])
            assert w.ndim == 2 and not np.any(numpy_helper.to_array(weights[wz]))
            # ORT only accepts scalar activation zero points in MatMulInteger.
            # (A - z) W = A W - z sum(W), with the correction done before the cast.
            sums = constant(prefix+"sum", w.sum(axis=0,dtype=np.int32))
            raw = op("MatMulInteger",[x,weight],prefix+"raw")
            shift = op("Cast",[zp],prefix+"shift",to=TensorProto.INT32)
            delta = op("Mul",[shift,sums],prefix+"delta")
            op("Sub",[raw,delta],node.output[0])
        else:
            nodes.append(node)
    if not zero_points:
        raise ValueError("No dynamic activations found")
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    for value in list(graph.input)+list(graph.output):
        value.type.tensor_type.shape.dim[0].dim_value=batch
    onnx.checker.check_model(model)
    return model.SerializeToString()


class RowSession:
    """Use the serial session on incomplete groups. Never quantize two questions together."""
    def __init__(self, serial, path, size):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.serial, self.size = serial, size
        self.group = ort.InferenceSession(independent_scales(path, size), options, providers=["CPUExecutionProvider"])

    def run(self, outputs, inputs):
        import numpy as np
        n, width = inputs["ids"].shape
        if n == 1:
            return self.serial.run(outputs, inputs)
        lengths = inputs["att"].sum(1)
        order = np.argsort(lengths, kind="stable")
        results = []
        for pos in range(0,n,self.size):
            indices = order[pos:pos+self.size]
            full = len(indices)==self.size
            groups = [indices] if full else [[i] for i in indices]
            for group in groups:
                end = int(lengths[group].max())
                feed = {k:v[group,:end] for k,v in inputs.items()}
                y, = (self.group if full else self.serial).run(outputs,feed)
                if y.ndim==3 and end < width:
                    y=np.pad(y, ((0,0),(0,width-end),(0,0)))
                results.append(y)
        return [np.concatenate(results)[np.argsort(order)]]
