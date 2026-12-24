"""Paired GTE intra-op threads with fixed spinning and expiry."""
import ast,base64,json
from pathlib import Path
src=Path("k_contention")
meta=json.loads((src/"kernel-metadata.json").read_text())
assert meta["is_private"] and not meta["enable_gpu"]
s=(src/meta["code_file"]).read_text()
i=s.index("MEMORY_SOURCE =")
blob=Path("../../code/dama_model/memory.py").read_bytes()
assert b"needs_selector_items" in blob
s=s[:i]+"MEMORY_SOURCE = "+repr(base64.b64encode(blob).decode())+s[s.index("\n",i):]
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub('threads=2, quantize="int8", spin=False','threads=1, quantize="int8", spin=True')
sub('quiet=cb._q_sess','''single=cb._q_sess
    assert cb.kind=="gte"
    assert [sess.get_session_options().intra_op_num_threads for sess in (single,spin)]==[1,2]''')
sub('m.stop_expired=policy!="base"','m.stop_expired=True')
sub('orders=list(permutations(("base","expiry","yield")))','orders=[("two","one"),("one","two")]')
sub('                for pos,p in enumerate(orders[(i//2)%6]):','''                for repeat in range(2):
                  block=f"{group}-{i//2}-{repeat}"
                  for pos,p in enumerate(orders[(repeat+i//2+REPLICA)%2]):''')
sub('quiet if p=="yield" else spin','single if p=="one" else spin')
sub('assert len(rows)==3*820','assert len(rows)==2*2*820')
sub('OUT/"contention.json"','OUT/f"threads_{REPLICA}.json"')
sub('dict(rows=rows,model=manifest','dict(replica=REPLICA,rows=rows,model=manifest')
for n in (0,1):
    meta.update(id=f"anonymousus3r/dama-gte-threads-{n}",title=f"DAMA GTE Threads {n}",enable_tpu=False)
    dest=Path(f"k_threads_{n}")
    code=f"REPLICA={n}\n"+s
    ast.parse(code)
    dest.mkdir()
    (dest/meta["code_file"]).write_text(code)
    (dest/"kernel-metadata.json").write_text(json.dumps(meta))
