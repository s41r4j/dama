"""Balanced LoCoMo repeated crossover on two independent CPU hosts."""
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
sub('if "beam" in pinned:', 'if False:  # no BEAM data in this crossover')
sub('if e["bench"]!="lme":','if e["bench"]=="locomo":')
sub('m.stop_expired=policy!="base"','m.stop_expired=policy in ("expiry","yield")')
sub('orders=list(permutations(("base","expiry","yield")))','''arms=("base","expiry","quiet","yield")
    orders=[[arms[(k+j)%4] for j in (0,1,3,2)] for k in range(4)]''')
sub('                for pos,p in enumerate(orders[(i//2)%6]):','''                for repeat in range(4):
                  block=f"{group}-{i//2}-{repeat}"
                  order=orders[(repeat+i//2)%4]
                  for pos,p in enumerate(order[::-1] if REPLICA else order):''')
sub('quiet if p=="yield" else spin','quiet if p in ("quiet","yield") else spin')
sub('assert len(rows)==3*820','assert len(rows)==4*4*300')
sub('OUT/"contention.json"','OUT/f"factorial_{REPLICA}.json"')
sub('dict(rows=rows,model=manifest','dict(replica=REPLICA,rows=rows,model=manifest')
for n in (0,1):
    meta.update(id=f"anonymousus3r/dama-locomo-factorial-{n}",title=f"DAMA LoCoMo Factorial {n}",enable_tpu=False)
    dest=Path(f"k_factorial_{n}")
    code=f"REPLICA={n}\n"+s
    ast.parse(code)
    dest.mkdir()
    (dest/meta["code_file"]).write_text(code)
    (dest/"kernel-metadata.json").write_text(json.dumps(meta))
