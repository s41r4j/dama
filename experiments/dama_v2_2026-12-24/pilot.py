import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import beam
from directives import Directives

def run(data, selections):
    counts = defaultdict(Counter)
    details = []
    seen = set()
    for split, start, stop in [("100K",2,20), ("500K",0,35)]:
        path = data / f"beam_{split}.parquet"
        assert beam.sha256(path) == beam.FILES[split][1]
        for raw in beam.load(path)[start:stop]:
            conv = beam.conversation(raw,split)
            hid = conv["hid"]
            search = Directives(conv["turns"])
            for q in beam.questions(raw,hid):
                key = q["qid"]
                if key not in selections:
                    continue
                assert key not in seen
                seen.add(key)
                ids, old_complete = selections[key]
                result = search.recover(q["question"],ids)
                new = result[0] if result else ids
                gold = set(map(str,q["evidence"]))
                before, after = [{k.split(":")[0] for k in v} for v in (ids,new)]
                assert (gold <= before if gold else None) == old_complete
                gained = int(not gold <= before and gold <= after)
                lost = int(gold <= before and not gold <= after)
                details.append((hid,gained-lost))
                for name in ("all",split,q["type"]):
                    counts[name].update(n=1, annotated=int(bool(gold)), changed=int(bool(result)),
                        gained=gained,lost=lost,added=len(gold & (after-before)),removed=len(gold & (before-after)))
    assert len(seen)==len(selections)==530
    groups = sorted(set(h for h,d in details))
    assert len(groups)==53
    delta = np.array([sum(d for h,d in details if h==g) for g in groups])
    draws = np.random.default_rng(0).choice(delta,(10000,len(groups)))
    return dict(counts=counts, interval_pp=np.percentile(draws.sum(1)*100/530,[2.5,97.5]).tolist())

if __name__=="__main__":
    folder, = Path("/kaggle/input").rglob("beam_100K.parquet")
    result = run(folder.parent,json.loads(Path("selections.json").read_text()))
    Path("/kaggle/working/result.json").write_text(json.dumps(result))
