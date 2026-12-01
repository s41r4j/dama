"""Evidence share and tokens of packing policies on the rebuilt BEAM pools (bc_sim.py output). Pure numpy, no model."""
import json, sys
from collections import defaultdict
import numpy as np

def pack(score, cost, budget, allow=None):
    order = np.argsort(-np.asarray(score), kind="stable"); out, used = [], 0
    for i in order:
        if allow is not None and not allow[i]: continue
        if used + cost[i] <= budget: out.append(int(i)); used += cost[i]
    return out, used

def share(rec, chosen):
    ev = set(rec["evidence"])
    if not ev: return None
    have = {rec["mid"][i] for i in chosen}
    return sum(m in have for m in ev) / len(ev)

def policies(rec):
    s, c = np.asarray(rec["sel"]), rec["cost"]
    user = np.array([x == "user" for x in rec["role"]]); capped = np.asarray(rec["cap"], bool); out = {}
    out["control_1500"] = pack(s, c, 1500)
    for R in (0, 300, 500, 750):
        u, uu = pack(s, c, 1500 - R, allow=user); a, au = pack(s, c, 1500 - uu, allow=~user)
        out[f"user_first_r{R}"] = (u + a, uu + au)
    mx = float(s[capped].max()) if capped.any() else 0.0
    for tau in (0.5, 0.7, 0.9, 0.97):
        out[f"gate{tau}_400"] = pack(s, c, 400 if mx >= tau else 1500)
    for b in (400, 800): out[f"fixed_{b}"] = pack(s, c, b)
    return out

def main(paths):
    recs = [json.loads(l) for p in paths for l in open(p)]; ok = [r for r in recs if r["ok"]]
    print(f"questions {len(recs)}; control reproduced {len(ok)} ({100*len(ok)/max(1,len(recs)):.1f}%)")
    agg, by_type = defaultdict(lambda: {"sh": [], "tok": []}), defaultdict(lambda: defaultdict(list))
    for r in ok:
        for name, (ch, used) in policies(r).items():
            sh = share(r, ch); agg[name]["tok"].append(used)
            if sh is not None: agg[name]["sh"].append(sh); by_type[name][r["type"]].append(sh)
    base = agg["control_1500"]
    print("| policy | evidence share % (n) | delta | mean tokens |\n|---|---|---|---|")
    for name, a in agg.items():
        print(f"| {name} | {100*np.mean(a['sh']):.1f} ({len(a['sh'])}) | {100*(np.mean(a['sh'])-np.mean(base['sh'])):+.1f} | {np.mean(a['tok']):.0f} |")
    types = sorted(by_type["control_1500"])
    print("| policy | " + " | ".join(t[:12] for t in types) + " |")
    for name in ("control_1500", "user_first_r0", "user_first_r500"):
        print(f"| {name} | " + " | ".join(f"{100*np.mean(by_type[name][t]):.0f}" for t in types) + " |")

if __name__ == "__main__": main(sys.argv[1:])
