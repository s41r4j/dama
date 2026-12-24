"""Compare within-question allocation on eligible cited turns only."""
from collections import defaultdict
from sentence_audit import load
from span_report import report


def allocate(group):
    # Preserve one learned winner per turn. Spend exactly up to the original
    # top-two character allowance on additional sentences, in confidence order.
    picks=[set(r["picks"]["single"]) for r in group]
    budget=sum(sum(r["lengths"][j]+1 for j in r["picks"]["ranked"]) for r in group)
    left=budget-sum(r["lengths"][next(iter(s))]+1 for r,s in zip(group,picks,strict=True))
    candidates=[]
    for i,r in enumerate(group):
        for j,score in enumerate(r["scores"]):
            if j not in picks[i]:
                candidates.append((max(r["scores"])-score,i,j))
    for _,i,j in sorted(candidates):
        cost=group[i]["lengths"][j]+1
        if cost<=left and len(picks[i])<3:
            picks[i].add(j)
            left-=cost
    return picks,budget,budget-left


def evaluate(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["hid"],r["qid"]].append(r)
    pairs=[]
    for group in groups.values():
        if len(group)<2:
            continue
        picks,budget,spent=allocate(group)
        assert spent<=budget
        old=all(r["target"] in r["picks"]["ranked"] for r in group)
        new=all(r["target"] in p for r,p in zip(group,picks,strict=True))
        pairs.append(dict(group[0],maxsim=old,learned=new))
    if not pairs:
        return None
    return dict(questions=len(pairs),fixed=sum(r["maxsim"] for r in pairs),
                adaptive=sum(r["learned"] for r in pairs),ci=report(pairs,False)["vs_maxsim_ci"])


if __name__=="__main__":
    data=load()
    for b in ("lme","beam"):
        print(b,evaluate([r for r in data if r["bench"]==b]))
