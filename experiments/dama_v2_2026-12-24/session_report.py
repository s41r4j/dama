"""Compare new weights against the original matched selector on fixed rows."""
from collections import defaultdict
import json
from validate_training import HERE,ROOT,check,summarize


def verify_sessions():
    for name in ("m1","m6"):
        path,=(ROOT/"research_notes/Fable_5.2_researcher/experiments").glob(
            f"dama_{name}_*/out_gen/paper/{name}/histories.jsonl")
        with path.open() as f:
            for h in map(json.loads,f):
                pairs={(t["dia"].split(":")[0],t["session"]) for t in h["turns"]}
                assert len(pairs)==len({x for x,y in pairs})==len({y for x,y in pairs})


def main():
    verify_sessions()
    base=check(HERE/"out_train/cache/fastnet_control","control")
    for arm in ("sessions","within"):
        folder=next((HERE/"out_sessions").rglob("fastnet_"+arm))
        candidate=check(folder,arm)
        meta=json.loads((folder/"validation.json").read_text())
        assert meta["session_weight"]==.2 and meta["seed"]==13
        groups=defaultdict(list)
        for key,r in candidate.items():
            assert base[key]["n"]==r["n"]
            if not r["n"]:
                continue
            dev=key[0]=="lme_dev"
            pair=((key[0],r["hid"].removesuffix("_abs") if dev else r["hid"]),
                  base[key]["complete"],r["complete"])
            groups["dev" if dev else "generated"].append(pair)
            if dev and r["kind"]=="multi-session":
                groups["dev_multi_session"].append(pair)
            if not dev and r["cross"]:
                groups["generated_cross"].append(pair)
            if not dev and r["kind"]=="temporal":
                groups["generated_temporal"].append(pair)
        for name,pairs in groups.items():
            stats=summarize(pairs)
            stats[arm]=stats.pop("support")
            print(name,stats)


if __name__=="__main__":
    main()
