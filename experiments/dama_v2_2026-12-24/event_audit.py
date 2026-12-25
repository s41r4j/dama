"""Locate cited-message losses on the frozen BEAM development histories."""
import json
from pathlib import Path
from packet_report import report

root=Path(__file__).resolve().parent


def audit():
    packets=json.loads((root/"out_packets/packets.json").read_text())
    report(packets)
    pools=json.loads((root/"out_message/message.json").read_text())
    by={r["qid"]:r for r in pools}
    assert len(by)==len(pools)==530 and set(by)=={r["qid"] for r in packets}
    rows=[]
    for r in packets:
        if ":event_ordering:" not in r["qid"]:
            continue
        pool=by[r["qid"]]
        gold=set(r["gold"])
        assert len(gold)==pool["gold"] and pool["hid"]==r["hid"]
        counts=[len(gold),pool["base"]["hits"]]
        for arm in ("base","base_diverse"):
            found={i.rsplit(":",1)[0] for i in r["arms"][arm]["ids"]}
            counts.append(len(found & gold))
        assert max(counts[2:])<=counts[1]<=counts[0]
        rows.append(counts)
    assert len(rows)==53
    for col,label in enumerate(("cited","pool","packet","diverse")):
        print(label,sum(r[col] for r in rows),"complete",sum(r[col]==r[0] for r in rows),
              "empty",sum(not r[col] for r in rows))


if __name__=="__main__":
    audit()
