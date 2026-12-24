"""Synthetic-only diagnostic. Do not import in a dataset runner."""
import json
from pathlib import Path


def trace():
    from openai.resources.chat import completions as cc
    orig, aorig = cc.Completions.create, cc.AsyncCompletions.create
    def record(reply,kw):
        c=reply.choices[0]
        fmt=kw.get("response_format") or {}
        with Path("calls.jsonl").open("a") as out:
            print(json.dumps(dict(fmt=fmt.get("type"),finish=c.finish_reason,
                                  output=c.message.content)),file=out)
        return reply
    def sync(self,*args,**kw):
        return record(orig(self,*args,**kw),kw)
    async def async_call(self,*args,**kw):
        return record(await aorig(self,*args,**kw),kw)
    cc.Completions.create=sync
    cc.AsyncCompletions.create=async_call
