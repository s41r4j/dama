"""Diagnostic only. Constrain A-Mem's evolution output to the neighbors it requested."""
import copy
import re


def constrain(prompt, response_format):
    if response_format.get("type")!="json_schema":
        return response_format
    schema=response_format["json_schema"]["schema"]
    if "should_evolve" not in schema.get("properties",{}):
        return response_format
    match=re.search(r"The number of neighbors is (\d+)\.",prompt)
    if not match or not 1<=int(match[1])<=5:
        raise ValueError("unexpected A-Mem neighbor count")
    n=int(match[1])
    fmt=copy.deepcopy(response_format)
    props=fmt["json_schema"]["schema"]["properties"]
    props["actions"].update(maxItems=2,items={"type":"string","enum":["strengthen","update_neighbor"]})
    for k in ("new_tags_neighborhood","new_context_neighborhood","suggested_connections"):
        props[k]["maxItems"]=n
    props["tags_to_update"]["maxItems"]=6
    props["new_tags_neighborhood"]["items"]["maxItems"]=6
    return fmt


def install():
    import json
    from openai.resources.chat.completions import Completions
    original=Completions.create
    stats={"evolution":0,"malformed":0}
    def create(self,*args,**kwargs):
        fmt=kwargs.get("response_format") or {}
        prompt=" ".join(str(m["content"]) for m in kwargs["messages"])
        scoped=constrain(prompt,fmt)
        if scoped is not fmt:
            stats["evolution"]+=1
            kwargs["response_format"]=scoped
        try:
            reply=original(self,*args,**kwargs)
            json.loads(reply.choices[0].message.content)
            return reply
        except Exception:
            stats["malformed"]+=1
            raise
    Completions.create=create
    return stats
