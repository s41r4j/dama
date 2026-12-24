"""Cache only identical prompts within a single ENGRAM ingest."""
from concurrent.futures import ThreadPoolExecutor
from dmbm.systems.engram import Engram, ROUTER, EPISODIC, SEMANTIC, PROCEDURAL


class BatchedEngram(Engram):
    def ingest(self, hid, sessions):
        cache = {}
        self.stats = dict(asked=0, unique=0, malformed=0, invalid_routes=0)
        ask = super()._ask
        def stage(prompts):
            prompts = list(dict.fromkeys(p for p in prompts if p not in cache))
            with ThreadPoolExecutor(max_workers=16) as pool:
                for prompt,value in zip(prompts,pool.map(ask,prompts),strict=True):
                    if not isinstance(value,dict) or not value:
                        self.stats["malformed"]+=1
                        value={}
                    cache[prompt]=value
        messages=[(f"{t.speaker}: {t.text}",s.date) for s in sessions for t in s.turns]
        stage(ROUTER.format(message=m) for m,d in messages)
        extracts=[]
        for msg,date in messages:
            route=cache[ROUTER.format(message=msg)]
            if not all(type(route.get(k)) is bool for k in ("episodic","semantic","procedural")):
                self.stats["invalid_routes"]+=1
            for key,template in (("episodic",EPISODIC),("semantic",SEMANTIC),("procedural",PROCEDURAL)):
                if route.get(key):
                    extracts.append(template.format(message=msg,timestamp=date))
        stage(extracts)
        self.stats["unique"]=len(cache)
        self._responses=cache
        try:
            super().ingest(hid,sessions)
            self.stats["records"]=len(self.mem[hid][0])
        finally:
            del self._responses

    def _ask(self,prompt):
        self.stats["asked"]+=1
        return self._responses[prompt]
