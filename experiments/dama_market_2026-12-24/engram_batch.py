"""Cache only identical prompts within a single ENGRAM ingest."""
from concurrent.futures import ThreadPoolExecutor
from dmbm.systems.engram import Engram, ROUTER, EPISODIC, SEMANTIC, PROCEDURAL


class BatchedEngram(Engram):
    def _render(self, recs, keep):
        # Measure a matched-budget variant without changing native top-25 output.
        from dmbm.systems import base
        raw = super()._render(recs, keep)
        if not hasattr(self, "measure_budget"):
            return raw
        if getattr(base._TT, "name", None) != "o200k_base":
            raise RuntimeError("Matched budget requires o200k_base")
        for count in range(len(keep), -1, -1):
            packet = super()._render(recs, keep[:count])
            tokens = base.ntok(packet)
            if tokens <= self.measure_budget:
                self.matched_packet = packet
                self.stats.update(native_records=len(keep), matched_records=count,
                                  matched_tokens=tokens, matched_limit=self.measure_budget)
                break
        return raw

    def request(self,prompt):
        return super()._ask(prompt)

    def ingest(self, hid, sessions):
        cache = {}
        self.stats = dict(asked=0, unique=0, malformed=0, invalid_routes=0)
        ask = self.request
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


class ExtendedEngram(BatchedEngram):
    """Keep only aggregate finish and parsing counts, never response text."""
    def ingest(self,hid,sessions):
        from collections import Counter
        from threading import Lock
        self.lock=Lock()
        self.counts=Counter()
        super().ingest(hid,sessions)
        self.stats["outcomes"]=dict(self.counts)

    def request(self,prompt):
        from dmbm.systems.engram import _json
        kind=next(k for k,t in [("route",ROUTER),("episodic",EPISODIC),
                                ("semantic",SEMANTIC),("procedural",PROCEDURAL)]
                  if prompt.startswith(t.split("{")[0]))
        response=self.client.chat.completions.create(model=self.llm_model,
            messages=[{"role":"user","content":prompt}],max_tokens=300 if kind=="route" else 1024)
        choice=response.choices[0]
        value=_json(choice.message.content or "")
        status="parsed" if isinstance(value,dict) and value else "empty_or_invalid"
        with self.lock:
            self.counts[f"{kind}/{choice.finish_reason}/{status}"]+=1
        return value
