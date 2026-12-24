"""Override the recovery screen's candidates with rank fusion, keeping both controls."""
def variants(x, scores, turns):
    import numpy as np
    from dama_model.metrics import pack

    def rank(s):
        return np.argsort(np.argsort(-np.asarray(s), kind="stable")) + 1

    cost = x["cost"]
    yield "normal", pack(scores, cost, 1500)
    yield "fallback", pack(x["rrf"], cost, 1500)
    learned, pool = rank(scores), rank(x["rrf"])
    user = np.array([t["speaker"].casefold() == "user" for t in turns])
    for weight, name in ((.5, "light"), (1., "equal")):
        combined = 1 / (10 + learned) + weight / (10 + pool)
        yield "normal_" + name, pack(combined, cost, 1500)
        yield "normal_" + name + "_speaker", pack(combined * (1 + .15 * user), cost, 1500)
    yield "normal_speaker", pack((1 + .15 * user) / (10 + learned), cost, 1500)
