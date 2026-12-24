import pytest
from bounded_amem import constrain


def test_bound_only_evolution_and_do_not_mutate():
    other={"type":"json_object"}
    assert constrain("",other) is other
    props={key:{"items":{}} for key in ("should_evolve","actions","tags_to_update","suggested_connections",
                                        "new_tags_neighborhood","new_context_neighborhood")}
    fmt={"type":"json_schema","json_schema":{"schema":{"properties":props}}}
    result=constrain("The number of neighbors is 3.",fmt)["json_schema"]["schema"]["properties"]
    assert result["actions"]["maxItems"]==2 and result["new_context_neighborhood"]["maxItems"]==3
    assert "maxItems" not in props["actions"]
    with pytest.raises(ValueError):
        constrain("The number of neighbors is 0.",fmt)
