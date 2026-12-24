from directives import Directives, ntok


def line(i, text, role="user"):
    return dict(i=i, dia=f"{i}:0", text=text, speaker=role, date="1 May 2023", date_raw="1 May 2023")


def test_recover_without_name_or_missing_term():
    policy = Directives([line(1,"I prefer morning train journeys."),
                         line(2,"What are today's morning train times?"),
                         line(3,"This unrelated passage " * 600,"assistant")])
    ids, text = policy.recover("morning train tickets", ["2:0","3:0"])
    assert ids == ["1:0","2:0"]
    assert ntok(text) <= 1500
    assert policy.recover("morning train tickets",ids) is None


def test_preserves_user_and_rejects_weak_and_wrong_speaker():
    policy = Directives([line(1, "I prefer morning train journeys."), line(2,"extra " * 1600)])
    assert policy.recover("morning train tickets",["2:0"]) is None
    assert policy.recover("train",[]) is None
    assert Directives([line(1,"I prefer morning train journeys.","assistant")]).recover("morning train",[]) is None
