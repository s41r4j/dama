from dmbm.schema import Turn, Session
from dmbm.systems.thirdparty import mem0_messages


def test_original_roles_and_named_people():
    session = Session("s","today",[Turn("user","hi","1"),Turn("assistant","hello","2")])
    assert mem0_messages(session)==[dict(role="user",content="hi"),dict(role="assistant",content="hello")]
    assert mem0_messages(Session("s","today",[Turn("Ali","hi","1")]))==[dict(role="user",content="Ali: hi")]
