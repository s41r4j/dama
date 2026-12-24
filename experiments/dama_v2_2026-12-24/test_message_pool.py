from message_pool import exchange, MessagePool


def test_exchange_preserves_coverage_and_exact_cost():
    ids = ["a","b","a","b","c","d"]
    costs = [10,5,10,5,14,2]
    assert exchange([0,1,2,3], [4,5], ids,costs)==[0,1,4]
    assert exchange([0,1,2,3], [4,5], ids,costs, reserve=3)==[0,1,2,5]
    assert exchange([0,1], [4], ids,costs)==[0,1]
    assert exchange([0,1,2,3], [0,1], ids,costs)==[0,1,2,3]


def test_one_chunk_per_message():
    turns = [dict(dia="1:0", text="dogs"),dict(dia="1:1",text="train dogs"),
             dict(dia="2:0",text="cats")]
    assert list(MessagePool(turns).rank("dogs",[0.1,1,0]))==[1]
