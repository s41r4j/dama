"""The DAMA-M input / output contract (dama_model.contract). numpy only."""
import sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from dama_model import contract as C


def test_line_format_matches_training():
    assert C.format_line(datetime(2023, 5, 1, 14, 3), "Ann", "hi") == "(1 May 2023) Ann: hi"
    assert C.format_line("2024-03-15T10:00:00", "user", "x") == "(15 March 2024) user: x"
    assert C.format_line("8 May, 2023", "Bob", "y") == "(8 May, 2023) Bob: y"            # benchmark strings pass through
    assert C.strip_id("[m:D1:3] (1 May 2023) Ann: hi") == "(1 May 2023) Ann: hi"


def test_read_cap_best_rrf_first_skips_what_does_not_fit():
    rrf, cost = [0.1, 0.9, 0.5, 0.7], [50, 100, 30, 500]
    assert C.read_cap(rrf, cost, pool_cap=160, line_cap=200).tolist() == [False, True, True, False]
    assert C.read_cap(rrf, cost, pool_cap=400, line_cap=200).tolist() == [True, True, True, True]   # 500 counts as 200


def test_full_scores_put_unread_lines_below_read_ones_in_rrf_order():
    rrf, cap = np.array([0.1, 0.9, 0.5, 0.7]), np.array([False, True, True, False])
    f = C.full_scores(rrf, cap, [0.2, 0.01])
    assert f[1] == 0.2 and f[2] == 0.01 and max(f[0], f[3]) < 0.0 and f[3] > f[0]


def test_pack_threshold_stops_below_p_min_and_keeps_budget():
    s, cost = [0.9, 0.2, 0.8, 0.6], [10, 10, 30, 10]
    assert C.pack_threshold(s, cost, 0.5, 100) == [0, 2, 3] and C.pack_threshold(s, cost, 0.5, 25) == [0, 3]
