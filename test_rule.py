from agents import recommend

ITEMS = [
    {"ProductID": 11, "Quantity": 12},
    {"ProductID": 42, "Quantity": 10},
    {"ProductID": 72, "Quantity": 5},
]


def test_match_approves():
    assert recommend(ITEMS, {11: 12, 42: 10, 72: 5})["recommendation"] == "APPROVE"


def test_mismatch_holds_and_names_ap():
    r = recommend(ITEMS, {11: 12, 42: 9, 72: 5})
    assert r["recommendation"] == "HOLD"
    assert r["confirm_with"] == "Accounts Payable team"


def test_missing_needs_info():
    r = recommend(ITEMS, {11: 12, 42: 10})
    assert r["recommendation"] == "NEED MORE INFO"
    assert r["missing_received_info"] == [72]


def test_mismatch_beats_missing():
    assert recommend(ITEMS, {11: 11})["recommendation"] == "HOLD"


def test_empty_order_needs_info():
    assert recommend([], {})["recommendation"] == "NEED MORE INFO"
