from datetime import date

from public_mna.periods import classify_period


def test_classifies_instants_and_durations():
    assert classify_period(None, date(2025, 12, 31), date(2025, 12, 31), "FY") == "instant"
    assert classify_period(date(2025, 1, 1), date(2025, 12, 31), None, "FY") == "annual"
    assert classify_period(date(2025, 1, 1), date(2025, 3, 31), None, "Q1") == "quarterly"
    assert classify_period(date(2025, 1, 1), date(2025, 9, 30), None, "Q3") == "year_to_date"
