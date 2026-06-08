from datetime import date

from public_mna.normalization import map_fact


def test_maps_revenue_and_normalizes_capex_sign():
    revenue = map_fact("Revenues", "USD", 100.0, date(2025, 1, 1), date(2025, 12, 31), None, "FY")
    capex = map_fact("PaymentsToAcquirePropertyPlantAndEquipment", "USD", -12.0, date(2025, 1, 1), date(2025, 12, 31), None, "FY")

    assert revenue["canonical_metric"] == "revenue"
    assert revenue["value"] == 100.0
    assert capex["canonical_metric"] == "capital_expenditures"
    assert capex["value"] == 12.0


def test_rejects_unexpected_units():
    assert map_fact("Revenues", "EUR", 100.0, date(2025, 1, 1), date(2025, 12, 31), None, "FY") is None
