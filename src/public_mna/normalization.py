from __future__ import annotations

from dataclasses import dataclass

from .periods import classify_period


NORMALIZATION_VERSION = "canonical-taxonomy-0.1"


@dataclass(frozen=True)
class MetricMapping:
    canonical_metric: str
    concepts: tuple[str, ...]
    statement_type: str
    period_kind: str
    units: tuple[str, ...]
    sign: int = 1


MAPPINGS: tuple[MetricMapping, ...] = (
    MetricMapping("revenue", ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"), "income_statement", "duration", ("USD",)),
    MetricMapping("cost_of_revenue", ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"), "income_statement", "duration", ("USD",)),
    MetricMapping("gross_profit", ("GrossProfit",), "income_statement", "duration", ("USD",)),
    MetricMapping("operating_income", ("OperatingIncomeLoss",), "income_statement", "duration", ("USD",)),
    MetricMapping("net_income", ("NetIncomeLoss", "ProfitLoss"), "income_statement", "duration", ("USD",)),
    MetricMapping("cash_and_cash_equivalents", ("CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"), "balance_sheet", "instant", ("USD",)),
    MetricMapping("current_assets", ("AssetsCurrent",), "balance_sheet", "instant", ("USD",)),
    MetricMapping("total_assets", ("Assets",), "balance_sheet", "instant", ("USD",)),
    MetricMapping("current_liabilities", ("LiabilitiesCurrent",), "balance_sheet", "instant", ("USD",)),
    MetricMapping("total_liabilities", ("Liabilities",), "balance_sheet", "instant", ("USD",)),
    MetricMapping("stockholders_equity", ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"), "balance_sheet", "instant", ("USD",)),
    MetricMapping("short_term_debt", ("ShortTermBorrowings", "ShortTermDebt", "ShortTermDebtCurrent"), "balance_sheet", "instant", ("USD",)),
    MetricMapping("long_term_debt", ("LongTermDebtNoncurrent", "LongTermDebtAndFinanceLeaseObligationsNoncurrent"), "balance_sheet", "instant", ("USD",)),
    MetricMapping("operating_cash_flow", ("NetCashProvidedByUsedInOperatingActivities",), "cash_flow", "duration", ("USD",)),
    MetricMapping("capital_expenditures", ("PaymentsToAcquirePropertyPlantAndEquipment",), "cash_flow", "duration", ("USD",), sign=1),
    MetricMapping("depreciation_and_amortization", ("DepreciationDepletionAndAmortization", "DepreciationDepletionAndAmortizationExpense"), "cash_flow", "duration", ("USD",)),
    MetricMapping("depreciation", ("Depreciation", "DepreciationExpense"), "cash_flow", "duration", ("USD",)),
    MetricMapping("amortization", ("AmortizationOfIntangibleAssets",), "cash_flow", "duration", ("USD",)),
    MetricMapping("shares_outstanding", ("EntityCommonStockSharesOutstanding", "CommonStocksIncludingAdditionalPaidInCapitalCommonStocksSharesOutstanding"), "equity", "instant", ("shares",)),
    MetricMapping("basic_shares", ("WeightedAverageNumberOfSharesOutstandingBasic",), "income_statement", "duration", ("shares",)),
    MetricMapping("diluted_shares", ("WeightedAverageNumberOfDilutedSharesOutstanding",), "income_statement", "duration", ("shares",)),
    MetricMapping("basic_eps", ("EarningsPerShareBasic",), "income_statement", "duration", ("USD/shares",)),
    MetricMapping("diluted_eps", ("EarningsPerShareDiluted",), "income_statement", "duration", ("USD/shares",)),
)


MAPPING_BY_CONCEPT = {concept: mapping for mapping in MAPPINGS for concept in mapping.concepts}


def map_fact(concept: str, unit: str, value: float, period_start, period_end, instant_date, fiscal_period):
    mapping = MAPPING_BY_CONCEPT.get(concept)
    if not mapping:
        return None
    if unit not in mapping.units:
        return None
    period_type = classify_period(period_start, period_end, instant_date, fiscal_period)
    expected = mapping.period_kind
    if expected == "instant" and period_type != "instant":
        confidence = 0.75
    elif expected == "duration" and period_type == "instant":
        confidence = 0.75
    else:
        confidence = 0.99
    normalized_value = abs(value) if mapping.canonical_metric == "capital_expenditures" else value * mapping.sign
    return {
        "canonical_metric": mapping.canonical_metric,
        "value": normalized_value,
        "currency": "USD" if unit == "USD" else None,
        "scale": 1,
        "period_type": period_type,
        "statement_type": mapping.statement_type,
        "source_type": "standard_xbrl",
        "normalization_method": f"direct:{concept}",
        "normalization_version": NORMALIZATION_VERSION,
        "confidence": confidence,
    }
