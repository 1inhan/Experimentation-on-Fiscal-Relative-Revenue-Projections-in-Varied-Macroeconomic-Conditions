from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


QUARTER_RE = re.compile(r"^(?P<year>20\d{2})q(?P<quarter>[1-4])\.zip$")
REQUIRED_MEMBERS = ("sub.txt", "num.txt", "tag.txt", "pre.txt")
CANONICAL_TAGS: dict[str, tuple[str, ...]] = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "cost_of_revenue": ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "income_before_tax": ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",),
    "income_tax_expense": ("IncomeTaxExpenseBenefit",),
    "interest_expense": ("InterestExpenseNonoperating", "InterestExpense"),
    "assets": ("Assets",),
    "current_assets": ("AssetsCurrent",),
    "liabilities": ("Liabilities",),
    "current_liabilities": ("LiabilitiesCurrent",),
    "stockholders_equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "cash_and_equivalents": ("CashAndCashEquivalentsAtCarryingValue",),
    "short_term_debt": ("ShortTermBorrowings", "ShortTermDebt", "ShortTermDebtCurrent"),
    "long_term_debt": ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligationsNoncurrent"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
    "capital_expenditures": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "depreciation_and_amortization": ("DepreciationDepletionAndAmortization", "DepreciationDepletionAndAmortizationExpense"),
    "rd_expense": ("ResearchAndDevelopmentExpense",),
    "sga_expense": ("SellingGeneralAndAdministrativeExpense",),
    "share_based_compensation": ("ShareBasedCompensation", "ShareBasedCompensationArrangementByShareBasedPaymentAwardExpense"),
    "basic_shares": ("WeightedAverageNumberOfSharesOutstandingBasic",),
    "diluted_shares": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
    "basic_eps": ("EarningsPerShareBasic",),
    "diluted_eps": ("EarningsPerShareDiluted",),
}
TAG_TO_CANONICAL = {tag: metric for metric, tags in CANONICAL_TAGS.items() for tag in tags}
FLOW_METRICS = {
    "revenue",
    "cost_of_revenue",
    "gross_profit",
    "operating_income",
    "net_income",
    "income_before_tax",
    "income_tax_expense",
    "interest_expense",
    "operating_cash_flow",
    "capital_expenditures",
    "depreciation_and_amortization",
    "rd_expense",
    "sga_expense",
    "share_based_compensation",
    "basic_shares",
    "diluted_shares",
    "basic_eps",
    "diluted_eps",
}
STOCK_METRICS = set(CANONICAL_TAGS) - FLOW_METRICS


@dataclass(frozen=True)
class ZipInventory:
    filename: str
    year: int
    quarter: int
    size_bytes: int
    sha256: str
    sub_rows: int
    num_rows: int
    tag_rows: int
    pre_rows: int
    has_sub: bool
    has_num: bool
    has_tag: bool
    has_pre: bool
    validation_status: str


def discover_quarter_zips(raw_dir: Path) -> list[Path]:
    return sorted(path for path in raw_dir.glob("*.zip") if QUARTER_RE.match(path.name))


def expected_quarter_names(start_year: int = 2010, end_year: int = 2025) -> list[str]:
    return [f"{year}q{quarter}.zip" for year in range(start_year, end_year + 1) for quarter in range(1, 5)]


def audit_sec_fsds(raw_dir: Path, interim_dir: Path, output_dir: Path) -> dict:
    interim_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    inventories = [inventory_zip(path) for path in discover_quarter_zips(raw_dir)]
    manifest_path = interim_dir / "sec_fsds_manifest.csv"
    write_manifest(manifest_path, inventories)
    coverage = build_coverage_report(raw_dir, inventories)
    coverage_path = output_dir / "sec_coverage_report.json"
    coverage_path.write_text(json.dumps(coverage, indent=2, sort_keys=True))
    return {
        "manifest_path": str(manifest_path),
        "coverage_path": str(coverage_path),
        "coverage": coverage,
    }


def select_annual_filings(
    raw_dir: Path,
    interim_dir: Path,
    *,
    start_fy: int = 2010,
    end_fy: int = 2025,
) -> dict:
    """Select one U.S. annual 10-K filing per CIK and fiscal year."""
    interim_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, str]] = []
    for zip_path in discover_quarter_zips(raw_dir):
        match = QUARTER_RE.match(zip_path.name)
        if not match:
            continue
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open("sub.txt") as handle:
                reader = csv.DictReader((line.decode("latin1") for line in handle), delimiter="\t")
                for row in reader:
                    if not is_us_annual_row(row):
                        continue
                    fy = safe_int(row.get("fy"))
                    if fy is None or fy < start_fy or fy > end_fy:
                        continue
                    row = dict(row)
                    row["source_zip"] = zip_path.name
                    row["source_year"] = match.group("year")
                    row["source_quarter"] = match.group("quarter")
                    row["is_amendment"] = "1" if row.get("form") == "10-K/A" else "0"
                    candidates.append(row)

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in candidates:
        grouped[(row["cik"], row["fy"])].append(row)

    selected: list[dict[str, str]] = []
    duplicates: list[dict[str, str]] = []
    for key, rows in grouped.items():
        ranked = sorted(rows, key=filing_selection_key, reverse=True)
        selected_adsh = ranked[0]["adsh"]
        for rank, row in enumerate(ranked, start=1):
            row = dict(row)
            row["selection_rank"] = str(rank)
            row["selected"] = "1" if row["adsh"] == selected_adsh else "0"
            row["duplicate_group_size"] = str(len(rows))
            if row["selected"] == "1":
                selected.append(row)
            elif len(rows) > 1:
                duplicates.append(row)

    selected_path = interim_dir / "annual_us_10k_selected_filings.csv"
    duplicates_path = interim_dir / "annual_us_10k_duplicate_candidates.csv"
    write_dict_rows(selected_path, selected)
    write_dict_rows(duplicates_path, duplicates)
    return {
        "selected_path": str(selected_path),
        "duplicates_path": str(duplicates_path),
        "candidate_rows": len(candidates),
        "selected_rows": len(selected),
        "duplicate_candidate_rows": len(duplicates),
        "duplicate_groups": sum(1 for rows in grouped.values() if len(rows) > 1),
    }


def extract_selected_financial_facts(
    raw_dir: Path,
    interim_dir: Path,
    *,
    selected_filings_path: Path | None = None,
) -> dict:
    """Extract selected consolidated annual facts for the selected annual filings."""
    interim_dir.mkdir(parents=True, exist_ok=True)
    selected_filings_path = selected_filings_path or interim_dir / "annual_us_10k_selected_filings.csv"
    selected = read_selected_filings(selected_filings_path)
    selected_adsh = set(selected)
    rows: list[dict[str, str]] = []
    candidates_by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)

    for zip_path in discover_quarter_zips(raw_dir):
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open("num.txt") as handle:
                reader = csv.DictReader((line.decode("latin1") for line in handle), delimiter="\t")
                for row in reader:
                    adsh = row.get("adsh", "")
                    if adsh not in selected_adsh:
                        continue
                    if row.get("segments") or row.get("coreg"):
                        continue
                    metric = TAG_TO_CANONICAL.get(row.get("tag", ""))
                    if not metric:
                        continue
                    if not unit_is_expected(metric, row.get("uom", "")):
                        continue
                    if not qtrs_is_expected(metric, row.get("qtrs", "")):
                        continue
                    filing = selected[adsh]
                    fact = {
                        "adsh": adsh,
                        "cik": filing["cik"],
                        "name": filing["name"],
                        "sic": filing["sic"],
                        "fy": filing["fy"],
                        "form": filing["form"],
                        "filed": filing["filed"],
                        "accepted": filing["accepted"],
                        "period": filing["period"],
                        "canonical_metric": metric,
                        "tag": row["tag"],
                        "version": row["version"],
                        "ddate": row["ddate"],
                        "qtrs": row["qtrs"],
                        "uom": row["uom"],
                        "value": row["value"],
                        "source_zip": filing["source_zip"],
                    }
                    candidates_by_key[(adsh, metric)].append(fact)

    for key, candidates in candidates_by_key.items():
        ranked = sorted(candidates, key=fact_selection_key, reverse=True)
        for rank, row in enumerate(ranked, start=1):
            row = dict(row)
            row["fact_selection_rank"] = str(rank)
            row["fact_selected"] = "1" if rank == 1 else "0"
            row["fact_candidate_count"] = str(len(ranked))
            rows.append(row)

    facts_path = interim_dir / "annual_us_10k_financial_facts.csv"
    write_dict_rows(facts_path, rows)
    return {
        "facts_path": str(facts_path),
        "fact_rows": len(rows),
        "selected_fact_rows": sum(1 for row in rows if row["fact_selected"] == "1"),
        "metric_count": len(CANONICAL_TAGS),
        "selected_filing_count": len(selected),
    }


def build_annual_panel(
    interim_dir: Path,
    processed_dir: Path,
    output_dir: Path,
    *,
    facts_path: Path | None = None,
) -> dict:
    """Build one row per CIK/fiscal year with financial features and target."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    facts_path = facts_path or interim_dir / "annual_us_10k_financial_facts.csv"
    rows_by_key: dict[tuple[str, str], dict[str, str]] = {}
    selected_fact_candidates = 0
    with facts_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for fact in reader:
            if fact.get("fact_selected") != "1":
                continue
            selected_fact_candidates += 1
            key = (fact["cik"], fact["fy"])
            row = rows_by_key.setdefault(key, base_panel_row(fact))
            metric = fact["canonical_metric"]
            row[metric] = normalize_fact_value(metric, fact["value"])
            row[f"{metric}_tag"] = fact["tag"]
            row[f"{metric}_adsh"] = fact["adsh"]

    panel_rows = sorted(rows_by_key.values(), key=lambda row: (int(row["cik"]), int(row["fiscal_year"])))
    add_derived_features(panel_rows)
    add_peer_and_target_columns(panel_rows)
    panel_path = processed_dir / "annual_us_company_panel.csv"
    model_ready_path = processed_dir / "annual_us_model_ready_base.csv"
    data_dictionary_path = processed_dir / "data_dictionary.csv"
    validation_path = output_dir / "annual_panel_validation_report.json"
    write_panel(panel_path, panel_rows)
    model_ready_rows = model_ready_filter(panel_rows)
    write_panel(model_ready_path, model_ready_rows)
    write_data_dictionary(data_dictionary_path)
    validation = validate_panel(panel_rows)
    validation["model_ready_base_rows"] = len(model_ready_rows)
    validation["model_ready_base_year_counts"] = dict(sorted(Counter(row["fiscal_year"] for row in model_ready_rows).items()))
    validation_path.write_text(json.dumps(validation, indent=2, sort_keys=True))
    return {
        "panel_path": str(panel_path),
        "model_ready_base_path": str(model_ready_path),
        "data_dictionary_path": str(data_dictionary_path),
        "validation_path": str(validation_path),
        "rows": len(panel_rows),
        "model_ready_base_rows": len(model_ready_rows),
        "selected_fact_rows_read": selected_fact_candidates,
        "validation": validation,
    }


def inventory_zip(path: Path) -> ZipInventory:
    match = QUARTER_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected quarter ZIP name: {path.name}")
    members: set[str] = set()
    row_counts = {member: 0 for member in REQUIRED_MEMBERS}
    validation_status = "ok"
    try:
        with zipfile.ZipFile(path) as zf:
            members = {Path(name).name for name in zf.namelist() if not name.endswith("/")}
            corrupt_member = zf.testzip()
            if corrupt_member:
                validation_status = f"corrupt:{corrupt_member}"
            for member in REQUIRED_MEMBERS:
                if member in members:
                    row_counts[member] = count_data_rows(zf, member)
    except zipfile.BadZipFile:
        validation_status = "bad_zip"
    missing = [member for member in REQUIRED_MEMBERS if member not in members]
    if missing and validation_status == "ok":
        validation_status = "missing:" + ",".join(missing)
    return ZipInventory(
        filename=path.name,
        year=int(match.group("year")),
        quarter=int(match.group("quarter")),
        size_bytes=path.stat().st_size,
        sha256=sha256_file(path),
        sub_rows=row_counts["sub.txt"],
        num_rows=row_counts["num.txt"],
        tag_rows=row_counts["tag.txt"],
        pre_rows=row_counts["pre.txt"],
        has_sub="sub.txt" in members,
        has_num="num.txt" in members,
        has_tag="tag.txt" in members,
        has_pre="pre.txt" in members,
        validation_status=validation_status,
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_data_rows(zf: zipfile.ZipFile, member: str) -> int:
    with zf.open(member) as handle:
        next(handle, None)
        return sum(1 for _ in handle)


def write_manifest(path: Path, inventories: Iterable[ZipInventory]) -> None:
    rows = [inventory.__dict__ for inventory in inventories]
    with path.open("w", newline="") as handle:
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_coverage_report(raw_dir: Path, inventories: list[ZipInventory]) -> dict:
    files = [inventory.filename for inventory in inventories]
    expected = expected_quarter_names()
    missing = [name for name in expected if name not in files]
    extra = [name for name in files if name not in expected]
    totals = Counter()
    by_year: dict[str, Counter] = defaultdict(Counter)
    form_counts = Counter()
    sic2_ciks: dict[str, set[str]] = defaultdict(set)
    sic3_ciks: dict[str, set[str]] = defaultdict(set)
    annual_company_years: set[tuple[str, str]] = set()
    annual_ciks: set[str] = set()
    all_ciks: set[str] = set()

    for inventory in inventories:
        zip_path = raw_dir / inventory.filename
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open("sub.txt") as handle:
                reader = csv.DictReader((line.decode("latin1") for line in handle), delimiter="\t")
                for row in reader:
                    year = str(inventory.year)
                    cik = row.get("cik", "")
                    if cik:
                        all_ciks.add(cik)
                    form = row.get("form", "")
                    form_counts[form] += 1
                    totals["submissions"] += 1
                    by_year[year]["submissions"] += 1
                    if is_us_annual_row(row):
                        fy = row.get("fy", "")
                        sic = (row.get("sic") or "").zfill(4)
                        annual_company_years.add((cik, fy))
                        annual_ciks.add(cik)
                        totals["us_annual_10k_rows"] += 1
                        by_year[year]["us_annual_10k_rows"] += 1
                        if sic.strip("0"):
                            sic2_ciks[sic[:2]].add(cik)
                            sic3_ciks[sic[:3]].add(cik)

    totals["zip_count"] = len(inventories)
    totals["unique_ciks_all_submissions"] = len(all_ciks)
    totals["unique_ciks_us_annual_10k"] = len(annual_ciks)
    totals["unique_us_annual_cik_fy_pairs"] = len(annual_company_years)
    return {
        "quarter_zip_count": len(inventories),
        "expected_quarter_zip_count": len(expected),
        "missing_quarters": missing,
        "extra_quarters": extra,
        "invalid_zip_count": sum(1 for item in inventories if item.validation_status != "ok"),
        "totals": dict(totals),
        "by_year": {year: dict(counter) for year, counter in sorted(by_year.items())},
        "top_forms": form_counts.most_common(20),
        "sic2_group_count": len(sic2_ciks),
        "sic2_groups_with_5plus_companies": sum(1 for ciks in sic2_ciks.values() if len(ciks) >= 5),
        "sic3_group_count": len(sic3_ciks),
        "sic3_groups_with_5plus_companies": sum(1 for ciks in sic3_ciks.values() if len(ciks) >= 5),
    }


def is_us_annual_row(row: dict[str, str]) -> bool:
    return (
        row.get("form", "") in {"10-K", "10-K/A"}
        and row.get("fp") == "FY"
        and row.get("countryba") == "US"
        and bool(row.get("cik"))
        and bool(row.get("sic"))
        and bool(row.get("fy"))
    )


def read_selected_filings(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as handle:
        return {row["adsh"]: row for row in csv.DictReader(handle)}


def unit_is_expected(metric: str, unit: str) -> bool:
    if metric in {"basic_shares", "diluted_shares"}:
        return unit == "shares"
    if metric in {"basic_eps", "diluted_eps"}:
        return unit in {"USD/shares", "USD / shares"}
    return unit == "USD"


def qtrs_is_expected(metric: str, qtrs: str) -> bool:
    if metric in STOCK_METRICS:
        return qtrs == "0"
    return qtrs == "4"


def fact_selection_key(row: dict[str, str]) -> tuple[int, int, int, str]:
    filing_period = safe_int(row.get("period")) or 0
    data_date = safe_int(row.get("ddate")) or 0
    tag_priority = canonical_tag_priority(row["canonical_metric"], row["tag"])
    return (data_date == filing_period, data_date, -tag_priority, row["tag"])


def canonical_tag_priority(metric: str, tag: str) -> int:
    tags = CANONICAL_TAGS[metric]
    return tags.index(tag) if tag in tags else 999


def base_panel_row(fact: dict[str, str]) -> dict[str, str]:
    sic = (fact.get("sic") or "").zfill(4)
    return {
        "cik": fact["cik"],
        "company_name": fact["name"],
        "sic": sic,
        "sic_2": sic[:2],
        "sic_3": sic[:3],
        "fiscal_year": fact["fy"],
        "form": fact["form"],
        "accession_number": fact["adsh"],
        "period_end": fact["period"],
        "filing_date": fact["filed"],
        "accepted_datetime": fact["accepted"],
        "source_zip": fact["source_zip"],
    }


def normalize_fact_value(metric: str, value: str) -> str:
    number = to_float(value)
    if number is None:
        return ""
    if metric == "capital_expenditures":
        number = abs(number)
    return str(number)


def add_derived_features(rows: list[dict[str, str]]) -> None:
    previous_by_cik: dict[str, dict[str, str]] = {}
    for row in rows:
        revenue = get_float(row, "revenue")
        assets = get_float(row, "assets")
        gross_profit = get_float(row, "gross_profit")
        cost_of_revenue = get_float(row, "cost_of_revenue")
        if gross_profit is None and revenue is not None and cost_of_revenue is not None:
            gross_profit = revenue - cost_of_revenue
            row["gross_profit"] = str(gross_profit)
            row["gross_profit_constructed"] = "1"
        else:
            row["gross_profit_constructed"] = "0"
        short_debt = get_float(row, "short_term_debt") or 0.0
        long_debt = get_float(row, "long_term_debt") or 0.0
        total_debt = short_debt + long_debt if "short_term_debt" in row or "long_term_debt" in row else None
        if total_debt is not None:
            row["total_debt"] = str(total_debt)
        operating_cash_flow = get_float(row, "operating_cash_flow")
        capex = get_float(row, "capital_expenditures")
        if operating_cash_flow is not None and capex is not None:
            row["free_cash_flow"] = str(operating_cash_flow - capex)
        cash = get_float(row, "cash_and_equivalents")
        if total_debt is not None and cash is not None:
            row["net_debt"] = str(total_debt - cash)

        derived = {
            "log_revenue": safe_log(revenue),
            "log_assets": safe_log(assets),
            "gross_margin": safe_div(gross_profit, revenue),
            "operating_margin": safe_div(get_float(row, "operating_income"), revenue),
            "net_margin": safe_div(get_float(row, "net_income"), revenue),
            "free_cash_flow_margin": safe_div(get_float(row, "free_cash_flow"), revenue),
            "capex_intensity": safe_div(capex, revenue),
            "rd_intensity": safe_div(get_float(row, "rd_expense"), revenue),
            "sga_intensity": safe_div(get_float(row, "sga_expense"), revenue),
            "sbc_intensity": safe_div(get_float(row, "share_based_compensation"), revenue),
            "current_ratio": safe_div(get_float(row, "current_assets"), get_float(row, "current_liabilities")),
            "cash_to_assets": safe_div(cash, assets),
            "liabilities_to_assets": safe_div(get_float(row, "liabilities"), assets),
            "equity_to_assets": safe_div(get_float(row, "stockholders_equity"), assets),
            "debt_to_assets": safe_div(total_debt, assets),
            "debt_to_equity": safe_div(total_debt, get_float(row, "stockholders_equity")),
            "net_debt_to_assets": safe_div(get_float(row, "net_debt"), assets),
            "operating_cash_flow_to_assets": safe_div(operating_cash_flow, assets),
            "free_cash_flow_to_assets": safe_div(get_float(row, "free_cash_flow"), assets),
            "asset_turnover": safe_div(revenue, assets),
        }
        previous = previous_by_cik.get(row["cik"])
        if previous:
            previous_revenue = get_float(previous, "revenue")
            previous_assets = get_float(previous, "assets")
            previous_diluted_shares = get_float(previous, "diluted_shares")
            derived["revenue_growth_t"] = safe_growth(revenue, previous_revenue)
            derived["asset_growth"] = safe_growth(assets, previous_assets)
            derived["diluted_share_growth"] = safe_growth(get_float(row, "diluted_shares"), previous_diluted_shares)
        for key, value in derived.items():
            row[key] = "" if value is None else str(value)
        row["financial_feature_count"] = str(sum(1 for metric in CANONICAL_TAGS if row.get(metric) not in {"", None}))
        previous_by_cik[row["cik"]] = row


def add_peer_and_target_columns(rows: list[dict[str, str]]) -> None:
    by_year_sic3: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    by_year_sic2: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    by_cik_year = {(row["cik"], row["fiscal_year"]): row for row in rows}
    for row in rows:
        by_year_sic3[(row["fiscal_year"], row["sic_3"])].append(row)
        by_year_sic2[(row["fiscal_year"], row["sic_2"])].append(row)
    for row in rows:
        group = by_year_sic3[(row["fiscal_year"], row["sic_3"])]
        row["peer_group_level"] = "sic_3"
        if len(group) < 5:
            group = by_year_sic2[(row["fiscal_year"], row["sic_2"])]
            row["peer_group_level"] = "sic_2"
        row["peer_group_size"] = str(len(group))
        row["peer_median_revenue_growth_t"] = value_or_blank(median([get_float(peer, "revenue_growth_t") for peer in group if peer["cik"] != row["cik"]]))
        row["company_minus_peer_revenue_growth_t"] = value_or_blank(safe_sub(get_float(row, "revenue_growth_t"), get_float(row, "peer_median_revenue_growth_t")))

    for row in rows:
        next_year = str(int(row["fiscal_year"]) + 1)
        next_row = by_cik_year.get((row["cik"], next_year))
        next_growth = get_float(next_row, "revenue_growth_t") if next_row else None
        row["revenue_growth_t_plus_1"] = value_or_blank(next_growth)
        group_level = row["peer_group_level"]
        key = (next_year, row["sic_3"] if group_level == "sic_3" else row["sic_2"])
        group = by_year_sic3[key] if group_level == "sic_3" else by_year_sic2[key]
        next_peer_median = median([get_float(peer, "revenue_growth_t") for peer in group if peer["cik"] != row["cik"]])
        row["peer_median_revenue_growth_t_plus_1"] = value_or_blank(next_peer_median)
        row["target_peer_relative_next_year_revenue_growth"] = value_or_blank(safe_sub(next_growth, next_peer_median))


def write_panel(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = panel_fieldnames(rows)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def panel_fieldnames(rows: list[dict[str, str]]) -> list[str]:
    preferred = [
        "cik", "company_name", "sic", "sic_2", "sic_3", "fiscal_year", "form",
        "accession_number", "period_end", "filing_date", "accepted_datetime", "source_zip",
    ]
    financial = list(CANONICAL_TAGS) + ["gross_profit_constructed", "total_debt", "net_debt", "free_cash_flow"]
    derived = [
        "log_revenue", "log_assets", "revenue_growth_t", "asset_growth", "diluted_share_growth",
        "gross_margin", "operating_margin", "net_margin", "free_cash_flow_margin",
        "capex_intensity", "rd_intensity", "sga_intensity", "sbc_intensity",
        "current_ratio", "cash_to_assets", "liabilities_to_assets", "equity_to_assets",
        "debt_to_assets", "debt_to_equity", "net_debt_to_assets",
        "operating_cash_flow_to_assets", "free_cash_flow_to_assets", "asset_turnover",
        "peer_group_level", "peer_group_size", "peer_median_revenue_growth_t",
        "company_minus_peer_revenue_growth_t", "revenue_growth_t_plus_1",
        "peer_median_revenue_growth_t_plus_1", "target_peer_relative_next_year_revenue_growth",
        "financial_feature_count",
    ]
    source_cols = [f"{metric}_tag" for metric in CANONICAL_TAGS] + [f"{metric}_adsh" for metric in CANONICAL_TAGS]
    all_keys = {key for row in rows for key in row}
    ordered = preferred + financial + derived + source_cols
    return ordered + sorted(all_keys - set(ordered))


def write_data_dictionary(path: Path) -> None:
    descriptions = {
        "cik": "SEC Central Index Key; permanent company identifier.",
        "fiscal_year": "Company fiscal year from SEC sub.txt.",
        "revenue": "Selected consolidated annual revenue XBRL fact.",
        "revenue_growth_t": "Current annual revenue growth versus prior fiscal year for same CIK.",
        "target_peer_relative_next_year_revenue_growth": "Next-year company revenue growth minus next-year peer median revenue growth.",
        "peer_group_level": "SIC grouping used for peer comparison; SIC3 with fallback to SIC2.",
    }
    fieldnames = ["column", "description"]
    rows = [{"column": column, "description": descriptions.get(column, "")} for column in panel_fieldnames([{}])]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_panel(rows: list[dict[str, str]]) -> dict:
    key_counts = Counter((row["cik"], row["fiscal_year"]) for row in rows)
    duplicate_keys = [key for key, count in key_counts.items() if count > 1]
    by_year = Counter(row["fiscal_year"] for row in rows)
    target_rows = sum(1 for row in rows if row.get("target_peer_relative_next_year_revenue_growth"))
    revenue_rows = sum(1 for row in rows if row.get("revenue"))
    peer_rows = sum(1 for row in rows if safe_int(row.get("peer_group_size")) and int(row["peer_group_size"]) >= 5)
    return {
        "rows": len(rows),
        "duplicate_cik_fiscal_year_keys": len(duplicate_keys),
        "unique_ciks": len({row["cik"] for row in rows}),
        "year_counts": dict(sorted(by_year.items())),
        "rows_with_revenue": revenue_rows,
        "rows_with_target": target_rows,
        "rows_with_peer_group_size_5plus": peer_rows,
    }


def model_ready_filter(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Base supervised-learning file before macro variables are merged.

    Excludes 2024 and 2025 feature years because FY2025 targets are incomplete
    without 2026 Q1 filings. Requires a populated target, revenue, SIC peer group,
    and at least five companies in the peer group.
    """
    output = []
    for row in rows:
        fiscal_year = safe_int(row.get("fiscal_year"))
        peer_group_size = safe_int(row.get("peer_group_size"))
        if fiscal_year is None or fiscal_year < 2011 or fiscal_year > 2023:
            continue
        if not row.get("revenue") or not row.get("target_peer_relative_next_year_revenue_growth"):
            continue
        if peer_group_size is None or peer_group_size < 5:
            continue
        output.append(row)
    return output


def get_float(row: dict[str, str] | None, key: str) -> float | None:
    if not row:
        return None
    return to_float(row.get(key))


def to_float(value: str | None) -> float | None:
    if value in {None, ""}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def safe_div(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in {None, 0}:
        return None
    return numerator / denominator


def safe_growth(current: float | None, previous: float | None) -> float | None:
    if current is None or previous is None or previous <= 0:
        return None
    return (current - previous) / previous


def safe_sub(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def safe_log(value: float | None) -> float | None:
    if value is None or value <= 0:
        return None
    import math

    return math.log(value)


def median(values: list[float | None]) -> float | None:
    clean = sorted(value for value in values if value is not None)
    if not clean:
        return None
    middle = len(clean) // 2
    if len(clean) % 2:
        return clean[middle]
    return (clean[middle - 1] + clean[middle]) / 2


def value_or_blank(value: float | None) -> str:
    return "" if value is None else str(value)


def filing_selection_key(row: dict[str, str]) -> tuple[str, str, int, str]:
    accepted = row.get("accepted") or ""
    filed = row.get("filed") or ""
    is_amendment = 1 if row.get("form") == "10-K/A" else 0
    adsh = row.get("adsh") or ""
    return (accepted, filed, is_amendment, adsh)


def safe_int(value: str | None) -> int | None:
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def write_dict_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
