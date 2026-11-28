import os
import re
import csv as csv_module
from datetime import datetime, date, timedelta
from typing import Dict, List, Tuple, Set, Optional, Iterator
from collections import defaultdict
import calendar
import logging

logger = logging.getLogger(__name__)

CSV_EXTENSIONS = ('.csv', '.xlsx', '.xls')

# Cache parsed CSV/Excel date ranges keyed by (path, mtime, size) so repeated
# page loads don't re-read every export file.
_range_cache: Dict[Tuple[str, float, int], Optional[Tuple[date, date]]] = {}


def extract_date_from_filename(filename: str) -> Tuple[int, int]:
    """
    Extract year and month from a statement filename.
    Returns (year, month) or (None, None) if no date found.
    """
    # Remove file extension
    name = os.path.splitext(filename)[0].lower()

    # Common patterns for statement filenames
    patterns = [
        r'(\w+)\s+(\d{4})\s+e?-?statement',  # "May 2025 e-statement"
        r'(\w+)\s+(\d{4})\s+e?-?statement\s*',  # "May 2025 e-Statement "
        r'(\w+)\s+(\d{4})_e?statement',  # "APR 2022_eStatement"
        r'(\w+)\s+(\d{4})',  # "May 2025"
    ]

    for pattern in patterns:
        match = re.search(pattern, name)
        if match:
            month_str = match.group(1)
            year = int(match.group(2))

            # Convert month name to number
            month_map = {
                'jan': 1, 'january': 1,
                'feb': 2, 'february': 2,
                'mar': 3, 'march': 3,
                'apr': 4, 'april': 4,
                'may': 5,
                'jun': 6, 'june': 6,
                'jul': 7, 'july': 7,
                'aug': 8, 'august': 8,
                'sep': 9, 'september': 9,
                'oct': 10, 'october': 10,
                'nov': 11, 'november': 11,
                'dec': 12, 'december': 12
            }

            month = month_map.get(month_str[:3].lower())
            if month:
                return year, month

    return None, None


# --------------------------------------------------------------------------
# CSV / Excel date-range extraction
# --------------------------------------------------------------------------

def _parse_date_value(value) -> Optional[date]:
    """Coerce a cell value into a date, trying the formats banks export."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value

    text = str(value).strip().strip('"')
    if not text:
        return None

    for fmt in ('%Y-%m-%d', '%m/%d/%Y', '%d/%m/%Y', '%Y/%m/%d',
                '%m-%d-%Y', '%d-%b-%Y', '%b %d, %Y', '%d %b %Y'):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _iter_file_rows(path: str) -> Iterator[List]:
    """Yield rows (as lists of cell values) from a CSV or Excel export."""
    ext = os.path.splitext(path)[1].lower()

    if ext == '.csv':
        # utf-8-sig strips the BOM Scotiabank puts on the header row
        with open(path, 'r', encoding='utf-8-sig', newline='') as fh:
            for row in csv_module.reader(fh):
                yield row
        return

    try:
        from openpyxl import load_workbook
    except ImportError:
        logger.warning("openpyxl not installed; skipping %s", path)
        return

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        for row in sheet.iter_rows(values_only=True):
            yield list(row)
    finally:
        workbook.close()


def _range_from_filter_text(text: str) -> Tuple[Optional[date], Optional[date]]:
    """Pull 'From date=YYYY-MM-DD ... To date=YYYY-MM-DD' out of a Filter cell."""
    if not text:
        return None, None
    match = re.search(
        r'From date=(\d{4}-\d{2}-\d{2})(?:.*?To date=(\d{4}-\d{2}-\d{2}))?',
        str(text)
    )
    if not match:
        return None, None
    start = _parse_date_value(match.group(1))
    end = _parse_date_value(match.group(2)) if match.group(2) else None
    return start, end


def _range_from_filename(filename: str) -> Optional[date]:
    """
    Scotiabank exports end with the export date as _MMDDYY, e.g.
    "Ultimate_Package_1181_050226.csv" -> 2026-05-02. Used as a last-resort
    end date when the file itself can't be parsed.
    """
    name = os.path.splitext(filename)[0]
    match = re.search(r'_(\d{2})(\d{2})(\d{2})$', name)
    if not match:
        return None
    month, day, year = (int(g) for g in match.groups())
    try:
        return date(2000 + year, month, day)
    except ValueError:
        return None


def extract_date_range_from_export(path: str) -> Optional[Tuple[date, date]]:
    """
    Determine the (start, end) date range an exported CSV/Excel file covers.

    Prefers the explicit "Filter" column the bank writes on the first data row;
    otherwise falls back to the min/max of the Date column, then to the export
    date encoded in the filename.
    """
    try:
        stat = os.stat(path)
        cache_key = (path, stat.st_mtime, stat.st_size)
    except OSError:
        return None

    if cache_key in _range_cache:
        return _range_cache[cache_key]

    start: Optional[date] = None
    end: Optional[date] = None
    dates: List[date] = []

    try:
        rows = _iter_file_rows(path)
        header = next(rows, None)
        if header is None:
            _range_cache[cache_key] = None
            return None

        columns = [str(c).strip().lstrip('﻿').lower() if c is not None else ''
                   for c in header]
        filter_idx = columns.index('filter') if 'filter' in columns else None
        date_idx = columns.index('date') if 'date' in columns else None

        if date_idx is None:
            # Some exports drop the header; fall back to scanning every cell.
            date_idx = None

        for row in rows:
            if filter_idx is not None and start is None and filter_idx < len(row):
                f_start, f_end = _range_from_filter_text(row[filter_idx])
                if f_start:
                    start, end = f_start, f_end

            if date_idx is not None and date_idx < len(row):
                parsed = _parse_date_value(row[date_idx])
                if parsed:
                    dates.append(parsed)
            elif date_idx is None:
                for cell in row:
                    parsed = _parse_date_value(cell)
                    if parsed:
                        dates.append(parsed)
                        break
    except Exception as e:
        logger.warning("Could not read date range from %s: %s", path, e)

    if dates:
        if start is None:
            start = min(dates)
        if end is None:
            end = max(dates)

    if end is None:
        end = _range_from_filename(os.path.basename(path))
    if start is None:
        start = end

    result = (start, end) if start and end and start <= end else None
    _range_cache[cache_key] = result
    return result


# --------------------------------------------------------------------------
# Directory traversal
# --------------------------------------------------------------------------

def _iter_accounts(statements_dir: str) -> Iterator[Tuple[str, str, str]]:
    """
    Yield (account_type, account_name, account_path) for every account folder,
    handling both the bank-scoped layout
    (bank_statements/[bank]/[type]/[account]/) and the older
    (bank_statements/[type]/[account]/) layout.
    """
    if not os.path.isdir(statements_dir):
        return

    account_type_names = {'credit', 'chequing', 'checking', 'savings'}

    has_bank_folders = False
    for item in os.listdir(statements_dir):
        item_path = os.path.join(statements_dir, item)
        if os.path.isdir(item_path):
            if any(sub.lower() in account_type_names for sub in os.listdir(item_path)):
                has_bank_folders = True
                break

    if has_bank_folders:
        roots = [os.path.join(statements_dir, bank)
                 for bank in os.listdir(statements_dir)
                 if os.path.isdir(os.path.join(statements_dir, bank))]
    else:
        roots = [statements_dir]

    for root in roots:
        for account_type in os.listdir(root):
            account_type_path = os.path.join(root, account_type)
            if not os.path.isdir(account_type_path):
                continue
            for account_name in os.listdir(account_type_path):
                account_path = os.path.join(account_type_path, account_name)
                if not os.path.isdir(account_path):
                    continue
                yield account_type, account_name, account_path


def find_account_dir(statements_dir: str, account_type: str, account_name: str) -> Optional[str]:
    """Path of an existing account folder, matched by its type and name exactly
    as the coverage grid shows them. None if no such folder exists."""
    for a_type, a_name, a_path in _iter_accounts(statements_dir):
        if a_type == account_type and a_name == account_name:
            return a_path
    return None


# Scotiabank export names end in _<last4>_<MMDDYY>, e.g. Ultimate_Package_1181_103026.csv
_EXPORT_LAST4_RE = re.compile(r'_(\d{4})_\d{6}$')


def export_last4(filename: str) -> Optional[str]:
    """Last 4 account digits from a bank export's filename, if it has them."""
    match = _EXPORT_LAST4_RE.search(os.path.splitext(filename)[0])
    return match.group(1) if match else None


def _scan_account(account_path: str) -> Tuple[Set[Tuple[int, int]], List[Tuple[date, date]], int]:
    """Return (pdf months, csv date ranges, csv file count) for one account folder."""
    pdf_months: Set[Tuple[int, int]] = set()
    csv_ranges: List[Tuple[date, date]] = []
    csv_count = 0

    for filename in os.listdir(account_path):
        lower = filename.lower()
        if lower.endswith('.pdf'):
            year, month = extract_date_from_filename(filename)
            if year and month:
                pdf_months.add((year, month))
        elif lower.endswith(CSV_EXTENSIONS):
            csv_count += 1
            date_range = extract_date_range_from_export(os.path.join(account_path, filename))
            if date_range:
                csv_ranges.append(date_range)

    return pdf_months, csv_ranges, csv_count


# --------------------------------------------------------------------------
# Coverage building
# --------------------------------------------------------------------------

def _month_bounds(year: int, month: int, today: date) -> Tuple[date, date]:
    """First and last *expected* day of a month, truncated at today."""
    first = date(year, month, 1)
    last = date(year, month, calendar.monthrange(year, month)[1])
    return first, min(last, today)


def _build_month_cell(year: int, month: int, pdf_months: Set[Tuple[int, int]],
                      csv_ranges: List[Tuple[date, date]], today: date) -> Dict:
    """Compute a single square: how much of this month has data behind it."""
    first, last = _month_bounds(year, month, today)
    total_days = (last - first).days + 1

    has_pdf = (year, month) in pdf_months
    covered_days: Set[int] = set()

    if has_pdf:
        covered_days.update(range(total_days))

    has_csv = False
    for start, end in csv_ranges:
        overlap_start = max(start, first)
        overlap_end = min(end, last)
        if overlap_start > overlap_end:
            continue
        has_csv = True
        covered_days.update(range((overlap_start - first).days,
                                  (overlap_end - first).days + 1))

    covered = len(covered_days)
    fraction = covered / total_days if total_days > 0 else 0.0
    is_full = fraction >= 0.999

    month_label = f"{calendar.month_name[month]} {year}"
    if is_full:
        detail = "Full month" if not has_pdf else "Statement PDF"
        if has_pdf and has_csv:
            detail = "Statement PDF + CSV"
        elif has_csv:
            detail = "CSV export"
        status = f"Covered ({detail})"
    elif covered > 0:
        status = f"Partial - {covered} of {total_days} days from CSV export"
    else:
        status = "Missing"

    is_current = (year, month) == (today.year, today.month)
    if is_current:
        status += f" (month to date, through {today.strftime('%b %d')})"

    return {
        'fraction': round(fraction, 4),
        'percent': round(fraction * 100),
        'covered_days': covered,
        'total_days': total_days,
        'has_pdf': has_pdf,
        'has_csv': has_csv,
        'covered': is_full,
        'partial': (not is_full) and covered > 0,
        'missing': covered == 0,
        'is_current': is_current,
        'title': f"{month_label} - {status}",
    }


def _missing_range(pdf_months: Set[Tuple[int, int]],
                   csv_ranges: List[Tuple[date, date]],
                   today: date) -> Dict:
    """
    The range to download next for an account: from the last day with data
    through yesterday (the last complete day). The last day is included again
    because it may have been downloaded before all its transactions posted;
    the duplicate check drops whatever repeats. A PDF statement counts as
    covering its whole month.
    """
    ends = [date(y, m, calendar.monthrange(y, m)[1]) for y, m in pdf_months]
    ends += [end for _start, end in csv_ranges]
    latest = max(ends) if ends else None
    yesterday = today - timedelta(days=1)

    if latest is None:
        return {'latest': None, 'from': None, 'to': None, 'days': 0, 'label': 'No data yet'}

    if latest >= yesterday:
        return {'latest': latest.isoformat(), 'from': None, 'to': None, 'days': 0,
                'label': f"Up to date through {latest.strftime('%b %d, %Y')}"}

    start = latest
    days = (yesterday - start).days + 1
    same_year = start.year == yesterday.year
    start_fmt = '%b %d' if same_year else '%b %d, %Y'
    label = (f"Download {start.strftime(start_fmt)} – {yesterday.strftime('%b %d, %Y')}"
             f" ({days} day{'s' if days != 1 else ''})")
    return {'latest': latest.isoformat(), 'from': start.isoformat(),
            'to': yesterday.isoformat(), 'days': days, 'label': label}


def get_simple_coverage(statements_dir: str) -> Dict[str, Dict]:
    """
    Get coverage information for each account (variant) under each account type.

    Coverage runs from the earliest piece of data found through today. Each
    month is a fraction rather than a yes/no: a PDF statement covers its whole
    month, while CSV/Excel exports cover only the exact days in their date
    range, so months can be partially filled. The current month is measured
    against the days elapsed so far, not the whole month.
    """
    coverage: Dict[str, Dict] = {}

    if not os.path.exists(statements_dir):
        return coverage

    today = date.today()

    # Pass 1: scan every account once, and find the global earliest data point.
    scanned: List[Tuple[str, str, Set[Tuple[int, int]], List[Tuple[date, date]], int]] = []
    earliest: Optional[Tuple[int, int]] = None

    for account_type, account_name, account_path in _iter_accounts(statements_dir):
        pdf_months, csv_ranges, csv_count = _scan_account(account_path)
        scanned.append((account_type, account_name, pdf_months, csv_ranges, csv_count))

        for year, month in pdf_months:
            if earliest is None or (year, month) < earliest:
                earliest = (year, month)
        for start, _end in csv_ranges:
            if earliest is None or (start.year, start.month) < earliest:
                earliest = (start.year, start.month)

    if earliest is None:
        return coverage

    # Months run from the earliest data through the current (in-progress) month.
    end_month = (today.year, today.month)
    expected_months: List[Tuple[int, int]] = []
    cursor = earliest
    while cursor <= end_month:
        expected_months.append(cursor)
        year, month = cursor
        cursor = (year + 1, 1) if month == 12 else (year, month + 1)

    # Pass 2: build the per-month squares for each account.
    for account_type, account_name, pdf_months, csv_ranges, csv_count in scanned:
        monthly_coverage: Dict[int, Dict[int, Dict]] = {}
        for year, month in expected_months:
            monthly_coverage.setdefault(year, {})[month] = _build_month_cell(
                year, month, pdf_months, csv_ranges, today
            )

        coverage.setdefault(account_type, {})[account_name] = {
            'monthly_coverage': monthly_coverage,
            'total_statements': len(pdf_months),
            'total_csv_files': csv_count,
            'csv_ranges': [(s.isoformat(), e.isoformat()) for s, e in csv_ranges],
            'date_range': (earliest, end_month),
            'missing': _missing_range(pdf_months, csv_ranges, today),
        }

    return coverage


def get_coverage_summary(coverage: Dict) -> Dict:
    total_statements = 0
    total_csv_files = 0
    total_months = 0
    covered_months = 0
    partial_months = 0
    fractional_months = 0.0
    account_types = len(coverage)
    account_variants = 0

    for account_type, accounts in coverage.items():
        for account_name, account_data in accounts.items():
            account_variants += 1
            total_statements += account_data.get('total_statements', 0)
            total_csv_files += account_data.get('total_csv_files', 0)
            monthly_coverage = account_data.get('monthly_coverage', {})
            for year, months in monthly_coverage.items():
                for month, cell in months.items():
                    total_months += 1
                    fractional_months += cell.get('fraction', 0.0)
                    if cell.get('covered'):
                        covered_months += 1
                    elif cell.get('partial'):
                        partial_months += 1

    coverage_percentage = (fractional_months / total_months * 100) if total_months > 0 else 0
    return {
        'total_statements': total_statements,
        'total_csv_files': total_csv_files,
        'total_files': total_statements + total_csv_files,
        'account_types': account_types,
        'account_variants': account_variants,
        'total_months': total_months,
        'covered_months': covered_months,
        'partial_months': partial_months,
        'coverage_percentage': round(coverage_percentage, 1)
    }


def format_date_range(date_tuple: Tuple[int, int]) -> str:
    """Format a (year, month) tuple as a readable string."""
    year, month = date_tuple
    month_name = calendar.month_name[month]
    return f"{month_name} {year}"
