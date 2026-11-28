"""
Download Scotiabank transaction CSVs for every account, covering the gap from
the last date already on disk up to yesterday, straight into the matching
bank_statements/scotiabank/<Type>/<Account>/ folder.

You log in yourself in the browser window the script opens (password + 2FA);
the script never sees or stores your credentials. The browser profile is kept
in cached_data/.scotia_browser_profile so later runs often skip the login.

Usage (from the project root, with .venv_finance active):
    python scripts/fetch_scotiabank.py --dry-run   # show what would be fetched
    python scripts/fetch_scotiabank.py             # open browser and download

    python scripts/fetch_scotiabank.py --record    # record clicks in Brave

One-time setup:
    python -m pip install playwright
(Brave is used if installed; otherwise also run: python -m playwright install chromium)
"""
import argparse
import calendar
import os
import re
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:
    import openpyxl  # noqa: F401  (needed to read the .xlsx exports' dates)
except ImportError:
    sys.exit("openpyxl isn't installed in this Python, so .xlsx exports can't be "
             "read and the start dates would be wrong. Use .venv_finance.")

import warnings
warnings.filterwarnings("ignore", message="Workbook contains no default style")


def _load_coverage_module():
    """Load statement_coverage.py on its own: importing the `web` package
    would boot the whole Flask app config."""
    import importlib.util
    path = PROJECT_ROOT / "src" / "web" / "utils" / "statement_coverage.py"
    spec = importlib.util.spec_from_file_location("statement_coverage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_coverage = _load_coverage_module()
CSV_EXTENSIONS = _coverage.CSV_EXTENSIONS
extract_date_from_filename = _coverage.extract_date_from_filename
extract_date_range_from_export = _coverage.extract_date_range_from_export

SCOTIA_DIR = PROJECT_ROOT / "bank_statements" / "scotiabank"
PROFILE_DIR = PROJECT_ROOT / "cached_data" / ".scotia_browser_profile"
LOGIN_URL = "https://secure.scotiabank.com/"

# Drive Brave instead of Playwright's bundled Chromium. If Brave isn't found,
# the bundled Chromium is used. The profile in PROFILE_DIR is separate from
# your everyday Brave profile, so Brave can stay open while this runs.
BRAVE_PATHS = [
    Path(r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe"),
    Path(r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe"),
    Path(os.path.expandvars(r"%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe")),
]

# How the bank's date fields expect dates to be typed. Adjust if the site
# rejects them.
SITE_DATE_FORMAT = "%m/%d/%Y"

# Scotiabank export names end in _<last4>_<MMDDYY>, e.g.
# Ultimate_Package_1181_103026.xlsx -> 1181
LAST4_RE = re.compile(r"_(\d{4})_\d{6}$")


@dataclass
class Account:
    account_type: str
    name: str
    folder: Path
    last4: Optional[str]
    latest: Optional[date]

    @property
    def start(self) -> Optional[date]:
        # The last day held is fetched again: it may have been downloaded before
        # all its transactions posted. The app's duplicate check drops repeats.
        return self.latest


def latest_covered_date(folder: Path) -> Optional[date]:
    """Last day with data on disk: max of CSV/Excel end dates and PDF month-ends."""
    latest: Optional[date] = None
    for entry in folder.iterdir():
        lower = entry.name.lower()
        end: Optional[date] = None
        if lower.endswith(".pdf"):
            year, month = extract_date_from_filename(entry.name)
            if year and month:
                end = date(year, month, calendar.monthrange(year, month)[1])
        elif lower.endswith(CSV_EXTENSIONS):
            rng = extract_date_range_from_export(str(entry))
            if rng:
                end = rng[1]
        if end and (latest is None or end > latest):
            latest = end
    return latest


def account_last4(folder: Path) -> Optional[str]:
    """Pick the account's last 4 digits from its most recent export filename."""
    exports = sorted(
        (p for p in folder.iterdir() if p.name.lower().endswith(CSV_EXTENSIONS)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for path in exports:
        match = LAST4_RE.search(path.stem)
        if match:
            return match.group(1)
    return None


def discover_accounts() -> List[Account]:
    accounts = []
    for type_dir in sorted(p for p in SCOTIA_DIR.iterdir() if p.is_dir()):
        for acct_dir in sorted(p for p in type_dir.iterdir() if p.is_dir()):
            accounts.append(Account(
                account_type=type_dir.name,
                name=acct_dir.name,
                folder=acct_dir,
                last4=account_last4(acct_dir),
                latest=latest_covered_date(acct_dir),
            ))
    return accounts


def print_plan(accounts: List[Account], yesterday: date) -> None:
    print(f"\nFetching through {yesterday:%Y-%m-%d} (yesterday)\n")
    for a in accounts:
        label = f"{a.account_type}/{a.name}"
        digits = a.last4 or "????"
        if a.start is None:
            print(f"  {label:32} *{digits}  no data on disk - skipped")
        elif a.start >= yesterday:
            print(f"  {label:32} *{digits}  up to date (through {a.latest})")
        else:
            print(f"  {label:32} *{digits}  {a.start} -> {yesterday}")
    print()


# --------------------------------------------------------------------------
# Browser automation
# --------------------------------------------------------------------------
# The Scotiabank site isn't under our control, so every step finds elements by
# their visible text rather than CSS classes. If a step can't find what it
# needs, the script pauses and lets you do that account by hand; any download
# you trigger is still saved into the right folder.

def download_account(page, account: Account, start: date, end: date) -> Optional[Path]:
    from playwright.sync_api import TimeoutError as PWTimeout

    saved: List[Path] = []

    def on_download(download):
        target = account.folder / download.suggested_filename
        download.save_as(target)
        saved.append(target)
        print(f"    saved {target.relative_to(PROJECT_ROOT)}")

    page.on("download", on_download)
    try:
        try:
            # 1. Open the account from the summary page.
            page.get_by_role("link", name=re.compile(rf"{account.last4}")).first.click()
            page.wait_for_load_state("networkidle")

            # 2. Open the download dialog.
            page.get_by_role("button", name=re.compile(r"download", re.I)).first.click()

            # 3. Choose a custom date range and fill it in.
            custom = page.get_by_text(re.compile(r"custom|date range|select dates", re.I)).first
            if custom.is_visible():
                custom.click()
            page.get_by_label(re.compile(r"^(from|start)", re.I)).first.fill(start.strftime(SITE_DATE_FORMAT))
            page.get_by_label(re.compile(r"^(to|end)", re.I)).first.fill(end.strftime(SITE_DATE_FORMAT))

            # 4. Pick CSV if the format is selectable.
            csv_option = page.get_by_text(re.compile(r"\bCSV\b", re.I)).first
            if csv_option.is_visible():
                csv_option.click()

            # 5. Confirm and wait for the file.
            with page.expect_download(timeout=30_000):
                page.get_by_role("button", name=re.compile(r"^download$", re.I)).last.click()
        except PWTimeout:
            print(f"    Couldn't automate {account.name}. Download "
                  f"{start:%b %d, %Y} - {end:%b %d, %Y} by hand in the browser,")
            print("    then press Resume in the Playwright Inspector.")
            page.pause()
    finally:
        page.remove_listener("download", on_download)

    # Back to the summary for the next account.
    page.goto(LOGIN_URL)
    page.wait_for_load_state("networkidle")
    return saved[-1] if saved else None


def open_browser(pw):
    """Launch Brave (or bundled Chromium) with the script's own saved profile."""
    brave = next((p for p in BRAVE_PATHS if p.exists()), None)
    print(f"Using {'Brave' if brave else 'bundled Chromium'}")
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    context = pw.chromium.launch_persistent_context(
        str(PROFILE_DIR),
        executable_path=str(brave) if brave else None,
        headless=False,
        accept_downloads=True,
        viewport={"width": 1280, "height": 900},
    )
    context.set_default_timeout(15_000)
    page = context.pages[0] if context.pages else context.new_page()
    return context, page


def import_playwright():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit("Playwright isn't installed. Run:\n"
                 "  .venv_finance\\Scripts\\python -m pip install playwright")
    return sync_playwright


def run_recorder() -> None:
    """Open Brave on the login page with the Playwright Inspector, for
    recording the real clicks of one download."""
    with import_playwright()() as pw:
        context, page = open_browser(pw)
        page.goto(LOGIN_URL)
        print("Log in in Brave. Then click Record in the Playwright Inspector\n"
              "and do one download by hand. Copy the code it writes, then\n"
              "close Brave to finish.")
        page.pause()
        context.close()


def run_browser(accounts: List[Account], yesterday: date) -> None:
    with import_playwright()() as pw:
        context, page = open_browser(pw)
        page.goto(LOGIN_URL)

        input("Log in to Scotiabank in the browser window. "
              "When you can see your account list, press Enter here... ")

        for a in accounts:
            print(f"  {a.account_type}/{a.name} (*{a.last4}): {a.start} -> {yesterday}")
            download_account(page, a, a.start, yesterday)

        context.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the date range per account and exit")
    parser.add_argument("--only", nargs="+", metavar="NAME",
                        help="limit to these account folder names, e.g. --only Visa MoneyMaster")
    parser.add_argument("--record", action="store_true",
                        help="open Brave with the Playwright recorder instead of downloading")
    args = parser.parse_args()

    if args.record:
        run_recorder()
        return

    yesterday = date.today() - timedelta(days=1)
    accounts = discover_accounts()
    if args.only:
        wanted = {n.lower() for n in args.only}
        accounts = [a for a in accounts if a.name.lower() in wanted]

    print_plan(accounts, yesterday)
    todo = [a for a in accounts if a.start and a.start < yesterday]

    missing_digits = [a for a in todo if not a.last4]
    if missing_digits:
        names = ", ".join(a.name for a in missing_digits)
        sys.exit(f"No last-4 digits found for: {names}. Drop one manual export "
                 "into each folder first so the script can match the account.")

    if args.dry_run or not todo:
        return
    run_browser(todo, yesterday)


if __name__ == "__main__":
    main()
