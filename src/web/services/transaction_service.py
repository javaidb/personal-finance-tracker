import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from ..models.transaction import Transaction
from src.modules.pdf_interpreter import PDFReader
from src.modules.helper_fns import GeneralHelperFns
import numpy as np
from src.modules.merchant_categorizer import MerchantCategorizer, ManualTransactionCategorizer
import json
import os
import re
from ..constants.categories import CATEGORY_COLORS, get_category_color
from src.config.paths import DATABANK_PATH, CATEGORY_COLORS_PATH

# Transactions assigned to this category are hidden from all charts/slices
# but remain visible in the transaction table.
CLUTTER_CATEGORY = 'clutter'

# A refund that exactly undoes an earlier charge (same account and amount, same
# merchant, within this many days) means neither happened. Charts that split
# money in from money out would otherwise count the charge as spending and the
# refund as income. Same rule as reversedPairs() in dashboard.html.
REFUND_WINDOW_DAYS = 90
REFUND_PREFIX_RE = re.compile(r'^(error correction|point of sale (purchase|refund)|pos (purchase|refund)|refund|purchase)\s*-?\s*', re.I)
NOT_REFUND_CATS_RE = re.compile(r'^(income|reimbursm?ents?|uncategorized|clutter|investment|savings transfer)$', re.I)
TRANSFER_CATS = {'Investment', 'Savings Transfer'}
# Charged whether or not you're away, so never counted as vacation spending
VACATION_KEEP_CATS_RE = re.compile(r'^(rent|bills|subscriptions?|investment|savings transfer)$', re.I)


def reversed_pair_mask(df: pd.DataFrame) -> pd.Series:
    """True for both rows of every charge/refund pair that cancel out."""
    mask = pd.Series(False, index=df.index)
    if df.empty:
        return mask
    dates = pd.to_datetime(df['DateTime'])
    account = df['Account Type'] if 'Account Type' in df.columns else pd.Series('', index=df.index)

    def norm(details):
        return re.sub(r'[^a-z0-9]', '', REFUND_PREFIX_RE.sub('', str(details or '').lower()))

    def same_merchant(a, b):
        return a == b or (len(a) >= 10 and len(b) >= 10 and a[:10] == b[:10])

    cats = df['Classification'].fillna('uncategorized')
    charges = df.index[(df['Amount'] < 0) & ~cats.isin(TRANSFER_CATS) & (cats != CLUTTER_CATEGORY)]
    refunds = df.index[(df['Amount'] > 0) & ~cats.str.match(NOT_REFUND_CATS_RE)]
    for r in sorted(refunds, key=lambda i: dates[i]):
        rn = norm(df.at[r, 'Details'])
        best = None
        for c in charges:
            if mask[c] or account[c] != account[r] or abs(df.at[c, 'Amount'] + df.at[r, 'Amount']) > 0.005:
                continue
            age = (dates[r] - dates[c]).days
            if age < 0 or age > REFUND_WINDOW_DAYS or not same_merchant(norm(df.at[c, 'Details']), rn):
                continue
            if best is None or dates[c] > dates[best]:   # the most recent matching charge
                best = c
        if best is not None:
            mask[best] = mask[r] = True
    return mask


class TransactionService:
    """Service class for handling transaction-related operations."""
    
    def __init__(self, base_path: Path, bank_name=None):
        self.base_path = base_path
        self.bank_name = bank_name
        self.pdf_reader = PDFReader(base_path=base_path, bank_name=bank_name)
        self.helper = GeneralHelperFns(base_path=base_path, bank_name=bank_name)
        self.processed_df = None
        # Fingerprint of the statement files processed_df was built from, so a
        # file added or replaced while the app runs triggers a reprocess.
        self._statements_signature = None
        self.databank_path = DATABANK_PATH
        self.manual_categorizer = ManualTransactionCategorizer(base_path=base_path)
        self.load_categories()

    def load_categories(self):
        """Load categories from databank.json."""
        try:
            if os.path.exists(self.databank_path):
                with open(self.databank_path, 'r') as f:
                    databank = json.load(f)
                    self.categories = list(databank.get('categories', {}).keys())
                    self.category_patterns = databank.get('categories', {})
            else:
                # On first run, load categories from category_colors.json
                if os.path.exists(CATEGORY_COLORS_PATH):
                    with open(CATEGORY_COLORS_PATH, 'r') as f:
                        category_colors = json.load(f)
                        self.categories = list(category_colors.keys())
                        self.category_patterns = {
                            category: {
                                'patterns': [],
                                'color': color,
                                'totalMatches': 0
                            }
                            for category, color in category_colors.items()
                        }
                else:
                    # If category_colors.json doesn't exist, use minimal default
                    self.categories = ["uncategorized"]
                    self.category_patterns = {
                        "uncategorized": {
                            'patterns': [],
                            'color': '#607D8B',
                            'totalMatches': 0
                        }
                    }
                # Save the categories to databank.json
                os.makedirs(os.path.dirname(self.databank_path), exist_ok=True)
                with open(self.databank_path, 'w') as f:
                    json.dump({'categories': self.category_patterns}, f, indent=4)
        except Exception as e:
            print(f"Error loading categories: {str(e)}")
            self.categories = []
            self.category_patterns = {}

    def categorize_transaction(self, description: str, transaction_id: str = None) -> str:
        """Automatically categorize a transaction based on its description and stored patterns."""
        # First check for manual category
        if transaction_id:
            manual_category = self.manual_categorizer.get_manual_category(transaction_id)
            if manual_category:
                return manual_category

        if not description or not self.category_patterns:
            return 'uncategorized'
        
        # Reload patterns from file to avoid stale in-memory data
        self.load_categories()

        description = description.lower()
        best_match = None
        highest_match_count = 0

        for category, data in self.category_patterns.items():
            for pattern in data.get('patterns', []):
                terms = pattern.get('terms', [])
                if not terms:
                    continue

                # Require ALL terms to match (consistent with pdf_interpreter categorization)
                if all(term.lower() in description for term in terms):
                    match_count = len(terms)
                    if match_count > highest_match_count:
                        highest_match_count = match_count
                        best_match = category

        return best_match if best_match else 'uncategorized'

    def _match_transaction(self, transaction_id: str, details: str = None,
                           account_type: str = None, account_name: str = None):
        """Rows of processed_df for a composite id (YYYY-MM-DD_amount), narrowed by
        description and account when given so same-day, same-amount transactions
        are told apart. Returns (date_time, amount, matching rows)."""
        if '_' not in transaction_id:
            print(f"[DEBUG] Invalid transaction_id format: {transaction_id}")
            return None, None, None
        date_time, amount = transaction_id.split('_')
        amount = float(amount)
        df = self.processed_df
        dates = pd.to_datetime(df['DateTime']).dt.strftime('%Y-%m-%d')
        mask = (dates == date_time) & (df['Amount'] == amount)
        for col, value in (('Details', details), ('Account Type', account_type), ('Account Name', account_name)):
            if value is not None:
                mask &= df[col] == value
        return date_time, amount, df[mask]

    def set_manual_category(self, transaction_id: str, category: str, details: str = None,
                            account_type: str = None, account_name: str = None) -> bool:
        """Set a manual category for a specific transaction."""
        try:
            if self.processed_df is None:
                return False
            date_time, amount, matches = self._match_transaction(transaction_id, details, account_type, account_name)
            if matches is None or matches.empty:
                print(f"[DEBUG] No matching transaction found for {transaction_id}")
                return False
            # Always store the description and account of the transaction being
            # labelled, so the label can't spill onto another same-day, same-amount row
            first = matches.iloc[0]
            details, account_type, account_name = first['Details'], first['Account Type'], first['Account Name']
            success = self.manual_categorizer.add_manual_category(
                transaction_id, category, details, account_type, account_name)
            if success:
                # Identical rows (same description too) are the same kind of charge twice
                same = matches[matches['Details'] == details].index
                self.processed_df.loc[same, 'Classification'] = category
            return success
        except Exception as e:
            print(f"Error setting manual category: {str(e)}")
            return False

    def remove_manual_category(self, transaction_id: str, details: str = None,
                               account_type: str = None, account_name: str = None) -> bool:
        """Remove a manual category for a specific transaction."""
        try:
            if self.processed_df is None:
                return False
            date_time, amount, matches = self._match_transaction(transaction_id, details, account_type, account_name)
            if matches is None or matches.empty:
                print(f"[DEBUG] No matching transaction found for {transaction_id}")
                return False
            success = self.manual_categorizer.remove_manual_category(
                transaction_id, details, account_type, account_name)
            if success:
                # Recategorize the transaction(s)
                for idx in matches.index:
                    description = self.processed_df.at[idx, 'Details']
                    self.processed_df.at[idx, 'Classification'] = self.categorize_transaction(description)
            return success
        except Exception as e:
            print(f"Error removing manual category: {str(e)}")
            return False

    def _get_statements_signature(self) -> tuple:
        """(path, size, mtime) of every statement file, for spotting changes."""
        root = Path(self.base_path) / 'bank_statements'
        if self.bank_name and (root / self.bank_name).is_dir():
            root = root / self.bank_name
        entries = []
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if name.lower().endswith(('.pdf', '.csv', '.xlsx', '.xls')):
                    full = os.path.join(dirpath, name)
                    try:
                        stat = os.stat(full)
                    except OSError:
                        continue
                    entries.append((full, stat.st_size, stat.st_mtime))
        return tuple(sorted(entries))

    def process_statements(self) -> bool:
        """Process bank statements and store the result."""
        try:
            # Reuse the in-memory data unless statement files were added,
            # removed or changed since it was built.
            signature = self._get_statements_signature()
            if self.processed_df is not None and signature == self._statements_signature:
                return True
            if self._statements_signature is not None:
                # Files changed since the last run: the reader keeps its own
                # in-memory copies, so re-read the folders (unchanged files
                # still come from the on-disk parse cache).
                self.pdf_reader.filtered_df = None
                self.pdf_reader.df_raw = self.pdf_reader.generate_fin_df()
            # Process the statements using cached data where possible
            self.processed_df = self.pdf_reader.process_raw_df()
            self._statements_signature = signature
            # Set index to id as string if id column exists
            if self.processed_df is not None and 'id' in self.processed_df.columns:
                self.processed_df['id'] = self.processed_df['id'].astype(str)
                self.processed_df.set_index('id', inplace=True)
            # Apply automatic categorization only to uncategorized transactions
            if self.processed_df is not None and not self.processed_df.empty:
                # Fill NaN classifications with 'uncategorized'
                self.processed_df['Classification'] = self.processed_df['Classification'].fillna('uncategorized')
                # Only apply categorization to uncategorized transactions
                uncategorized_mask = self.processed_df['Classification'] == 'uncategorized'
                self.processed_df.loc[uncategorized_mask, 'Classification'] = \
                    self.processed_df.loc[uncategorized_mask, 'Details'].apply(self.categorize_transaction)
            return True if self.processed_df is not None and not self.processed_df.empty else False
        except Exception as e:
            print(f"Error processing statements: {str(e)}")
            return False

    def get_transactions(self, start_date=None, end_date=None) -> List[Dict[str, Any]]:
        """Get transactions with optional date filtering."""
        if self.processed_df is None:
            print("DEBUG: processed_df is None")
            return []
        
        try:
            print(f"DEBUG: Initial DataFrame size: {len(self.processed_df)}")
            df = self.processed_df.copy()
            
            # Debug: Check what columns we actually have and their data types
            print(f"DEBUG: Available columns and their types:")
            for col in df.columns:
                print(f"{col}: {df[col].dtype}")
                if col in ['account_balance', 'running_balance', 'Amount']:
                    print(f"Sample values for {col}:")
                    print(df[col].head())
                    print(f"Number of NaN values in {col}: {df[col].isna().sum()}")
            
            # Ensure DateTime is in proper format and sort by date in descending order
            df['DateTime'] = pd.to_datetime(df['DateTime'])
            df = df.sort_values(by='DateTime', ascending=False)
            
            # First check if the balance columns exist
            if 'account_balance' not in df.columns:
                print("DEBUG: account_balance column missing!")
            if 'running_balance' not in df.columns:
                print("DEBUG: running_balance column missing!")
            
            # Ensure balance columns are numeric
            df['account_balance'] = pd.to_numeric(df['account_balance'], errors='coerce')
            df['running_balance'] = pd.to_numeric(df['running_balance'], errors='coerce')
            
            print("DEBUG: Balance columns after conversion:")
            print("account_balance sample:", df['account_balance'].head())
            print("running_balance sample:", df['running_balance'].head())
            
            # Apply date filtering if provided
            if start_date:
                print(f"DEBUG: Filtering by start_date: {start_date}")
                df = df[df['DateTime'] >= pd.to_datetime(start_date)]
            if end_date:
                print(f"DEBUG: Filtering by end_date: {end_date}")
                df = df[df['DateTime'] <= pd.to_datetime(end_date)]
            
            # If no date filters provided, default to last 3 months
            if not start_date and not end_date and not df.empty:
                latest_date = df['DateTime'].max()
                three_months_ago = latest_date - pd.DateOffset(months=3)
                print(f"DEBUG: Using default 3-month filter: {three_months_ago} to {latest_date}")
                df = df[df['DateTime'] >= three_months_ago]
            
            print(f"DEBUG: Final DataFrame size after filtering: {len(df)}")
            
            # Convert DataFrame to list of dictionaries with explicit error handling
            try:
                transactions = []
                for _, row in df.iterrows():
                    transaction = {}
                    for key, value in row.items():
                        if isinstance(value, (np.int64, np.float64)):
                            transaction[key] = float(value)
                        elif pd.isna(value):
                            transaction[key] = None
                        elif isinstance(value, pd.Timestamp):
                            transaction[key] = value.strftime('%Y-%m-%d')
                        else:
                            transaction[key] = value
                    transactions.append(transaction)
                
                if transactions:
                    print("DEBUG: First transaction after conversion:")
                    print("account_balance:", transactions[0].get('account_balance'))
                    print("running_balance:", transactions[0].get('running_balance'))
                    print("Amount:", transactions[0].get('Amount'))
            except Exception as e:
                print(f"DEBUG: Error converting transactions: {str(e)}")
                return []
            
            return transactions
            
        except Exception as e:
            print(f"DEBUG: Error getting transactions: {str(e)}")
            import traceback
            print(f"DEBUG: Full traceback: {traceback.format_exc()}")
            return []

    def get_category_data(self) -> Dict[str, Any]:
        """Get category data including counts, spending, income, and colors."""
        if self.processed_df is None:
            return {
                "error": "No data has been processed yet",
                "counts": {},
                "spending": {},
                "income": {},
                "colors": {},
                "has_spending_data": False,
                "has_income_data": False
            }
        
        try:
            # Re-read the databank so categories added/renamed/deleted in
            # Merchant Management since startup show up here too
            self.load_categories()

            # Fill NaN values in Classification with 'uncategorized'
            df = self.processed_df.copy()
            df['Classification'] = df['Classification'].fillna('uncategorized')

            # Exclude clutter from all chart/slice data (kept in colors for dropdown),
            # and charges a refund later undid
            chart_df = df[(df['Classification'] != CLUTTER_CATEGORY) & ~reversed_pair_mask(df)]

            # Count transactions by category
            category_counts = chart_df['Classification'].value_counts().to_dict()

            # Calculate total spending by category (for negative amounts only - expenses)
            spending_df = chart_df[chart_df['Amount'] < 0]

            # Calculate total income by category (for positive amounts only)
            income_df = chart_df[chart_df['Amount'] > 0]
            
            # Handle case where there are no negative amounts (expenses)
            if spending_df.empty:
                category_spending = {}
                print("Warning: No transactions with negative amounts found for spending chart")
            else:
                category_spending = spending_df.groupby('Classification')['Amount'].sum().abs().to_dict()
            
            # Handle case where there are no positive amounts (income)
            if income_df.empty:
                category_income = {}
                print("Warning: No transactions with positive amounts found for income chart")
            else:
                category_income = income_df.groupby('Classification')['Amount'].sum().to_dict()
            
            # Create color mapping for each category
            category_colors = {}

            # Get all categories from both transactions and databank (excluding clutter from chart data)
            transaction_categories = set(list(category_counts.keys()) + list(category_spending.keys()) + list(category_income.keys()))
            databank_categories = set(self.categories)
            all_categories = transaction_categories.union(databank_categories)

            # Initialize counts, spending, and income for all non-clutter categories
            for category in all_categories:
                category_colors[category] = get_category_color(category)
                if category == CLUTTER_CATEGORY:
                    continue  # keep color for dropdown but skip chart data init
                if category not in category_counts:
                    category_counts[category] = 0
                if category not in category_spending:
                    category_spending[category] = 0
                if category not in category_income:
                    category_income[category] = 0

            # Always include clutter in colors so the transaction table dropdown shows it
            category_colors[CLUTTER_CATEGORY] = get_category_color(CLUTTER_CATEGORY)
            
            return {
                "counts": category_counts,
                "spending": category_spending,
                "income": category_income,
                "colors": category_colors,
                "has_spending_data": len(category_spending) > 0,
                "has_income_data": len(category_income) > 0
            }
            
        except Exception as e:
            print(f"Error generating category data: {str(e)}")
            return {
                "error": str(e),
                "counts": {},
                "spending": {},
                "income": {},
                "colors": {},
                "has_spending_data": False,
                "has_income_data": False
            }

    def get_category_color(self, category: str) -> str:
        """Get a consistent color for a category."""
        return get_category_color(category)

    def get_balance_chart_data(self) -> Dict[str, Any]:
        """Get balance chart data."""
        if self.processed_df is None:
            print("No processed data available")
            return {
                "labels": [],
                "datasets": [{
                    "label": "Balance",
                    "data": [],
                    "borderColor": "#BB2525",
                    "pointRadius": 2,
                    "fill": False
                }]
            }
        
        try:
            df = self.processed_df.copy()
            print(f"Processing {len(df)} transactions for balance chart")
            
            # Sort by date and ensure DateTime is in proper format
            df['DateTime'] = pd.to_datetime(df['DateTime'])
            df = df.sort_values('DateTime')
            
            # Group by date to get daily balances using running_balance and running_balance_plus_investments
            daily_df = df.groupby('DateTime').agg({
                'running_balance': 'last',  # Take the last balance for each day
                'running_balance_plus_investments': 'last'  # Take the last balance including investments
            }).reset_index()
            
            # Format dates as strings
            date_labels = daily_df['DateTime'].dt.strftime('%Y-%m-%d').tolist()
            balance_data = daily_df['running_balance'].apply(float).tolist()
            balance_with_investments_data = daily_df['running_balance_plus_investments'].apply(float).tolist()
            
            print(f"Generated chart data with {len(balance_data)} points")
            
            chart_data = {
                "labels": date_labels,
                "datasets": [
                    {
                        "label": "Balance",
                        "data": balance_data,
                        "borderColor": "#BB2525",
                        "pointRadius": 2,
                        "fill": False
                    },
                    {
                        "label": "Balance + Investments",
                        "data": balance_with_investments_data,
                        "borderColor": "#4CAF50",
                        "pointRadius": 2,
                        "fill": False
                    }
                ]
            }
            
            return chart_data
            
        except Exception as e:
            print(f"Error generating balance chart data: {str(e)}")
            # Return empty dataset on error
            return {
                "labels": [],
                "datasets": [{
                    "label": "Balance",
                    "data": [],
                    "borderColor": "#BB2525",
                    "pointRadius": 2,
                    "fill": False
                }]
            }

    # Months whose average change stays inside +/- this band read as "stalled"
    REGIME_STALL_BAND = 250
    # Items at least this large that don't repeat count as one-offs for regimes
    ONE_OFF_MIN = 1000
    # Multiplier on sigma^2 * ln(n) for the PELT penalty (see get_pelt_analysis_data)
    REGIME_PENALTY_SCALE = 0.5
    # Months in the latest stretch's "recent pace" figure (the same six months the
    # dashboard's 1-year projection fits, so the two can be compared)
    REGIME_RECENT_MONTHS = 6

    def _one_off_mask(self, flows: pd.DataFrame) -> pd.Series:
        """
        One-off items: at least ONE_OFF_MIN either way, and not seen at a similar
        amount (within 25%) from the same payee in two or more other months - a
        tax refund, a single big purchase, a bonus. Payroll and rent are never
        one-offs: a missed paycheque or a rent change is a real shift.
        """
        amt = pd.to_numeric(flows['Amount'], errors='coerce').fillna(0.0)
        details = flows['Details'].astype(str).str.lower()
        cat = flows['Classification'].astype(str).str.lower()
        # Payee key: the first three words of the description, digits and symbols dropped
        key = details.str.replace(r'[^a-z ]+', ' ', regex=True).str.split().str[:3].str.join(' ')
        month = flows['DateTime'].dt.to_period('M')
        big = (amt.abs() >= self.ONE_OFF_MIN) & (cat != 'rent') & ~details.str.contains('payroll')
        mask = pd.Series(False, index=flows.index)
        for i in flows.index[big]:
            similar = (key == key[i]) & ((amt - amt[i]).abs() <= 0.25 * abs(amt[i])) & (month != month[i])
            mask[i] = month[similar].nunique() < 2
        return mask

    def get_pelt_analysis_data(self) -> Dict[str, Any]:
        """
        Growth regimes: stretches of months where you grew, stalled or lost at a
        steady monthly rate.

        Each month's change is a flow, not a balance difference: everything that
        came in minus everything that went out, where money put into investments is
        growth rather than a loss (so Investment rows are left out, just like the
        money never left you), Savings Transfers are left out (they only move money
        between your own accounts) and clutter is left out. Month-end balance
        differences carry artifacts (transfer offsets, card timing), flows don't.

        PELT runs on those monthly changes rather than on the balance level: a
        steadily rising balance has no stable level, so level-based change detection
        chops it into dozens of steps, while the monthly change is flat within a
        regime and shifts when saving behaviour does. The penalty is
        REGIME_PENALTY_SCALE * sigma^2 * ln(n), with sigma taken robustly (MAD) from the
        monthly changes so one-off spikes don't set the bar. (The full BIC
        2 * sigma^2 * ln(n) merged real shifts. With one-offs taken out, the stretches
        found are unchanged from 0.4x to 0.6x of sigma^2 * ln(n), so 0.5 sits in a
        stable range rather than on a knife edge: at 0.7 the mid-2025 dip merged into
        a 27-month stretch, and at 0.3 2024-25 splits into three-month pieces.
        Re-check this range when months of data are added or corrected.) The latest month is usually partial, so
        it is drawn but kept out of the regimes. One-off items (see _one_off_mask) are
        taken out of the series PELT sees, so one big refund or purchase can't split a
        stretch, and out of each stretch's average, so a tax refund can't inflate the
        rate. They stay in the stretch's total (reported separately as oneOffTotal).
        The latest stretch also gets recentAvg: its last REGIME_RECENT_MONTHS months
        alone, so a slowdown too small to start a new stretch still shows.
        """
        empty = {
            "months": [], "balance": [], "change": [], "regimes": [],
            "partialMonth": None, "stallBand": self.REGIME_STALL_BAND,
            "rateOfChange": {"labels": [], "data": []}
        }
        if self.processed_df is None:
            return {**empty, "error": "No data has been processed yet"}

        try:
            df = self.processed_df.copy()
            df['DateTime'] = pd.to_datetime(df['DateTime'])
            df = df.sort_values('DateTime')
            bal = pd.to_numeric(df['running_balance_plus_investments'], errors='coerce')
            daily = pd.Series(bal.values, index=df['DateTime']).dropna()
            if len(daily) < 2:
                return {**empty, "error": "Insufficient data points for analysis"}

            monthly = daily.resample('ME').last().ffill()
            months = [d.strftime('%Y-%m') for d in monthly.index]

            # Monthly flow: income minus spending, investments/savings transfers/clutter out
            # (reversed charges cancel in the sum anyway; dropping them keeps them
            # from being flagged as one-offs below)
            excluded = {'investment', 'investments', 'savings transfer', 'clutter'}
            flows = df[~df['Classification'].astype(str).str.lower().isin(excluded)].reset_index(drop=True)
            flows = flows[~reversed_pair_mask(flows)].reset_index(drop=True)
            amounts = pd.Series(pd.to_numeric(flows['Amount'], errors='coerce').values, index=flows['DateTime'])
            change = (amounts.resample('ME').sum()
                      .reindex(monthly.index, fill_value=0.0))

            # Shifts are looked for with one-off items taken out, so a tax refund or
            # a single big purchase can't start a stretch on its own. The stretch
            # averages below still include them: the money really moved.
            one_off = self._one_off_mask(flows)
            detect = change - (amounts[one_off.values].resample('ME').sum()
                               .reindex(monthly.index, fill_value=0.0))

            # Regimes use complete months only: the first month usually starts
            # part-way through, and the latest is still in progress
            complete = change.iloc[1:-1]
            complete_detect = detect.iloc[1:-1]
            regimes = []
            if len(complete) >= 6:
                x = complete_detect.values.reshape(-1, 1)
                # The penalty's scale comes from the actual monthly changes: taking the
                # one-offs out widens the MAD (they sit in otherwise ordinary months),
                # which would raise the bar and merge real shifts
                mad = np.median(np.abs(complete - complete.median()))
                sigma = max(mad * 1.4826, 1.0)
                penalty = self.REGIME_PENALTY_SCALE * sigma ** 2 * np.log(len(x))
                from ruptures import Pelt
                bounds = [0] + Pelt(model='l2', min_size=3, jump=1).fit(x).predict(pen=penalty)
                for a, b in zip(bounds, bounds[1:]):
                    seg = complete.iloc[a:b]
                    seg_detect = complete_detect.iloc[a:b]
                    # The rate is the usual month: one-offs out, as when finding the
                    # stretches. The total is the money that really moved.
                    avg = float(seg_detect.mean())
                    kind = ('stalled' if abs(avg) < self.REGIME_STALL_BAND
                            else 'grew' if avg > 0 else 'lost')
                    regimes.append({
                        "start": seg.index[0].strftime('%Y-%m'),
                        "end": seg.index[-1].strftime('%Y-%m'),
                        "months": int(len(seg)),
                        "avgMonthly": round(avg, 2),
                        "total": round(float(seg.sum()), 2),
                        "oneOffTotal": round(float(seg.sum() - seg_detect.sum()), 2),
                        "kind": kind
                    })
                # A slowdown or pickup inside the latest stretch can be real but still
                # too small to start a new one, so its last few months are reported
                # on their own (one-offs out) next to the whole-stretch rate.
                last = regimes[-1] if regimes else None
                if last and last['months'] >= 2 * self.REGIME_RECENT_MONTHS - 1:
                    recent = complete_detect.iloc[-self.REGIME_RECENT_MONTHS:]
                    last['recentAvg'] = round(float(recent.mean()), 2)
                    last['recentMonths'] = self.REGIME_RECENT_MONTHS

            # Weekly-equivalent rate per month for the milestone projection, which
            # reads the latest non-null value as its default trend
            weekly = [None] * len(months)
            for r in regimes:
                i0, i1 = months.index(r['start']), months.index(r['end'])
                for i in range(i0, i1 + 1):
                    weekly[i] = round(r['avgMonthly'] * 7 / 30.44, 2)

            return {
                "months": months,
                "balance": [round(float(v), 2) for v in monthly.values],
                # The first month usually starts part-way through, so it has no change
                "change": [None] + [round(float(v), 2) for v in change.values[1:]],
                "regimes": regimes,
                "oneOffs": [{
                    "date": r['DateTime'].strftime('%Y-%m-%d'),
                    "amount": round(float(r['Amount']), 2),
                    "details": str(r['Details']),
                    "category": str(r['Classification'])
                } for _, r in flows[one_off.values].iterrows()],
                "partialMonth": months[-1],
                "stallBand": self.REGIME_STALL_BAND,
                "rateOfChange": {"labels": months, "data": weekly}
            }

        except Exception as e:
            print(f"Error computing growth regimes: {str(e)}")
            return {**empty, "error": str(e)}

    def get_monthly_trends_data(self) -> Dict[str, Any]:
        """Get monthly trends data."""
        if self.processed_df is None:
            return {}
        
        df = self.processed_df.copy()

        # Ensure DateTime is in proper format
        df['DateTime'] = pd.to_datetime(df['DateTime'])

        # Extract month from transaction date
        df['Month'] = df['DateTime'].dt.strftime('%Y-%m')
        # Months are listed from every row, so a month whose only activity was a
        # cancelled charge still gets its (empty) column.
        all_months = df['Month'].unique()
        # Drop charge/refund pairs that cancel out, as the other charts and the
        # dashboard's transaction lists do; a pair split across two months would
        # otherwise inflate one month and deflate the next.
        df = df[~reversed_pair_mask(df)]
        
        # Sort months chronologically
        months = sorted(all_months)
        
        # Initialize datasets for each category (exclude clutter)
        datasets = []
        categories = sorted(c for c in df['Classification'].unique() if c != CLUTTER_CATEGORY)
        
        for category in categories:
            category_data = []
            for month in months:
                month_df = df[(df['Month'] == month) & (df['Classification'] == category)]
                # Calculate net amount (positive + negative) for this category in this month
                net_amount = month_df['Amount'].sum()
                category_data.append(float(net_amount))
            
            # Get color for category
            color = self.get_category_color(category)
            
            datasets.append({
                'label': category,
                'data': category_data,
                'backgroundColor': color,
                'borderColor': color,
                'borderWidth': 1
            })
        
        return {
            'labels': months,
            'datasets': datasets
        }

    def get_spending_trends_data(self, start_date: str = None, end_date: str = None, group_range: str = 'month',
                                 categories: list = None, vacations: list = None) -> Dict[str, Any]:
        """Get spending trends data with configurable time and group ranges.

        vacations: optional [{start, end}, ...] ISO date ranges. Spending on those
        days gets its own series, stacked onto the spending bar in another colour,
        except committed charges (rent, bills, subscriptions) that are paid
        whether or not you're away.
        """
        if self.processed_df is None:
            return {}

        df = self.processed_df.copy()

        # Exclude clutter transactions from spending trends, and charge/refund
        # pairs that cancel out (they'd inflate both the spending and inflow bars)
        df = df[(df['Classification'] != CLUTTER_CATEGORY) & ~reversed_pair_mask(df)]

        # Ensure DateTime is in proper format
        df['DateTime'] = pd.to_datetime(df['DateTime'])

        # Spending made on vacation days (committed charges aside)
        day = df['DateTime'].dt.normalize()
        away = pd.Series(False, index=df.index)
        for v in vacations or []:
            try:
                away |= (day >= pd.to_datetime(v['start'])) & (day <= pd.to_datetime(v['end']))
            except (KeyError, TypeError, ValueError):
                continue
        committed = df['Classification'].fillna('').str.match(VACATION_KEEP_CATS_RE)
        df['OnVacation'] = away & (df['Amount'] < 0) & ~committed

        # Filter by date range if provided
        if start_date:
            start_date = pd.to_datetime(start_date)
            df = df[df['DateTime'] >= start_date]
        
        if end_date:
            end_date = pd.to_datetime(end_date)
            df = df[df['DateTime'] <= end_date]
        
        # Filter by categories if provided
        if categories and len(categories) > 0:
            df = df[df['Classification'].isin(categories)]
        
        # Determine time grouping based on group_range parameter
        if group_range == 'quarter':
            df['TimeGroup'] = df['DateTime'].dt.to_period('Q').astype(str)
        elif group_range == 'year':
            df['TimeGroup'] = df['DateTime'].dt.strftime('%Y')
        else:  # default to month
            df['TimeGroup'] = df['DateTime'].dt.strftime('%Y-%m')
        
        # Sort time groups chronologically
        time_groups = sorted(df['TimeGroup'].unique())
        
        # Initialize datasets for positive and negative flows
        positive_dataset = {
            'label': 'Positive Inflow',
            'data': [],
            'backgroundColor': 'rgba(40, 167, 69, 0.8)',  # Green
            'borderColor': 'rgba(40, 167, 69, 1)',
            'borderWidth': 1,
            'stack': 'Stack 0'
        }
        
        negative_dataset = {
            'label': 'Negative Inflow',
            'data': [],
            'backgroundColor': 'rgba(220, 53, 69, 0.8)',  # Red
            'borderColor': 'rgba(220, 53, 69, 1)',
            'borderWidth': 1,
            'stack': 'Stack 0'
        }
        
        # The vacation part of each period's spending, stacked under the red part
        vacation_dataset = {
            'label': 'Vacation Spending',
            'data': [],
            'backgroundColor': 'rgba(240, 138, 36, 0.85)',  # Orange
            'borderColor': 'rgba(240, 138, 36, 1)',
            'borderWidth': 1,
            'stack': 'Stack 0'
        }

        net_dataset = {
            'label': 'Net Amount',
            'data': [],
            'backgroundColor': 'rgba(13, 110, 253, 0.8)',  # Blue
            'borderColor': 'rgba(13, 110, 253, 1)',
            'borderWidth': 1,
            'stack': 'Stack 1'  # Separate stack for net amount
        }
        
        # Calculate data for each time group
        for time_group in time_groups:
            time_df = df[df['TimeGroup'] == time_group]
            
            # Calculate positive and negative flows for all groups combined
            positive_flow = time_df[time_df['Amount'] > 0]['Amount'].sum()
            negative_flow = time_df[time_df['Amount'] < 0]['Amount'].sum()
            vacation_flow = time_df[time_df['OnVacation']]['Amount'].sum()
            net_flow = positive_flow + negative_flow  # negative_flow is already negative

            positive_dataset['data'].append(float(positive_flow))
            negative_dataset['data'].append(float(negative_flow - vacation_flow))
            vacation_dataset['data'].append(float(vacation_flow))
            net_dataset['data'].append(float(net_flow))


        
        # Get available categories for the legend (from original unfiltered data)
        original_df = self.processed_df.copy()
        original_df['DateTime'] = pd.to_datetime(original_df['DateTime'])
        
        # Apply date filtering to get categories in the date range
        if start_date:
            start_date = pd.to_datetime(start_date)
            original_df = original_df[original_df['DateTime'] >= start_date]
        
        if end_date:
            end_date = pd.to_datetime(end_date)
            original_df = original_df[original_df['DateTime'] <= end_date]
        
        available_categories = sorted(original_df['Classification'].unique().tolist())
        
        return {
            'labels': time_groups,
            'datasets': [positive_dataset, negative_dataset]
                        + ([vacation_dataset] if any(vacation_dataset['data']) else [])
                        + [net_dataset],
            'group_range': group_range,
            'available_categories': available_categories
        }

    def clear_cache(self) -> bool:
        """Clear the PDF cache."""
        try:
            # Clear the PDF cache
            success = self.pdf_reader.clear_pdf_cache()
            if success:
                # Reset the processed data
                self.processed_df = None
                # Force a reload of the data
                self.process_statements()
            return success
        except Exception as e:
            print(f"Error clearing cache: {str(e)}")
            return False

    def clear_csv_cache(self) -> bool:
        """Clear only the CSV-derived cache entries and reprocess statements."""
        try:
            self.pdf_reader.clear_csv_cache()
            self.processed_df = None
            self.pdf_reader.filtered_df = None
            self.pdf_reader.df_raw = self.pdf_reader.generate_fin_df()
            self.process_statements()
            return True
        except Exception as e:
            print(f"Error clearing CSV cache: {str(e)}")
            return False

    def reprocess_balances(self) -> bool:
        """Reprocess the balance/investment pipeline.

        Reloads df_raw from cache (re-parses any files whose cache was cleared),
        then reruns the full processing pipeline. Use after reclassifying transactions
        or after a code fix that affects how raw data is parsed.
        """
        try:
            self.processed_df = None
            self.pdf_reader.filtered_df = None
            self.pdf_reader.df_raw = self.pdf_reader.generate_fin_df()
            self.process_statements()
            return True
        except Exception as e:
            print(f"Error reprocessing balances: {str(e)}")
            return False

    def df_preprocessing(self, df_in):
        """Preprocess the DataFrame by cleaning and converting data types."""
        print(f"DEBUG: Starting preprocessing with {len(df_in)} rows")

        df = df_in.copy()
        
        # Process transaction details first
        df = self.__process_transaction_details(df)
        print(f"DEBUG: After processing transaction details: {len(df)} rows")
        
        # Convert numeric columns
        numeric_columns = ['Balance', 'Amount', 'account_balance', 'running_balance']
        for col in numeric_columns:
            if col in df.columns:
                print(f"DEBUG: Converting {col} to numeric")
                # First remove any commas
                if df[col].dtype == 'object':  # Only process strings
                    df[col] = df[col].str.replace(',', '', regex=False)
                # Then convert to numeric
                df[col] = pd.to_numeric(df[col], errors='coerce')
                # Fill NaN values with 0
                df[col] = df[col].fillna(0)
                print(f"DEBUG: {col} conversion complete. Sample values: {df[col].head()}")
        
        # Classify transactions
        df = self.__classify_transactions(df)
        print(f"DEBUG: After classification: {len(df)} rows")
        
        return df

    def __process_transaction_details(self, df):
        print("DEBUG: Starting __process_transaction_details")
        def process_row(details_row, transaction_type_row):
            concat_row = details_row + " " + transaction_type_row
            def process_string(s):
                return re.sub(r'[^a-z\s&]', '', s.lower())
            
            # Split the string by space and process each element
            return [process_string(elem) for elem in concat_row.split() if process_string(elem)]

        # Apply the function to a DataFrame column
        df['Processed Details'] = df.apply(lambda row: process_row(row['Details'], row['Transaction Type']), axis=1)
        print(f"DEBUG: After creating Processed Details: {len(df)} rows")
        
        # Only filter out opening/closing balance entries
        def filter_df(df, column, substrings):
            def check_row(row):
                for item in substrings:
                    if any('opening balance' in s.lower() for s in row) or any('closing balance' in s.lower() for s in row):
                        return True
                return False
            
            filtered_df = df[~df[column].apply(check_row)]
            print(f"DEBUG: Filtered out {len(df) - len(filtered_df)} rows containing opening/closing balance")
            return filtered_df
        
        substrings = ['opening balance', 'closing balance']
        df = filter_df(df, 'Processed Details', substrings)
        print(f"DEBUG: Final row count in __process_transaction_details: {len(df)}")

        return df

    def df_postprocessing(self, df_in):
        print(f"Post-processing bank statements.")

        df = df_in.copy()

        try:
            from src.config import config
            # Only identify rent payments for transactions that aren't already categorized by merchants
            uncategorized_mask = df['Classification'].str.lower() == 'uncategorized'
            if uncategorized_mask.any():
                uncategorized_df = df[uncategorized_mask].copy()
                uncategorized_df = self.__identify_rent_payments(uncategorized_df, config.rent_ranges)
                # Update only the uncategorized transactions
                df.loc[uncategorized_mask, 'Classification'] = uncategorized_df['Classification']
        except (ImportError, AttributeError) as e:
            print(f"Warning: Could not load rent ranges from config: {e}")
            # Use default empty list if config not available
            uncategorized_mask = df['Classification'].str.lower() == 'uncategorized'
            if uncategorized_mask.any():
                uncategorized_df = df[uncategorized_mask].copy()
                uncategorized_df = self.__identify_rent_payments(uncategorized_df, [])
                df.loc[uncategorized_mask, 'Classification'] = uncategorized_df['Classification']
            
        df = self.__apply_custom_conditinos(df)

        # Only filter out opening/closing balance entries
        substring_exclusion_list = ['opening balance', 'closing balance']
        
        df['details_str'] = df['Processed Details'].apply(lambda x: ' '.join(x).lower())

        def exclude_rows(details_str, substring_exclusion_list):
            for excl in substring_exclusion_list:
                if excl in details_str:
                    return False
            return True

        df_filtered = df[df['details_str'].apply(lambda x: exclude_rows(x, substring_exclusion_list))]
        df_filtered = df_filtered.drop(columns=['details_str'])
        return self.sort_df(df_filtered)

    def recategorize_transactions(self) -> bool:
        """Recategorize all transactions after merchant updates."""
        try:
            if self.processed_df is None:
                return False
            
            # Create a copy of the DataFrame
            df = self.processed_df.copy()
            
            # Initialize merchant categorizer
            merchant_categorizer = MerchantCategorizer(self.base_path)
            
            def categorize_transaction(row):
                details = row['Details']
                transaction_type = row.get('Transaction Type', '')
                current_category = row['Classification']
                
                # If it's already categorized as Rent, preserve that categorization
                if current_category == 'Rent':
                    return current_category
                
                if pd.isna(details):
                    return 'uncategorized'
                
                # Process details similar to __process_transaction_details
                concat_details = f"{details} {transaction_type}"
                processed_details = re.sub(r'[^a-zA-Z\s&]', '', concat_details)
                
                # Try merchant-based categorization
                category, _ = merchant_categorizer.categorize_transaction(processed_details)
                
                # If merchant categorization found something, use it
                if category != "uncategorized":
                    return category
                
                # If no merchant match and already has a non-uncategorized category, preserve it
                if current_category != 'uncategorized':
                    return current_category
                
                return 'uncategorized'
            
            # Apply categorization
            df['Classification'] = df.apply(categorize_transaction, axis=1)
            
            # Update the processed DataFrame
            self.processed_df = df
            
            print(f"Recategorized {len(df)} transactions")
            return True
        except Exception as e:
            print(f"Error recategorizing transactions: {str(e)}")
            return False 