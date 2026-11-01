from flask import Blueprint, jsonify, request, current_app
from pathlib import Path
import os
import json
from ..services.transaction_service import TransactionService
from ..services.merchant_service import MerchantService
import pandas as pd

api_bp = Blueprint('api', __name__, url_prefix='/api')

# Initialize global service
transaction_service = None

def init_transaction_service():
    """Initialize the transaction service if not already initialized."""
    global transaction_service
    try:
        if transaction_service is None:
            base_path = Path(current_app.root_path).parent.parent
            
            # Detect bank name from folder structure
            bank_name = None
            try:
                from src.config.bank_config import BankConfig
                bank_config = BankConfig(base_path)
                bank_name = bank_config.detect_bank_from_structure()
            except Exception as e:
                print(f"Warning: Could not detect bank automatically: {str(e)}")
            
            if not bank_name:
                print("Error: Could not detect bank name from folder structure")
                return None
            
            transaction_service = TransactionService(base_path=base_path, bank_name=bank_name)
            # Try to process statements immediately
            transaction_service.process_statements()
        return transaction_service
    except Exception as e:
        print(f"Error initializing transaction service: {str(e)}")
        return None

@api_bp.route('/transactions')
def get_transactions():
    """Get transactions with optional date filtering."""
    service = init_transaction_service()
    if service is None or service.processed_df is None:
        return jsonify({"error": "No data has been processed yet"}), 404
    
    # Convert DataFrame to dict for JSON response, handling NaN values
    df_copy = service.processed_df.copy()
    
    # Get filter parameters
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    description_search = request.args.get('description')
    account_type = request.args.get('account_type')
    category = request.args.get('category')
    show_recent = request.args.get('show_recent', 'false').lower() == 'true'
    
    # Sort by date in descending order (most recent first)
    df_copy['DateTime'] = pd.to_datetime(df_copy['DateTime'])
    df_copy = df_copy.sort_values(by='DateTime', ascending=False)
    
    # Apply date range filtering if parameters are provided
    if start_date:
        start_date = pd.to_datetime(start_date)
        df_copy = df_copy[df_copy['DateTime'] >= start_date]
    
    if end_date:
        end_date = pd.to_datetime(end_date)
        df_copy = df_copy[df_copy['DateTime'] <= end_date]
    
    # If no date filters provided and show_recent is true, show last 3 months
    if not start_date and not end_date and show_recent and not df_copy.empty:
        latest_date = df_copy['DateTime'].max()
        three_months_ago = latest_date - pd.DateOffset(months=3)
        df_copy = df_copy[df_copy['DateTime'] >= three_months_ago]
    
    # Apply description search if provided
    if description_search:
        df_copy = df_copy[df_copy['Details'].str.contains(description_search, case=False, na=False)]
    
    # Apply account type filter if provided
    if account_type:
        df_copy = df_copy[df_copy['Account Type'] == account_type]
    
    # Apply category filter if provided
    if category:
        df_copy = df_copy[df_copy['Classification'] == category]
    
    # Replace NaN values with None for JSON serialization
    df_copy = df_copy.where(pd.notna(df_copy), None)
    
    transactions = df_copy.to_dict(orient='records')
    return jsonify(transactions)

@api_bp.route('/filter-options')
def get_filter_options():
    """Get available options for filters."""
    service = init_transaction_service()
    if service is None or service.processed_df is None:
        return jsonify({"error": "No data has been processed yet"}), 404
    
    df = service.processed_df
    
    # Get unique values for account types and categories
    account_types = sorted(df['Account Type'].unique().tolist())
    categories = sorted(df['Classification'].unique().tolist())
    
    # Remove None/NaN values
    account_types = [str(at) for at in account_types if at is not None and str(at) != 'nan']
    categories = [str(cat) for cat in categories if cat is not None and str(cat) != 'nan']
    
    return jsonify({
        'account_types': account_types,
        'categories': categories
    })

@api_bp.route('/categories')
def get_categories():
    """Get category data including counts, spending, and colors."""
    service = init_transaction_service()
    if service is None or service.processed_df is None:
        return jsonify({"error": "No data has been processed yet"}), 404
    
    category_data = service.get_category_data()
    return jsonify(category_data)

@api_bp.route('/balance-chart')
def get_balance_chart():
    """Get balance chart data."""
    service = init_transaction_service()
    if service is None or service.processed_df is None:
        return jsonify({"error": "No data has been processed yet"}), 404
    
    chart_data = service.get_balance_chart_data()
    return jsonify(chart_data)

@api_bp.route('/pelt-analysis')
def get_pelt_analysis():
    """Get PELT analysis data."""
    service = init_transaction_service()
    if service is None or service.processed_df is None:
        return jsonify({"error": "No data has been processed yet"}), 404
    
    analysis_data = service.get_pelt_analysis_data()
    return jsonify(analysis_data)

@api_bp.route('/monthly-trends')
def get_monthly_trends():
    """Get monthly trends data."""
    service = init_transaction_service()
    if service is None or service.processed_df is None:
        return jsonify({"error": "No data has been processed yet"}), 404
    
    trends_data = service.get_monthly_trends_data()
    return jsonify(trends_data)

@api_bp.route('/merchants')
def get_merchants():
    """Get all merchants."""
    try:
        base_path = Path(current_app.root_path).parent.parent
        merchant_service = MerchantService(base_path=base_path)
        merchants = merchant_service.get_all_merchants()
        
        # Log the response for debugging
        print(f"Merchants API response: {merchants}")
        
        return jsonify({
            "success": True,
            "merchants": merchants,
            "count": len(merchants)
        })
    except Exception as e:
        print(f"Error in get_merchants: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@api_bp.route('/merchants/search')
def search_merchants():
    """Search merchants by name."""
    search_term = request.args.get('q', '')
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    merchants = merchant_service.search_merchants(search_term)
    return jsonify(merchants)

@api_bp.route('/merchants', methods=['POST'])
def add_merchant():
    """Add a new merchant."""
    try:
        data = request.get_json()
        if not data or 'name' not in data or 'category' not in data:
            return jsonify({
                "success": False,
                "error": "Missing required fields"
            }), 400
        
        base_path = Path(current_app.root_path).parent.parent
        
        # Initialize services
        merchant_service = MerchantService(base_path=base_path)
        
        # Initialize transaction service first to ensure it exists
        transaction_service = init_transaction_service()
        if not transaction_service:
            return jsonify({
                "success": False,
                "error": "Could not initialize transaction service"
            }), 500
        
        # Add merchant
        success = merchant_service.add_merchant(data['name'], data['category'])
        
        if success:
            # Force transaction service to reload data
            transaction_service.recategorize_transactions()
            
            return jsonify({
                "success": True,
                "message": "Merchant added successfully",
                "merchant": {
                    "name": data['name'],
                    "category": data['category']
                }
            })
        else:
            return jsonify({
                "success": False,
                "error": "Failed to add merchant"
            }), 500
    except Exception as e:
        print(f"Error in add_merchant: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@api_bp.route('/merchants/<merchant_name>', methods=['DELETE'])
def delete_merchant(merchant_name):
    """Delete a merchant."""
    try:
        base_path = Path(current_app.root_path).parent.parent
        merchant_service = MerchantService(base_path=base_path)
        
        # Get the merchant's category before deleting
        merchants = merchant_service.get_all_merchants()
        merchant = next((m for m in merchants if m['name'].lower() == merchant_name.lower()), None)
        
        if not merchant:
            return jsonify({"error": "Merchant not found"}), 404
            
        # Remove the merchant's pattern from the databank
        if merchant['category'] in merchant_service.databank.get('categories', {}):
            patterns = merchant_service.databank['categories'][merchant['category']]['patterns']
            merchant_service.databank['categories'][merchant['category']]['patterns'] = [
                p for p in patterns if ' '.join(p['terms']).lower() != merchant_name.lower()
            ]
            merchant_service.save_databank()
        
        # Delete from merchant database
        success = merchant_service.merchant_categorizer.delete_merchant(merchant_name)
        
        if success:
            return jsonify({"message": "Merchant deleted successfully"})
        else:
            return jsonify({"error": "Failed to delete merchant"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@api_bp.route('/merchants/alias', methods=['POST'])
def add_alias():
    """Add a merchant alias."""
    data = request.get_json()
    if not data or 'alias' not in data or 'merchant' not in data:
        return jsonify({"error": "Missing required fields"}), 400
    
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    success = merchant_service.add_alias(data['alias'], data['merchant'])
    
    if success:
        return jsonify({"message": "Alias added successfully"})
    else:
        return jsonify({"error": "Failed to add alias"}), 500

@api_bp.route('/merchants/stats')
def get_merchant_stats():
    """Get merchant statistics."""
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    stats = merchant_service.get_merchant_stats()
    return jsonify(stats)

@api_bp.route('/merchants/uncategorized')
def get_uncategorized_merchants():
    """Get uncategorized merchants."""
    page = int(request.args.get('page', 1))
    limit = int(request.args.get('limit', 10))
    
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    merchants = merchant_service.get_uncategorized_merchants(page, limit)
    return jsonify(merchants)

@api_bp.route('/merchants/uncategorized', methods=['POST'])
def categorize_uncategorized_merchant():
    """Categorize an uncategorized merchant."""
    data = request.get_json()
    if not data or 'merchant' not in data or 'category' not in data:
        return jsonify({"error": "Missing required fields"}), 400
    
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    success = merchant_service.categorize_uncategorized_merchant(data['merchant'], data['category'])
    
    if success:
        return jsonify({"message": "Merchant categorized successfully"})
    else:
        return jsonify({"error": "Failed to categorize merchant"}), 500

@api_bp.route('/merchants/has-uncategorized')
def has_uncategorized_merchants():
    """Check if there are any uncategorized merchants."""
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    has_uncategorized = merchant_service.has_uncategorized_merchants()
    return jsonify({"has_uncategorized": has_uncategorized})

@api_bp.route('/reprocess', methods=['POST'])
def reprocess_balances():
    """Reprocess balance/investment calculations without re-parsing any files.
    Use after reclassifying transactions to update running balances."""
    service = init_transaction_service()
    if service is None:
        return jsonify({"error": "No statement reader initialized"}), 400
    try:
        success = service.reprocess_balances()
        if success:
            return jsonify({"success": True, "message": "Balances reprocessed successfully"})
        else:
            return jsonify({"error": "Failed to reprocess balances"}), 500
    except Exception as e:
        return jsonify({"error": f"Failed to reprocess: {str(e)}"}), 500

@api_bp.route('/clear_cache', methods=['POST'])
def clear_cache():
    """Clear the PDF cache."""
    global transaction_service
    service = init_transaction_service()
    if service is None:
        return jsonify({"error": "No statement reader initialized"}), 400
    
    try:
        success = service.clear_cache()
        if success:
            # Reset the transaction service to force reinitialization
            transaction_service = None
            # Also reset the service instance to ensure it's fully cleared
            service.processed_df = None
            # Force a reload of the data
            service = init_transaction_service()
            if service is not None:
                service.process_statements()
            return jsonify({"success": True, "message": "PDF cache cleared successfully and data reloaded"})
        else:
            return jsonify({"error": "Failed to clear cache"}), 500
    except Exception as e:
        return jsonify({"error": f"Failed to clear cache: {str(e)}"}), 500

@api_bp.route('/clear_csv_cache', methods=['POST'])
def clear_csv_cache():
    """Clear only the CSV-derived cache entries and reprocess."""
    service = init_transaction_service()
    if service is None:
        return jsonify({"error": "No statement reader initialized"}), 400
    try:
        success = service.clear_csv_cache()
        if success:
            return jsonify({"success": True, "message": "CSV cache cleared and data reloaded"})
        else:
            return jsonify({"error": "Failed to clear CSV cache"}), 500
    except Exception as e:
        return jsonify({"error": f"Failed to clear CSV cache: {str(e)}"}), 500

@api_bp.route('/merchants/categories')
def get_merchant_categories():
    """Get all available merchant categories."""
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    categories = merchant_service.get_categories()
    return jsonify(categories)

@api_bp.route('/merchants/categories', methods=['POST'])
def add_merchant_category():
    """Add a new merchant category."""
    data = request.get_json()
    if not data or 'name' not in data:
        return jsonify({"error": "Missing category name"}), 400
    
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    
    success = merchant_service.add_category(data['name'])
    
    if success:
        return jsonify({"message": "Category added successfully"})
    else:
        return jsonify({"error": "Category already exists or failed to add"}), 400

@api_bp.route('/merchants/categories/<old_name>', methods=['PUT'])
def rename_merchant_category(old_name):
    """Rename a merchant category."""
    data = request.get_json()
    if not data or 'name' not in data:
        return jsonify({"error": "Missing new category name"}), 400
    
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    
    success = merchant_service.rename_category(old_name, data['name'])
    
    if success:
        return jsonify({"message": "Category renamed successfully"})
    else:
        return jsonify({"error": "Category not found or new name already exists"}), 400

@api_bp.route('/merchants/categories/<name>', methods=['DELETE'])
def delete_merchant_category(name):
    """Delete a merchant category."""
    base_path = Path(current_app.root_path).parent.parent
    merchant_service = MerchantService(base_path=base_path)
    
    success = merchant_service.delete_category(name)
    
    if success:
        return jsonify({"message": "Category deleted successfully"})
    else:
        return jsonify({"error": "Category not found or failed to delete"}), 400

@api_bp.route('/merchants/categories/color', methods=['POST'])
def update_category_color():
    """Update a category's color."""
    try:
        data = request.get_json()
        if not data or 'name' not in data or 'color' not in data:
            return jsonify({
                "success": False,
                "error": "Missing required fields: name and color"
            }), 400
        
        category_name = data['name']
        color = data['color']
        
        # Validate color format
        if not color.startswith('#') or len(color) != 7:
            return jsonify({
                "success": False,
                "error": "Invalid color format. Must be a hex color (e.g., #FF0000)"
            }), 400
        
        # Update the color in our central storage
        from ..constants.categories import update_category_color
        success = update_category_color(category_name, color)
        if not success:
            return jsonify({
                "success": False,
                "error": f"Failed to update color for category {category_name}"
            }), 500
        
        return jsonify({
            "success": True,
            "category": category_name,
            "color": color
        })
    except Exception as e:
        print(f"Error updating category color: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@api_bp.route('/transactions/manual-category', methods=['POST'])
def set_manual_category():
    """Set a manual category for a specific transaction."""
    try:
        data = request.get_json()
        if not data or 'transaction_id' not in data or 'category' not in data:
            return jsonify({
                "success": False,
                "error": "Missing required fields: transaction_id, category"
            }), 400
        
        base_path = Path(current_app.root_path).parent.parent
        transaction_service = init_transaction_service()
        
        if not transaction_service:
            return jsonify({
                "success": False,
                "error": "Could not initialize transaction service"
            }), 500
        
        success = transaction_service.set_manual_category(
            data['transaction_id'], data['category'],
            data.get('details'), data.get('account_type'), data.get('account_name'))
        
        if success:
            return jsonify({
                "success": True,
                "message": "Manual category set successfully"
            })
        else:
            return jsonify({
                "success": False,
                "error": "Failed to set manual category"
            }), 500
    except Exception as e:
        print(f"Error in set_manual_category: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@api_bp.route('/transactions/manual-category', methods=['DELETE'])
def remove_manual_category():
    """Remove a manual category for a specific transaction."""
    try:
        data = request.get_json()
        if not data or 'transaction_id' not in data:
            return jsonify({
                "success": False,
                "error": "Missing required field: transaction_id"
            }), 400
        
        base_path = Path(current_app.root_path).parent.parent
        transaction_service = init_transaction_service()
        
        if not transaction_service:
            return jsonify({
                "success": False,
                "error": "Could not initialize transaction service"
            }), 500
        
        success = transaction_service.remove_manual_category(
            data['transaction_id'], data.get('details'), data.get('account_type'), data.get('account_name'))
        
        if success:
            return jsonify({
                "success": True,
                "message": "Manual category removed successfully"
            })
        else:
            return jsonify({
                "success": False,
                "error": "Failed to remove manual category"
            }), 500
    except Exception as e:
        print(f"Error in remove_manual_category: {str(e)}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500 

@api_bp.route('/spending-trends')
def get_spending_trends():
    """Get spending trends data with configurable time and group ranges."""
    service = init_transaction_service()
    if service is None or service.processed_df is None:
        return jsonify({"error": "No data has been processed yet"}), 404

    # Get parameters
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    group_range = request.args.get('group_range', 'month')  # month, quarter, year
    categories = request.args.getlist('categories')  # Get list of selected categories
    # Declared vacations, so spending on those days can be shown apart
    vacations = None
    vacations_path = _vacations_path()
    if vacations_path.exists():
        with open(vacations_path, 'r') as f:
            vacations = json.load(f)

    trends_data = service.get_spending_trends_data(start_date, end_date, group_range, categories, vacations)
    return jsonify(trends_data)

def _budgets_path() -> Path:
    """Path of the JSON file that stores per-category monthly budgets."""
    base_path = Path(current_app.root_path).parent.parent
    return base_path / 'cached_data' / 'budgets.json'

@api_bp.route('/budgets')
def get_budgets():
    """Get per-category monthly budget targets."""
    try:
        budgets_path = _budgets_path()
        if budgets_path.exists():
            with open(budgets_path, 'r') as f:
                content = f.read().strip()
                return jsonify(json.loads(content) if content else {})
        return jsonify({})
    except Exception as e:
        return jsonify({"error": f"Failed to load budgets: {str(e)}"}), 500

@api_bp.route('/budgets', methods=['POST'])
def save_budgets():
    """Save per-category monthly budget targets. Body: {category: amount, ...}.
    Categories with empty/zero/invalid amounts are dropped."""
    try:
        data = request.get_json()
        if not isinstance(data, dict):
            return jsonify({"error": "Expected a JSON object of {category: amount}"}), 400
        clean = {}
        for category, amount in data.items():
            try:
                value = float(amount)
            except (TypeError, ValueError):
                continue
            if value > 0:
                clean[str(category)] = round(value, 2)
        budgets_path = _budgets_path()
        budgets_path.parent.mkdir(parents=True, exist_ok=True)
        with open(budgets_path, 'w') as f:
            json.dump(clean, f, indent=2)
        return jsonify({"success": True, "budgets": clean})
    except Exception as e:
        return jsonify({"error": f"Failed to save budgets: {str(e)}"}), 500

def _vacations_path() -> Path:
    """Path of the JSON file that stores user-declared vacation date ranges."""
    base_path = Path(current_app.root_path).parent.parent
    return base_path / 'cached_data' / 'vacations.json'

@api_bp.route('/vacations')
def get_vacations():
    """Get declared vacations: [{start, end, label}, ...] with ISO dates."""
    try:
        vacations_path = _vacations_path()
        if vacations_path.exists():
            with open(vacations_path, 'r') as f:
                content = f.read().strip()
                return jsonify(json.loads(content) if content else [])
        return jsonify([])
    except Exception as e:
        return jsonify({"error": f"Failed to load vacations: {str(e)}"}), 500

@api_bp.route('/vacations', methods=['POST'])
def save_vacations():
    """Save the full list of vacations. Body: [{start, end, label}, ...].

    Dates must be ISO (YYYY-MM-DD) and end must not precede start; entries that
    fail either check are dropped. Results are sorted newest first.
    """
    from datetime import datetime as _dt
    try:
        data = request.get_json()
        if not isinstance(data, list):
            return jsonify({"error": "Expected a JSON array of vacations"}), 400
        clean = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            try:
                start = _dt.strptime(str(entry.get('start', '')).strip(), '%Y-%m-%d').date()
                end = _dt.strptime(str(entry.get('end', '')).strip(), '%Y-%m-%d').date()
            except (TypeError, ValueError):
                continue
            if end < start:
                continue
            label = str(entry.get('label', '')).strip()[:60]
            clean.append({
                "start": start.isoformat(),
                "end": end.isoformat(),
                "label": label,
            })
        clean.sort(key=lambda v: v['start'], reverse=True)
        vacations_path = _vacations_path()
        vacations_path.parent.mkdir(parents=True, exist_ok=True)
        with open(vacations_path, 'w') as f:
            json.dump(clean, f, indent=2)
        return jsonify({"success": True, "vacations": clean})
    except Exception as e:
        return jsonify({"error": f"Failed to save vacations: {str(e)}"}), 500

def _recurring_labels_path() -> Path:
    """Path of the JSON file that stores whether each payee is an expected regular charge."""
    base_path = Path(current_app.root_path).parent.parent
    return base_path / 'cached_data' / 'recurring_labels.json'

RECURRING_LABELS = ('regular', 'not_regular')

@api_bp.route('/recurring-labels')
def get_recurring_labels():
    """Get payee labels: {payee_key: "regular" | "not_regular"}."""
    try:
        labels_path = _recurring_labels_path()
        if labels_path.exists():
            with open(labels_path, 'r') as f:
                content = f.read().strip()
                return jsonify(json.loads(content) if content else {})
        return jsonify({})
    except Exception as e:
        return jsonify({"error": f"Failed to load recurring labels: {str(e)}"}), 500

@api_bp.route('/recurring-labels', methods=['POST'])
def save_recurring_label():
    """Set or clear one payee's label. Body: {key, label}; a null label clears it."""
    try:
        data = request.get_json()
        if not isinstance(data, dict):
            return jsonify({"error": "Expected a JSON object"}), 400
        key = str(data.get('key', '')).strip()[:80]
        label = data.get('label')
        if not key:
            return jsonify({"error": "Missing payee key"}), 400
        if label is not None and label not in RECURRING_LABELS:
            return jsonify({"error": f"Label must be one of {', '.join(RECURRING_LABELS)} or null"}), 400
        labels_path = _recurring_labels_path()
        labels = {}
        if labels_path.exists():
            with open(labels_path, 'r') as f:
                content = f.read().strip()
                labels = json.loads(content) if content else {}
        if label is None:
            labels.pop(key, None)
        else:
            labels[key] = label
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        with open(labels_path, 'w') as f:
            json.dump(labels, f, indent=2, sort_keys=True)
        return jsonify({"success": True, "labels": labels})
    except Exception as e:
        return jsonify({"error": f"Failed to save recurring label: {str(e)}"}), 500

def _goals_path() -> Path:
    """Path of the JSON file that stores user-defined savings goals."""
    base_path = Path(current_app.root_path).parent.parent
    return base_path / 'cached_data' / 'goals.json'

@api_bp.route('/goals')
def get_goals():
    """Get user-defined savings goals: [{name, target, saved}, ...]."""
    try:
        goals_path = _goals_path()
        if goals_path.exists():
            with open(goals_path, 'r') as f:
                content = f.read().strip()
                return jsonify(json.loads(content) if content else [])
        return jsonify([])
    except Exception as e:
        return jsonify({"error": f"Failed to load goals: {str(e)}"}), 500

@api_bp.route('/goals', methods=['POST'])
def save_goals():
    """Save the full list of savings goals. Body: [{name, target, saved}, ...].
    Entries with an empty name or a non-positive target are dropped."""
    try:
        data = request.get_json()
        if not isinstance(data, list):
            return jsonify({"error": "Expected a JSON array of goals"}), 400
        clean = []
        for goal in data:
            if not isinstance(goal, dict):
                continue
            name = str(goal.get('name', '')).strip()
            try:
                target = float(goal.get('target', 0))
                saved = float(goal.get('saved', 0))
            except (TypeError, ValueError):
                continue
            if name and target > 0:
                clean.append({"name": name[:60], "target": round(target, 2), "saved": round(max(saved, 0), 2)})
        goals_path = _goals_path()
        goals_path.parent.mkdir(parents=True, exist_ok=True)
        with open(goals_path, 'w') as f:
            json.dump(clean, f, indent=2)
        return jsonify({"success": True, "goals": clean})
    except Exception as e:
        return jsonify({"error": f"Failed to save goals: {str(e)}"}), 500
