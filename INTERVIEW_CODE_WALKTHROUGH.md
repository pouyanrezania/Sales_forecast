# Interview walkthrough and line-by-line code guide

This guide explains the **current code in [sales_forecast.py](sales_forecast.py)**. It is written in first person so I can practice explaining my decisions in a job interview. The code comments and line references describe the repository version reviewed for this guide; they are not a claim that every experiment was done in this exact order.

## How I would explain the project in an interview

**Question: What problem were you trying to solve?**

I combined order and item records, made weekly sales totals, and evaluated rolling one-week-ahead forecasts against a four-week average.

**Question: What was the most important design decision?**

I shifted lagged features before predicting so a week could not use its own sales. The final-delivery filter is retrospective and can introduce hindsight bias.

**Question: How did you work through it, step by step?**

1. I identified the business question and checked which dataset fields could answer it.
2. I read and prepared the records, paying attention to missing values, dates, joins and possible leakage.
3. I created features or SQL summaries using the code linked below.
4. I chose a simple comparison or baseline before interpreting the more complex method.
5. I evaluated results with the metric that matches the business question.
6. I checked limitations and saved results so another person could review them.

**Question: What would you improve next?**

I would test the approach on newer and more varied data, add checks for unusual inputs, and compare the practical cost of mistakes before recommending operational use.

## Code walkthrough: `sales_forecast.py`

The table follows the actual file **line by line**, including imports, comments and lines that continue a longer expression. For multiline Python statements, read adjacent rows together. Explanations describe what the code does and why that operation belongs in the analysis.

| Line | Code | What it does and why I used it |
|---:|---|---|
| 1 | `"""Evaluate weekly sales forecasts in purchase-date order."""` | Module or function description, included to explain the purpose of this code. |
| 2 | ` ` | Blank line separating logical steps for readability. |
| 3 | `from pathlib import Path` | Imports Path from pathlib so this script can use those functions or models. |
| 4 | `import sys` | Imports sys for the data-processing or program operations used below. |
| 5 | `import zipfile` | Imports zipfile for the data-processing or program operations used below. |
| 6 | `import pandas as pd` | Imports pandas as pd for the data-processing or program operations used below. |
| 7 | `from sklearn.linear_model import LinearRegression` | Imports LinearRegression from sklearn.linear_model so this script can use those functions or models. |
| 8 | `from sklearn.metrics import mean_absolute_error` | Imports mean_absolute_error from sklearn.metrics so this script can use those functions or models. |
| 9 | ` ` | Blank line separating logical steps for readability. |
| 10 | `root = Path(__file__).resolve().parent` | Assigns the expression Path(__file__).resolve().parent to root; this prepares a value used by the next analysis step. |
| 11 | ` ` | Blank line separating logical steps for readability. |
| 12 | ` ` | Blank line separating logical steps for readability. |
| 13 | `def weekly_sales(path):` | Starts the weekly_sales helper function; its following indented lines implement this step. |
| 14 | `    with zipfile.ZipFile(path) as z:` | Opens a managed context for zipfile.ZipFile(path) as z; Python closes or cleans it up when the block ends. |
| 15 | `        orders = pd.read_csv(` | Reads the specified CSV into orders for analysis. |
| 16 | `            z.open("olist_orders_dataset.csv"),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 17 | `            usecols=["order_id", "order_status", "order_purchase_timestamp"],` | Assigns the expression ["order_id", "order_status", "order_purchase_timestamp"], to usecols; this prepares a value used by the next analysis step. |
| 18 | `        )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 19 | `        items = pd.read_csv(` | Reads the specified CSV into items for analysis. |
| 20 | `            z.open("olist_order_items_dataset.csv"), usecols=["order_id", "price"]` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 21 | `        )` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 22 | `    # Count the value of items once, even when an order has multiple items.` | Documents the reason for the next operation:  |
| 23 | `    sales = orders.merge(items, on="order_id", validate="one_to_many")` | Joins related records and saves them in sales; join keys and cardinality matter to avoid duplicated counts. |
| 24 | `    sales = sales[sales.order_status == "delivered"].copy()` | Assigns the expression sales[sales.order_status == "delivered"].copy() to sales; this prepares a value used by the next analysis step. |
| 25 | `    sales["day"] = pd.to_datetime(sales.order_purchase_timestamp)` | Creates or updates column "day" in sales using pd.to_datetime(sales.order_purchase_timestamp). |
| 26 | `    weekly = sales.resample("W-SUN", on="day").price.sum()` | Assigns the expression sales.resample("W-SUN", on="day").price.sum() to weekly; this prepares a value used by the next analysis step. |
| 27 | `    return weekly.loc["2017-01-08":"2018-08-26"].round(2).rename("sales")` | Returns weekly.loc["2017-01-08":"2018-08-26"].round(2).rename("sales") to the caller as the result of this helper. |
| 28 | ` ` | Blank line separating logical steps for readability. |
| 29 | ` ` | Blank line separating logical steps for readability. |
| 30 | `if len(sys.argv) &gt; 1:` | Checks len(sys.argv) > 1; the following indented lines run only when the condition is true. |
| 31 | `    sales = weekly_sales(sys.argv[1])` | Assigns the expression weekly_sales(sys.argv[1]) to sales; this prepares a value used by the next analysis step. |
| 32 | `    sales.to_csv(root / "weekly.csv")` | Exports the sales results to CSV so they can be reviewed independently of the code. |
| 33 | `else:` | Handles the alternative case when the preceding condition is false. |
| 34 | `    sales = pd.read_csv(root / "weekly.csv", index_col="day", parse_dates=True).sales` | Reads the specified CSV into sales for analysis. |
| 35 | `assert sales.index.to_series().diff().dropna().eq(pd.Timedelta(days=7)).all()` | Checks sales.index.to_series().diff().dropna().eq(pd.Timedelta(days=7)).all() to catch an unexpected data or pipeline condition early. |
| 36 | ` ` | Blank line separating logical steps for readability. |
| 37 | `# Only completed weeks can go into the forecast.` | Documents the reason for the next operation:  |
| 38 | `history = pd.DataFrame(` | Creates a structured pandas table called history to organize features or results. |
| 39 | `    {` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 40 | `        "sales": sales,` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 41 | `        "previous": sales.shift(1),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 42 | `        "mean4": sales.shift(1).rolling(4).mean(),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 43 | `    }` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 44 | `).dropna()` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 45 | `rows = []` | Assigns the expression [] to rows; this prepares a value used by the next analysis step. |
| 46 | `# Move ahead one week and fit again.` | Documents the reason for the next operation:  |
| 47 | `for week in history.index[-12:]:` | Loops over history.index[-12:], assigning each item to week so the same operation runs for every item. |
| 48 | `    train = history.loc[history.index &lt; week]` | Assigns the expression history.loc[history.index < week] to train; this prepares a value used by the next analysis step. |
| 49 | `    x = ["previous", "mean4"]` | Assigns the expression ["previous", "mean4"] to x; this prepares a value used by the next analysis step. |
| 50 | `    model = LinearRegression().fit(train[x], train.sales)` | Assigns the expression LinearRegression().fit(train[x], train.sales) to model; this prepares a value used by the next analysis step. |
| 51 | `    prediction = model.predict(history.loc[[week], x])[0]` | Generates model predictions and stores them in prediction for evaluation. |
| 52 | `    rows.append([week, sales.loc[week], history.at[week, "mean4"], prediction])` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 53 | `result = pd.DataFrame(` | Creates a structured pandas table called result to organize features or results. |
| 54 | `    rows, columns=["week_end", "actual", "four_week_average", "regression"]` | This line contributes rows, columns=["week_end", "actual", "four_week_average", "regression"] to the surrounding operation; I would explain it together with the preceding and following lines. |
| 55 | `)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 56 | `result.to_csv(root / "forecast.csv", index=False, float_format="%.2f")` | Exports the result results to CSV so they can be reviewed independently of the code. |
| 57 | `for name in ["four_week_average", "regression"]:` | Loops over ["four_week_average", "regression"], assigning each item to name so the same operation runs for every item. |
| 58 | `    print(name, round(mean_absolute_error(result.actual, result[name]), 2))` | Prints a check or result so I can inspect what the run produced. |
| 59 | `print(` | Prints a check or result so I can inspect what the run produced. |
| 60 | `    "Weeks:",` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 61 | `    len(sales),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 62 | `    "Largest miss:",` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 63 | `    result.loc[(result.actual - result.regression).abs().idxmax()].to_dict(),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 64 | `)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 65 | ` ` | Blank line separating logical steps for readability. |

## Files to open during an interview

- [Main script](sales_forecast.py) — point to the exact operation while explaining it.
- [README](README.md) — discuss the measured outcomes and limitations.

**Important:** This guide documents the current main Python script. Other scripts, SQL, notebooks and dashboards in this repository may have additional implementation details; they are not covered line by line here.
