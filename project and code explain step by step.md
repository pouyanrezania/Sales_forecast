# Project and Code Explain Step by Step

This document describes the project workflow and explains the code in the repository. Line numbers refer to the linked source files. For multiline statements, the explanation should be read together with the surrounding lines.

## Project overview

I combined order and item records, made weekly sales totals, and evaluated rolling one-week-ahead forecasts against a four-week average.

## Main technical decision

I shifted lagged features before predicting so a week could not use its own sales. The final-delivery filter is retrospective and can introduce hindsight bias.

## Project workflow

1. Read Olist order and item data, joining on `order_id` so each item price contributes once.
2. Restrict the first experiment to eventually delivered orders and aggregate item value by Sunday-ending purchase week.
3. Build `previous` and `mean4` using shifted sales so the target week is excluded from its predictors.
4. For each of the final 12 weeks, refit the regression on earlier weeks and make one forecast.
5. Compare regression MAE with the four-week-average baseline using the same weeks.
6. Use `snapshot.py` to check how much value was actually known by each Sunday; report the hindsight limitation.

## Key code decisions

- `validate="one_to_many"`: One order can contain several items. This check catches a join structure that would unexpectedly multiply item rows.
- `sales.shift(1).rolling(4).mean()`: The shift comes before the rolling mean, so the four-week feature does not include the week being forecast.
- `history.index[-12:]`: The final 12 observed weeks are used for sequential backtesting rather than mixing dates randomly.
- `history.index < week`: Only earlier weeks are allowed into the regression fit for this prediction.
- `mean_absolute_error`: MAE expresses average absolute weekly error in the same units as sales.
- `data["known"]`: The snapshot calculation separates amounts delivered by the week cutoff from eventual delivery totals.

## Main source file: `sales_forecast.py`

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
| 8 | `from sklearn.metrics import mean_absolute_error` | MAE expresses average absolute weekly error in the same units as sales. |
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
| 23 | `    sales = orders.merge(items, on="order_id", validate="one_to_many")` | One order can contain several items. This check catches a join structure that would unexpectedly multiply item rows. |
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
| 42 | `        "mean4": sales.shift(1).rolling(4).mean(),` | The shift comes before the rolling mean, so the four-week feature does not include the week being forecast. |
| 43 | `    }` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 44 | `).dropna()` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 45 | `rows = []` | Assigns the expression [] to rows; this prepares a value used by the next analysis step. |
| 46 | `# Move ahead one week and fit again.` | Documents the reason for the next operation:  |
| 47 | `for week in history.index[-12:]:` | The final 12 observed weeks are used for sequential backtesting rather than mixing dates randomly. |
| 48 | `    train = history.loc[history.index &lt; week]` | Only earlier weeks are allowed into the regression fit for this prediction. |
| 49 | `    x = ["previous", "mean4"]` | Assigns the expression ["previous", "mean4"] to x; this prepares a value used by the next analysis step. |
| 50 | `    model = LinearRegression().fit(train[x], train.sales)` | Assigns the expression LinearRegression().fit(train[x], train.sales) to model; this prepares a value used by the next analysis step. |
| 51 | `    prediction = model.predict(history.loc[[week], x])[0]` | Generates model predictions and stores them in prediction for evaluation. |
| 52 | `    rows.append([week, sales.loc[week], history.at[week, "mean4"], prediction])` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 53 | `result = pd.DataFrame(` | Creates a structured pandas table called result to organize features or results. |
| 54 | `    rows, columns=["week_end", "actual", "four_week_average", "regression"]` | This line contributes rows, columns=["week_end", "actual", "four_week_average", "regression"] to the surrounding operation; The code shows it together with the preceding and following lines. |
| 55 | `)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 56 | `result.to_csv(root / "forecast.csv", index=False, float_format="%.2f")` | Exports the result results to CSV so they can be reviewed independently of the code. |
| 57 | `for name in ["four_week_average", "regression"]:` | Loops over ["four_week_average", "regression"], assigning each item to name so the same operation runs for every item. |
| 58 | `    print(name, round(mean_absolute_error(result.actual, result[name]), 2))` | MAE expresses average absolute weekly error in the same units as sales. |
| 59 | `print(` | Prints a check or result so I can inspect what the run produced. |
| 60 | `    "Weeks:",` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 61 | `    len(sales),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 62 | `    "Largest miss:",` | Specifies a named input field, output column, option, or text value used by the surrounding statement. |
| 63 | `    result.loc[(result.actual - result.regression).abs().idxmax()].to_dict(),` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 64 | `)` | Closes or separates the multiline expression begun above; it does not run a separate analysis step. |
| 65 | ` ` | Blank line separating logical steps for readability. |


## Supporting Python and SQL files

## [snapshot.py](snapshot.py)

This file contributes to data preparation, calculation, validation, or reporting. The explanations follow the source line numbers.

| Line | Actual code | Why this step is here |
|---:|---|---|
| 1 | `"""Compare weekly order value with the amount already delivered by Sunday."""` | Documents the script or function's purpose. |
| 2 | ` ` | Spacing separates the next logical step. |
| 3 | `from pathlib import Path` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 4 | `from zipfile import ZipFile` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 5 | `import sys` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 6 | `import pandas as pd` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 7 | `from sklearn.linear_model import LinearRegression` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 8 | `from sklearn.metrics import mean_absolute_error` | MAE expresses average absolute weekly error in the same units as sales. |
| 9 | ` ` | Spacing separates the next logical step. |
| 10 | `folder = Path(__file__).resolve().parent` | Stores an intermediate value or configuration that the following code uses. |
| 11 | ` ` | Spacing separates the next logical step. |
| 12 | ` ` | Spacing separates the next logical step. |
| 13 | `def weekly(path):` | Defines a reusable function to keep this part of the analysis separate. |
| 14 | `    with ZipFile(path) as z:` | Opens a managed file, database, or archive context so resources are closed correctly. |
| 15 | `        orders = pd.read_csv(` | Reads selected source records into a structured format for analysis. |
| 16 | `            z.open("olist_orders_dataset.csv"),` | Adds an argument or field to the multiline expression immediately above. |
| 17 | `            usecols=[` | Continues the surrounding function, data definition, or expression; read it together with adjacent lines. |
| 18 | `                "order_id",` | Adds an argument or field to the multiline expression immediately above. |
| 19 | `                "order_purchase_timestamp",` | Adds an argument or field to the multiline expression immediately above. |
| 20 | `                "order_delivered_customer_date",` | Adds an argument or field to the multiline expression immediately above. |
| 21 | `            ],` | Closes the list, function call, or mapping begun on earlier lines. |
| 22 | `        )` | Closes the list, function call, or mapping begun on earlier lines. |
| 23 | `        items = pd.read_csv(` | Reads selected source records into a structured format for analysis. |
| 24 | `            z.open("olist_order_items_dataset.csv"), usecols=["order_id", "price"]` | Continues the surrounding function, data definition, or expression; read it together with adjacent lines. |
| 25 | `        )` | Closes the list, function call, or mapping begun on earlier lines. |
| 26 | `    items["gross"] = (items.price * 100).round().astype(int)` | Controls numerical precision, which is important for financial amounts. |
| 27 | `    bills = items.groupby("order_id").gross.sum()` | Aggregates detailed records to the time period or business group needed by the question. |
| 28 | `    data = orders.join(bills, on="order_id", how="inner", validate="one_to_one")` | Combines tables; I check the join keys to avoid counting the same transaction more than once. |
| 29 | `    data["day"] = pd.to_datetime(data.order_purchase_timestamp)` | Converts dates into a consistent time format for grouping or cutoff checks. |
| 30 | `    delivered = pd.to_datetime(data.order_delivered_customer_date)` | Converts dates into a consistent time format for grouping or cutoff checks. |
| 31 | `    # Stop each week at the start of the next Monday.` | Explains the reason for the next data-processing step. |
| 32 | `    cutoff = data.day.dt.to_period("W-SUN").dt.end_time` | Converts dates into a consistent time format for grouping or cutoff checks. |
| 33 | `    data["known"] = data.gross.where(delivered &lt;= cutoff, 0)` | The snapshot calculation separates amounts delivered by the week cutoff from eventual delivery totals. |
| 34 | `    data["final"] = data.gross.where(delivered.notna(), 0)` | Handles missing observations explicitly rather than treating missing values as real zeroes. |
| 35 | `    totals = data.resample("W-SUN", on="day")[["gross", "known", "final"]].sum()` | Aggregates detailed records to the time period or business group needed by the question. |
| 36 | `    return totals.loc["2017-01-08":"2018-08-26"] / 100` | Sends the prepared data or calculated result back to the calling code. |
| 37 | ` ` | Spacing separates the next logical step. |
| 38 | ` ` | Spacing separates the next logical step. |
| 39 | `if len(sys.argv) &gt; 1:` | Checks a condition before choosing which code path to run. |
| 40 | `    values = weekly(sys.argv[1])` | Stores an intermediate value or configuration that the following code uses. |
| 41 | `    values.to_csv(folder / "snapshots.csv", float_format="%.2f")` | Saves results so someone can inspect the output without rerunning every step. |
| 42 | `else:` | Continues the surrounding function, data definition, or expression; read it together with adjacent lines. |
| 43 | `    values = pd.read_csv(folder / "snapshots.csv", index_col="day", parse_dates=True)` | Reads selected source records into a structured format for analysis. |
| 44 | `assert len(values) == 86` | Checks an expected property and stops if the data or result is inconsistent. |
| 45 | `assert (values.known &lt;= values.final).all() and (values.final &lt;= values.gross).all()` | Checks an expected property and stops if the data or result is inconsistent. |
| 46 | `assert values.index.equals(pd.date_range("2017-01-08", periods=86, freq="W-SUN"))` | Checks an expected property and stops if the data or result is inconsistent. |
| 47 | `# Forecast gross item value at purchase, before cancellations or returns.` | Explains the reason for the next data-processing step. |
| 48 | `target = values.gross` | Stores an intermediate value or configuration that the following code uses. |
| 49 | `predictions = pd.DataFrame({"actual": target.iloc[-12:]})` | Creates a table for intermediate features or the final report. |
| 50 | `predictions["average"] = target.shift(1).rolling(4).mean().iloc[-12:]` | Builds a past-only or rolling-window feature; this helps avoid future information leakage. |
| 51 | `for name in ["gross", "known", "final"]:` | Repeats the same operation for each table, record, model, or reporting group. |
| 52 | `    last = values[name].shift(1)` | Builds a past-only or rolling-window feature; this helps avoid future information leakage. |
| 53 | `    x = pd.DataFrame({"last": last, "average": last.rolling(4).mean()}).dropna()` | Builds a past-only or rolling-window feature; this helps avoid future information leakage. |
| 54 | `    for week in predictions.index:` | Repeats the same operation for each table, record, model, or reporting group. |
| 55 | `        train = x[x.index &lt; week]` | Stores an intermediate value or configuration that the following code uses. |
| 56 | `        model = LinearRegression().fit(train, target.loc[train.index])` | Fits the method on the supplied data; for forecasting, training and testing must stay separate. |
| 57 | `        predictions.loc[week, name] = model.predict(x.loc[[week]])[0]` | Produces predictions that can be compared with observed values. |
| 58 | `predictions.columns = [` | Stores an intermediate value or configuration that the following code uses. |
| 59 | `    "actual",` | Adds an argument or field to the multiline expression immediately above. |
| 60 | `    "average",` | Adds an argument or field to the multiline expression immediately above. |
| 61 | `    "gross_lags",` | Adds an argument or field to the multiline expression immediately above. |
| 62 | `    "same_week_delivery",` | Adds an argument or field to the multiline expression immediately above. |
| 63 | `    "hindsight",` | Adds an argument or field to the multiline expression immediately above. |
| 64 | `]` | Closes the list, function call, or mapping begun on earlier lines. |
| 65 | `predictions.to_csv(folder / "comparison.csv", float_format="%.2f")` | Saves results so someone can inspect the output without rerunning every step. |
| 66 | `for name in predictions.columns[1:]:` | Repeats the same operation for each table, record, model, or reporting group. |
| 67 | `    print(name, round(mean_absolute_error(predictions.actual, predictions[name]), 2))` | MAE expresses average absolute weekly error in the same units as sales. |
| 68 | `print(` | Continues the surrounding function, data definition, or expression; read it together with adjacent lines. |
| 69 | `    "Delivered by Sunday as share of eventual value:",` | Adds an argument or field to the multiline expression immediately above. |
| 70 | `    values.known.sum() / values.final.sum(),` | Adds an argument or field to the multiline expression immediately above. |
| 71 | `)` | Closes the list, function call, or mapping begun on earlier lines. |
| 72 | ` ` | Spacing separates the next logical step. |



## Notes on interpretation

The code explanations describe the implementation, not proof of model generalization or business impact. Results should be interpreted using the documented data sources, validation approach, and limitations in [README](README.md).
