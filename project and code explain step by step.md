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

The table follows the source file in order and keeps the original line numbers. Empty lines and closing punctuation are omitted; read multiline expressions together.

| Line | Code | What it does and why I used it |
|---:|---|---|
| 1 | `"""Evaluate weekly sales forecasts in purchase-date order."""` | States the purpose of this script or function for readers of the source. |
| 3 | `from pathlib import Path` | Makes Path available from pathlib for the operations in this script. |
| 4 | `import sys` | Makes sys available from the installed Python package for the operations in this script. |
| 5 | `import zipfile` | Makes zipfile available from the installed Python package for the operations in this script. |
| 6 | `import pandas as pd` | Makes pandas as pd available from the installed Python package for the operations in this script. |
| 7 | `from sklearn.linear_model import LinearRegression` | Makes LinearRegression available from sklearn.linear_model for the operations in this script. |
| 8 | `from sklearn.metrics import mean_absolute_error` | Compares average absolute sales errors on the same held-out weeks. |
| 10 | `root = Path(__file__).resolve().parent` | Stores Path(__file__).resolve().parent in root; this value is used by the following analysis step. |
| 13 | `def weekly_sales(path):` | Defines weekly_sales as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 14 | `    with zipfile.ZipFile(path) as z:` | Uses a context manager for zipfile.ZipFile(path) as z so the file or database resource is released after this block. |
| 15 | `        orders = pd.read_csv(` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 16 | `            z.open("olist_orders_dataset.csv"),` | Supplies z.open("olist_orders_dataset.csv") as an argument or value in the surrounding multiline operation. |
| 17 | `            usecols=["order_id", "order_status", "order_purchase_timestamp"],` | Stores ["order_id", "order_status", "order_purchase_timestamp"], in usecols; this value is used by the following analysis step. |
| 19 | `        items = pd.read_csv(` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 20 | `            z.open("olist_order_items_dataset.csv"), usecols=["order_id", "price"]` | Executes or configures z.open("olist_order_items_dataset.csv"), usecols=["order_id", "price"] within the current processing step. |
| 22 | `    # Count the value of items once, even when an order has multiple items.` | Count the value of items once, even when an order has multiple items. This documents the choice immediately below. |
| 23 | `    sales = orders.merge(items, on="order_id", validate="one_to_many")` | Checks that an order can have several items without multiplying an item unexpectedly. |
| 24 | `    sales = sales[sales.order_status == "delivered"].copy()` | Restricts the retrospective sales target to orders eventually delivered; this information was not necessarily available at purchase time. |
| 25 | `    sales["day"] = pd.to_datetime(sales.order_purchase_timestamp)` | Parses dates into a consistent datetime type for cutoff and grouping calculations. |
| 26 | `    weekly = sales.resample("W-SUN", on="day").price.sum()` | Combines purchase amounts into weeks ending Sunday, matching the forecasting interval. |
| 27 | `    return weekly.loc["2017-01-08":"2018-08-26"].round(2).rename("sales")` | Returns weekly.loc["2017-01-08":"2018-08-26"].round(2).rename("sales") to the caller rather than storing it in a global variable. |
| 30 | `if len(sys.argv) &gt; 1:` | Runs the following block only when len(sys.argv) > 1 is true. |
| 31 | `    sales = weekly_sales(sys.argv[1])` | Stores weekly_sales(sys.argv[1]) in sales; this value is used by the following analysis step. |
| 32 | `    sales.to_csv(root / "weekly.csv")` | Exports the resulting table as CSV so the calculation can be checked independently. |
| 33 | `else:` | Handles the alternative branch of the preceding condition. |
| 34 | `    sales = pd.read_csv(root / "weekly.csv", index_col="day", parse_dates=True).sales` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 35 | `assert sales.index.to_series().diff().dropna().eq(pd.Timedelta(days=7)).all()` | Fails early if sales.index.to_series().diff().dropna().eq(pd.Timedelta(days=7)).all() is false, preventing an unexpected input from silently reaching the report. |
| 37 | `# Only completed weeks can go into the forecast.` | Only completed weeks can go into the forecast. This documents the choice immediately below. |
| 38 | `history = pd.DataFrame(` | Constructs a table of intermediate features or reported results. |
| 39 | `    {` | Executes or configures { within the current processing step. |
| 40 | `        "sales": sales,` | Specifies "sales": sales as an input field, configuration value, or output label for the surrounding statement. |
| 41 | `        "previous": sales.shift(1),` | Builds a lag or rolling feature; the time direction matters to avoid leakage. |
| 42 | `        "mean4": sales.shift(1).rolling(4).mean(),` | Calculates the prior four completed weeks' mean without including the target week. |
| 44 | `).dropna()` | Removes rows with missing required fields before fitting or evaluation. |
| 45 | `rows = []` | Stores [] in rows; this value is used by the following analysis step. |
| 46 | `# Move ahead one week and fit again.` | Move ahead one week and fit again. This documents the choice immediately below. |
| 47 | `for week in history.index[-12:]:` | Uses the last 12 weeks as sequential test targets. |
| 48 | `    train = history.loc[history.index &lt; week]` | Refits on dates earlier than the forecast week so the target does not leak into training. |
| 49 | `    x = ["previous", "mean4"]` | Stores ["previous", "mean4"] in x; this value is used by the following analysis step. |
| 50 | `    model = LinearRegression().fit(train[x], train.sales)` | Fits the model using the explicitly supplied training features and targets. |
| 51 | `    prediction = model.predict(history.loc[[week], x])[0]` | Generates predictions on the supplied feature rows for later error measurement. |
| 52 | `    rows.append([week, sales.loc[week], history.at[week, "mean4"], prediction])` | Selects the specified rows or columns; for time series, the boundary determines which observations are visible. |
| 53 | `result = pd.DataFrame(` | Constructs a table of intermediate features or reported results. |
| 54 | `    rows, columns=["week_end", "actual", "four_week_average", "regression"]` | Executes or configures rows, columns=["week_end", "actual", "four_week_average", "regression"] within the current processing step. |
| 56 | `result.to_csv(root / "forecast.csv", index=False, float_format="%.2f")` | Exports the resulting table as CSV so the calculation can be checked independently. |
| 57 | `for name in ["four_week_average", "regression"]:` | Repeats the following operation for each name taken from ["four_week_average", "regression"]. |
| 58 | `    print(name, round(mean_absolute_error(result.actual, result[name]), 2))` | Compares average absolute sales errors on the same held-out weeks. |
| 59 | `print(` | Executes or configures print( within the current processing step. |
| 60 | `    "Weeks:",` | Specifies "Weeks:" as an input field, configuration value, or output label for the surrounding statement. |
| 61 | `    len(sales),` | Supplies len(sales) as an argument or value in the surrounding multiline operation. |
| 62 | `    "Largest miss:",` | Specifies "Largest miss:" as an input field, configuration value, or output label for the surrounding statement. |
| 63 | `    result.loc[(result.actual - result.regression).abs().idxmax()].to_dict(),` | Selects the specified rows or columns; for time series, the boundary determines which observations are visible. |


## Supporting Python and SQL files

## [snapshot.py](snapshot.py)

This file contributes to data preparation, calculation, validation, or reporting. The explanations follow the source line numbers.

| Line | Actual code | Why this step is here |
|---:|---|---|
| 1 | `"""Compare weekly order value with the amount already delivered by Sunday."""` | States the purpose of this script or function for readers of the source. |
| 3 | `from pathlib import Path` | Makes Path available from pathlib for the operations in this script. |
| 4 | `from zipfile import ZipFile` | Makes ZipFile available from zipfile for the operations in this script. |
| 5 | `import sys` | Makes sys available from the installed Python package for the operations in this script. |
| 6 | `import pandas as pd` | Makes pandas as pd available from the installed Python package for the operations in this script. |
| 7 | `from sklearn.linear_model import LinearRegression` | Makes LinearRegression available from sklearn.linear_model for the operations in this script. |
| 8 | `from sklearn.metrics import mean_absolute_error` | Compares average absolute sales errors on the same held-out weeks. |
| 10 | `folder = Path(__file__).resolve().parent` | Stores Path(__file__).resolve().parent in folder; this value is used by the following analysis step. |
| 13 | `def weekly(path):` | Defines weekly as a reusable unit, keeping its inputs and output separate from the rest of the pipeline. |
| 14 | `    with ZipFile(path) as z:` | Uses a context manager for ZipFile(path) as z so the file or database resource is released after this block. |
| 15 | `        orders = pd.read_csv(` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 16 | `            z.open("olist_orders_dataset.csv"),` | Supplies z.open("olist_orders_dataset.csv") as an argument or value in the surrounding multiline operation. |
| 17 | `            usecols=[` | Stores [ in usecols; this value is used by the following analysis step. |
| 18 | `                "order_id",` | Specifies "order_id" as an input field, configuration value, or output label for the surrounding statement. |
| 19 | `                "order_purchase_timestamp",` | Specifies "order_purchase_timestamp" as an input field, configuration value, or output label for the surrounding statement. |
| 20 | `                "order_delivered_customer_date",` | Specifies "order_delivered_customer_date" as an input field, configuration value, or output label for the surrounding statement. |
| 23 | `        items = pd.read_csv(` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 24 | `            z.open("olist_order_items_dataset.csv"), usecols=["order_id", "price"]` | Executes or configures z.open("olist_order_items_dataset.csv"), usecols=["order_id", "price"] within the current processing step. |
| 26 | `    items["gross"] = (items.price * 100).round().astype(int)` | Rounds the stated measure at this step; the precision should match the reporting unit. |
| 27 | `    bills = items.groupby("order_id").gross.sum()` | Groups observations at the reporting level required by the question. |
| 28 | `    data = orders.join(bills, on="order_id", how="inner", validate="one_to_one")` | Joins the selected tables; duplicate keys can inflate totals, so the expected relationship matters. |
| 29 | `    data["day"] = pd.to_datetime(data.order_purchase_timestamp)` | Parses dates into a consistent datetime type for cutoff and grouping calculations. |
| 30 | `    delivered = pd.to_datetime(data.order_delivered_customer_date)` | Parses dates into a consistent datetime type for cutoff and grouping calculations. |
| 31 | `    # Stop each week at the start of the next Monday.` | Stop each week at the start of the next Monday. This documents the choice immediately below. |
| 32 | `    cutoff = data.day.dt.to_period("W-SUN").dt.end_time` | Stores data.day.dt.to_period("W-SUN").dt.end_time in cutoff; this value is used by the following analysis step. |
| 33 | `    data["known"] = data.gross.where(delivered &lt;= cutoff, 0)` | Tests whether an order's delivery was already observable at the Sunday snapshot. |
| 34 | `    data["final"] = data.gross.where(delivered.notna(), 0)` | Stores data.gross.where(delivered.notna(), 0) in data["final"]; this value is used by the following analysis step. |
| 35 | `    totals = data.resample("W-SUN", on="day")[["gross", "known", "final"]].sum()` | Combines purchase amounts into weeks ending Sunday, matching the forecasting interval. |
| 36 | `    return totals.loc["2017-01-08":"2018-08-26"] / 100` | Returns totals.loc["2017-01-08":"2018-08-26"] / 100 to the caller rather than storing it in a global variable. |
| 39 | `if len(sys.argv) &gt; 1:` | Runs the following block only when len(sys.argv) > 1 is true. |
| 40 | `    values = weekly(sys.argv[1])` | Stores weekly(sys.argv[1]) in values; this value is used by the following analysis step. |
| 41 | `    values.to_csv(folder / "snapshots.csv", float_format="%.2f")` | Exports the resulting table as CSV so the calculation can be checked independently. |
| 42 | `else:` | Handles the alternative branch of the preceding condition. |
| 43 | `    values = pd.read_csv(folder / "snapshots.csv", index_col="day", parse_dates=True)` | Reads the selected CSV columns into a pandas table, keeping source loading separate from transformations. |
| 44 | `assert len(values) == 86` | Fails early if len(values) == 86 is false, preventing an unexpected input from silently reaching the report. |
| 45 | `assert (values.known &lt;= values.final).all() and (values.final &lt;= values.gross).all()` | Fails early if (values.known <= values.final).all() and (values.final <= values.gross).all() is false, preventing an unexpected input from silently reaching the report. |
| 46 | `assert values.index.equals(pd.date_range("2017-01-08", periods=86, freq="W-SUN"))` | Fails early if values.index.equals(pd.date_range("2017-01-08", periods=86, freq="W-SUN")) is false, preventing an unexpected input from silently reaching the report. |
| 47 | `# Forecast gross item value at purchase, before cancellations or returns.` | Forecast gross item value at purchase, before cancellations or returns. This documents the choice immediately below. |
| 48 | `target = values.gross` | Stores values.gross in target; this value is used by the following analysis step. |
| 49 | `predictions = pd.DataFrame({"actual": target.iloc[-12:]})` | Constructs a table of intermediate features or reported results. |
| 50 | `predictions["average"] = target.shift(1).rolling(4).mean().iloc[-12:]` | Calculates the prior four completed weeks' mean without including the target week. |
| 51 | `for name in ["gross", "known", "final"]:` | Repeats the following operation for each name taken from ["gross", "known", "final"]. |
| 52 | `    last = values[name].shift(1)` | Builds a lag or rolling feature; the time direction matters to avoid leakage. |
| 53 | `    x = pd.DataFrame({"last": last, "average": last.rolling(4).mean()}).dropna()` | Builds a lag or rolling feature; the time direction matters to avoid leakage. |
| 54 | `    for week in predictions.index:` | Repeats the following operation for each week taken from predictions.index. |
| 55 | `        train = x[x.index &lt; week]` | Stores x[x.index < week] in train; this value is used by the following analysis step. |
| 56 | `        model = LinearRegression().fit(train, target.loc[train.index])` | Fits the model using the explicitly supplied training features and targets. |
| 57 | `        predictions.loc[week, name] = model.predict(x.loc[[week]])[0]` | Generates predictions on the supplied feature rows for later error measurement. |
| 58 | `predictions.columns = [` | Executes or configures predictions.columns = [ within the current processing step. |
| 59 | `    "actual",` | Specifies "actual" as an input field, configuration value, or output label for the surrounding statement. |
| 60 | `    "average",` | Specifies "average" as an input field, configuration value, or output label for the surrounding statement. |
| 61 | `    "gross_lags",` | Specifies "gross_lags" as an input field, configuration value, or output label for the surrounding statement. |
| 62 | `    "same_week_delivery",` | Specifies "same_week_delivery" as an input field, configuration value, or output label for the surrounding statement. |
| 63 | `    "hindsight",` | Specifies "hindsight" as an input field, configuration value, or output label for the surrounding statement. |
| 65 | `predictions.to_csv(folder / "comparison.csv", float_format="%.2f")` | Exports the resulting table as CSV so the calculation can be checked independently. |
| 66 | `for name in predictions.columns[1:]:` | Repeats the following operation for each name taken from predictions.columns[1:]. |
| 67 | `    print(name, round(mean_absolute_error(predictions.actual, predictions[name]), 2))` | Compares average absolute sales errors on the same held-out weeks. |
| 68 | `print(` | Executes or configures print( within the current processing step. |
| 69 | `    "Delivered by Sunday as share of eventual value:",` | Specifies "Delivered by Sunday as share of eventual value:" as an input field, configuration value, or output label for the surrounding statement. |
| 70 | `    values.known.sum() / values.final.sum(),` | Totals the specified observations after the current filter or grouping. |



## Notes on interpretation

The code explanations describe the implementation, not proof of model generalization or business impact. Results should be interpreted using the documented data sources, validation approach, and limitations in [README](README.md).
