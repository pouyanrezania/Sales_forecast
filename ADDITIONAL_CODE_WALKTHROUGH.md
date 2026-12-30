# Additional code walkthroughs — Python and SQL

These notes follow the **current source files**. I use them to practice explaining what I wrote, why a step matters, and what could go wrong. Each table follows physical source lines, including comments and multiline statements. Lines that continue a statement should be read together.

## Interview explanation

**How did I build the analysis?** I started with the source tables and their keys, prepared the fields needed for the question, checked totals or dates, compared the results with a baseline where relevant, and exported the outputs for review.

**Why did I use both Python and SQL?** Python helps me load files, check inputs, automate the process and evaluate models. SQL makes joins, aggregations, ranking and reconciliation easier to audit.

**How do I know the numbers are trustworthy?** I check row counts, missing data, time cutoffs, grouping levels, and source-to-report totals. I also describe what the available data cannot prove.

## [snapshot.py](snapshot.py)

**Interview prompt:** What does this file contribute? I would explain its role in the workflow, then walk through the key joins, filters, checks, and output statements below.

| Line | Actual code | Why this step is here |
|---:|---|---|
| 1 | `"""Compare weekly order value with the amount already delivered by Sunday."""` | Documents the script or function's purpose. |
| 2 | ` ` | Spacing separates the next logical step. |
| 3 | `from pathlib import Path` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 4 | `from zipfile import ZipFile` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 5 | `import sys` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 6 | `import pandas as pd` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 7 | `from sklearn.linear_model import LinearRegression` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
| 8 | `from sklearn.metrics import mean_absolute_error` | Imports a Python library or helper used for data loading, calculation, modeling, or exporting. |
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
| 33 | `    data["known"] = data.gross.where(delivered &lt;= cutoff, 0)` | Stores an intermediate value or configuration that the following code uses. |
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
| 67 | `    print(name, round(mean_absolute_error(predictions.actual, predictions[name]), 2))` | Calculates the evaluation metric used to compare methods. |
| 68 | `print(` | Continues the surrounding function, data definition, or expression; read it together with adjacent lines. |
| 69 | `    "Delivered by Sunday as share of eventual value:",` | Adds an argument or field to the multiline expression immediately above. |
| 70 | `    values.known.sum() / values.final.sum(),` | Adds an argument or field to the multiline expression immediately above. |
| 71 | `)` | Closes the list, function call, or mapping begun on earlier lines. |
| 72 | ` ` | Spacing separates the next logical step. |

## Questions I should be ready to answer

**Why not trust a successful run by itself?** Because a script can run without errors and still join records incorrectly, use a future date, or calculate a misleading denominator.

**What would you do with a new dataset?** I would inspect its schema and row counts, verify the keys and date definitions, rerun the checks, and compare outputs before interpreting any result.

**What is the main limitation?** The dataset and the chosen aggregation or training window determine which conclusions are supported. A dashboard is a summary, not independent proof of causation.
