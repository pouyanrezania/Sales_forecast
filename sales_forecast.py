"""Evaluate weekly sales forecasts in purchase-date order."""

from pathlib import Path
import sys
import zipfile
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

root = Path(__file__).resolve().parent


def weekly_sales(path):
    with zipfile.ZipFile(path) as z:
        orders = pd.read_csv(
            z.open("olist_orders_dataset.csv"),
            usecols=["order_id", "order_status", "order_purchase_timestamp"],
        )
        items = pd.read_csv(
            z.open("olist_order_items_dataset.csv"), usecols=["order_id", "price"]
        )
    # Count the value of items once, even when an order has multiple items.
    sales = orders.merge(items, on="order_id", validate="one_to_many")
    sales = sales[sales.order_status == "delivered"].copy()
    sales["day"] = pd.to_datetime(sales.order_purchase_timestamp)
    weekly = sales.resample("W-SUN", on="day").price.sum()
    return weekly.loc["2017-01-08":"2018-08-26"].round(2).rename("sales")


if len(sys.argv) > 1:
    sales = weekly_sales(sys.argv[1])
    sales.to_csv(root / "weekly.csv")
else:
    sales = pd.read_csv(root / "weekly.csv", index_col="day", parse_dates=True).sales
assert sales.index.to_series().diff().dropna().eq(pd.Timedelta(days=7)).all()

# Only completed weeks can go into the forecast.
history = pd.DataFrame(
    {
        "sales": sales,
        "previous": sales.shift(1),
        "mean4": sales.shift(1).rolling(4).mean(),
    }
).dropna()
rows = []
# Move ahead one week and fit again.
for week in history.index[-12:]:
    train = history.loc[history.index < week]
    x = ["previous", "mean4"]
    model = LinearRegression().fit(train[x], train.sales)
    prediction = model.predict(history.loc[[week], x])[0]
    rows.append([week, sales.loc[week], history.at[week, "mean4"], prediction])
result = pd.DataFrame(
    rows, columns=["week_end", "actual", "four_week_average", "regression"]
)
result.to_csv(root / "forecast.csv", index=False, float_format="%.2f")
for name in ["four_week_average", "regression"]:
    print(name, round(mean_absolute_error(result.actual, result[name]), 2))
print(
    "Weeks:",
    len(sales),
    "Largest miss:",
    result.loc[(result.actual - result.regression).abs().idxmax()].to_dict(),
)
