"""Compare weekly order value with the amount already delivered by Sunday."""

from pathlib import Path
from zipfile import ZipFile
import sys
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

folder = Path(__file__).resolve().parent


def weekly(path):
    with ZipFile(path) as z:
        orders = pd.read_csv(
            z.open("olist_orders_dataset.csv"),
            usecols=[
                "order_id",
                "order_purchase_timestamp",
                "order_delivered_customer_date",
            ],
        )
        items = pd.read_csv(
            z.open("olist_order_items_dataset.csv"), usecols=["order_id", "price"]
        )
    items["gross"] = (items.price * 100).round().astype(int)
    bills = items.groupby("order_id").gross.sum()
    data = orders.join(bills, on="order_id", how="inner", validate="one_to_one")
    data["day"] = pd.to_datetime(data.order_purchase_timestamp)
    delivered = pd.to_datetime(data.order_delivered_customer_date)
    # Stop each week at the start of the next Monday.
    cutoff = data.day.dt.to_period("W-SUN").dt.end_time
    data["known"] = data.gross.where(delivered <= cutoff, 0)
    data["final"] = data.gross.where(delivered.notna(), 0)
    totals = data.resample("W-SUN", on="day")[["gross", "known", "final"]].sum()
    return totals.loc["2017-01-08":"2018-08-26"] / 100


if len(sys.argv) > 1:
    values = weekly(sys.argv[1])
    values.to_csv(folder / "snapshots.csv", float_format="%.2f")
else:
    values = pd.read_csv(folder / "snapshots.csv", index_col="day", parse_dates=True)
assert len(values) == 86
assert (values.known <= values.final).all() and (values.final <= values.gross).all()
assert values.index.equals(pd.date_range("2017-01-08", periods=86, freq="W-SUN"))
# Forecast gross item value at purchase, before cancellations or returns.
target = values.gross
predictions = pd.DataFrame({"actual": target.iloc[-12:]})
predictions["average"] = target.shift(1).rolling(4).mean().iloc[-12:]
for name in ["gross", "known", "final"]:
    last = values[name].shift(1)
    x = pd.DataFrame({"last": last, "average": last.rolling(4).mean()}).dropna()
    for week in predictions.index:
        train = x[x.index < week]
        model = LinearRegression().fit(train, target.loc[train.index])
        predictions.loc[week, name] = model.predict(x.loc[[week]])[0]
predictions.columns = [
    "actual",
    "average",
    "gross_lags",
    "same_week_delivery",
    "hindsight",
]
predictions.to_csv(folder / "comparison.csv", float_format="%.2f")
for name in predictions.columns[1:]:
    print(name, round(mean_absolute_error(predictions.actual, predictions[name]), 2))
print(
    "Delivered by Sunday as share of eventual value:",
    values.known.sum() / values.final.sum(),
)
