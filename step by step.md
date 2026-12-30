# Weekly Sales Forecasts | What did I know on Sunday?

## How I would explain it in an interview

The hardest part was deciding when a sale became visible. In my original test I used orders that eventually arrived. But if I'm planning next week on Sunday night, many of those deliveries haven't happened yet.

I went back to the timestamps in [snapshot.py](snapshot.py). For each purchase week I calculated the full item value, how much had already arrived by Sunday night, and how much would eventually arrive. Only 6.4% of eventual delivered value had arrived within its purchase week. The raw file is a final export, so I assume item prices were known when orders were placed.

For this second test I kept the target fixed at gross item value ordered next week, before cancellations. I used 86 weeks, moved forward one Sunday at a time and tested the final 12. All inputs came from previous weeks. I included eventual delivery as a hindsight comparison only.

| Input for the next forecast | Mean absolute error |
| --- | ---: |
| Four-week average of orders | R$42,721 |
| Regression using earlier orders | R$32,693 |
| Regression using deliveries completed within each purchase week | R$55,152 |
| Eventual deliveries, available only in hindsight | R$33,309 |

I'd use the order-based regression for this question. Its error was about 23.5% below the moving average. On the last Sunday it still overshot by about R$113,000. I'd investigate the data cutoff before changing a sales plan.

Run `python3 snapshot.py` to use the [saved weekly inputs](snapshots.csv), or add the Olist ZIP path to rebuild them. [Check all 12 predictions](comparison.csv). The earlier analysis above targets sales from delivered orders, so its amounts differ.

## A closer look at the code

- `validate="one_to_many"`: One order can contain several items. This check catches a join structure that would unexpectedly multiply item rows.
- `sales.shift(1).rolling(4).mean()`: The shift comes before the rolling mean, so the four-week feature does not include the week being forecast.
- `history.index[-12:]`: The final 12 observed weeks are used for sequential backtesting rather than mixing dates randomly.
- `history.index < week`: Only earlier weeks are allowed into the regression fit for this prediction.
- `mean_absolute_error`: MAE expresses average absolute weekly error in the same units as sales.
- `data["known"]`: The snapshot calculation separates amounts delivered by the week cutoff from eventual delivery totals.

[Full line-by-line reference for the earlier version](https://github.com/pouyanrezania/Sales_forecast/blob/645f4db3bf89a84e835e9c081f35ae85aa3b7e85/step%20by%20step.md) · [Back to the project](README.md)
