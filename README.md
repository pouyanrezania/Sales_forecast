# Weekly Sales Forecasts | What did I know on Sunday?

[My interview walkthrough](step%20by%20step.md) · [Portfolio](https://github.com/pouyanrezania)

Only 6.4% of eventual delivered value had arrived by the Sunday of purchase. I rebuilt the forecast to see what I could use at that point. [See the timing experiment](step%20by%20step.md).

The order-based model missed by R$32,693 per week on average, compared with R$42,721 for the moving average. That is 23.5% lower error over the same 12 weeks. [Compare the predictions](comparison.csv) or run `python3 snapshot.py` with [the weekly inputs](snapshots.csv).

## First test using final delivery status

Could I improve on a four-week average? Across 12 test weeks, a linear regression missed weekly sales by R$32,879 on average. The four-week average missed by R$42,644. That works out to about **23% lower mean absolute error** on this particular test.

![Weekly sales forecast error fell by 23%](results.svg)

## What I did

I summed item prices by purchase week for orders marked delivered. Each week runs Monday through Sunday. The [86 weekly totals](weekly.csv) exclude shipping.

In [sales_forecast.py](sales_forecast.py), I shifted sales back one row before calculating the four-week average. Otherwise the average would include the week I was trying to predict.

For each of the final 12 weeks I fitted a regression using previous sales and the four-week average. I made one prediction, moved forward a week and repeated the process. Both methods saw the same history.

## Where it struggled

The biggest miss came in the week ending August 26, 2018. Sales were R$125,412.50 and the regression predicted about R$236,261. That week was close to the dataset cutoff. I would check whether deliveries were still pending before treating the drop as a change in demand.

The source records eventual delivery status. This is a retrospective exercise that assumes completed weekly totals were available at prediction time. A live forecast would need data snapshots from each week.

## Try it

~~~bash
python3 -m pip install -r requirements.txt
python3 sales_forecast.py
~~~

[Compare all 12 forecasts](forecast.csv). To rebuild weekly.csv, add the path to the original Olist zip after the script name.

## Source

I adapted the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) by filtering and aggregating the original tables. This educational project and its derived data are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
