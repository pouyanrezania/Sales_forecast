# Weekly Sales Forecasts | What did I know on Sunday?

**[Interview walkthrough + line-by-line explanation of the main Python script](INTERVIEW_CODE_WALKTHROUGH.md)** · **[Supporting Python and SQL code explained](ADDITIONAL_CODE_WALKTHROUGH.md)**

Only 6.4% of eventual delivered value had arrived by the Sunday of purchase. I rebuilt the forecast to see what I could use at that point. [See the timing experiment](#my-walkthrough).
## First test using final delivery status

Could I improve on a four-week average? Across 12 test weeks, a linear regression missed weekly sales by R$32,879 on average. The four-week average missed by R$42,644. That works out to about **23% lower mean absolute error** on this particular test.

[How I would explain this in an interview](#my-walkthrough)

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

[More projects by Pouyan Rezania](https://github.com/pouyanrezania)

## My walkthrough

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

## What I would recommend to a planning team

For a forecast made on Sunday, I would use the order-based regression from the timing experiment, not the model that depends on knowing which orders eventually arrived. Across the 12 test weeks, its mean absolute error was R$32,693 compared with R$42,721 for the four-week average. That is about 23.5% lower error in this historical test, not a promise of future savings. I would check the final weeks for incomplete data before relying on the forecast for purchasing or staffing.

## How I would explain this project in an interview

I initially forecast sales using the final delivered-order records. Then I realized those outcomes would not all have been known when the forecast was made. I rebuilt the comparison around the information available by each Sunday, moved through the weeks in order and evaluated both methods on the same 12 weeks. The main improvement was in the evaluation design: a useful forecast must use information available at decision time, not information learned later.
