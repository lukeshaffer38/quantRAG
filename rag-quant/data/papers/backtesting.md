# Backtesting Trading Strategies

## Look-ahead and survivorship bias
Look-ahead bias occurs when a backtest uses information that would not have been available at the time of the trade, such as a restated financial figure or a closing price used to decide a trade at the open. Survivorship bias arises when the data include only companies that still exist today, which hides the losses of firms that failed or were delisted. Both biases make historical performance look better than a live strategy could have achieved, so data must be point-in-time and include delisted names.

## Transaction costs and slippage
A strategy that looks profitable before costs can lose money after them. Costs include commissions, the bid-ask spread, and slippage, which is the difference between the price assumed in the backtest and the price actually obtained. High-turnover strategies are the most exposed because costs accumulate with every trade. A realistic backtest charges at least half the spread on every trade and adds a market impact estimate that grows with order size relative to volume.

## Walk-forward validation
Walk-forward validation guards against overfitting by repeatedly fitting parameters on a training window and then testing them on the following unseen window, rolling the process forward through time. Unlike random cross-validation, it preserves the order of data so that the model never trains on the future. The stitched together out-of-sample results give a more honest estimate of live performance than a single in-sample fit over the full history.

## Multiple testing and data snooping
When many strategies or parameter settings are tried, some will look good by chance alone. The best of a large number of random strategies can show an impressive Sharpe ratio even though none has a real edge. Corrections such as the Bonferroni adjustment, the false discovery rate, or the deflated Sharpe ratio account for the number of trials. Researchers should record how many variations they tested, because the selection process itself inflates the apparent result.
