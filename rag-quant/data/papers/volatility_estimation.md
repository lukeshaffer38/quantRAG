# Estimating Volatility from Price Data

## Close-to-close estimator
The simplest volatility estimate is the sample standard deviation of daily log returns computed from closing prices. It is easy to compute and widely used, but it ignores everything that happens inside the trading day. Because it uses only one price per day, it needs many observations to be precise, and it reacts slowly when volatility changes. To express it as an annual figure, analysts multiply the daily value by the square root of the number of trading days, commonly 252.

## Range-based estimators
Range-based estimators such as Parkinson use the daily high and low prices in addition to the close. The high-low range contains information about how far the price traveled within the day, so these estimators can be several times more statistically efficient than the close-to-close approach. Their weakness is that they assume continuous trading and no jumps, and the observed high and low are biased because prices are sampled only at discrete trades, which makes the measured range slightly too narrow.

## Realized volatility from intraday data
Realized volatility sums squared intraday returns over a day to estimate that day's variance. With high-frequency data it can be very accurate in theory, but at the finest sampling frequencies market microstructure noise such as bid-ask bounce contaminates returns and biases the estimate upward. A common practical compromise is to sample prices every five minutes, which balances precision against noise. More advanced methods use subsampling or kernel weighting to correct for the noise.

## EWMA and GARCH models
Volatility clusters: calm periods tend to follow calm periods and turbulent periods follow turbulent ones. The exponentially weighted moving average, or EWMA, captures this by giving recent squared returns more weight with a decay factor. The GARCH(1,1) model extends the idea by letting next period variance depend on a long-run constant, the latest squared shock, and the previous variance. It mean reverts toward a long-run level and is fit by maximum likelihood, which makes it a standard tool for forecasting volatility.
