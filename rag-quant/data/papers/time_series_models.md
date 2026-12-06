# Time Series Analysis for Trading

## Stationarity and unit root tests
A time series is stationary when its mean, variance, and autocovariances do not change over time. Prices usually behave like random walks and are not stationary, while returns often are. Regressing one non-stationary series on another can give a spurious relationship with a high R-squared and no real meaning. The augmented Dickey-Fuller test checks for a unit root, with the null hypothesis that the series is non-stationary, so a small p-value is evidence of stationarity.

## Cointegration and pairs trading
Two non-stationary price series are cointegrated if some linear combination of them is stationary. The spread between cointegrated assets tends to mean revert even though each price wanders. Pairs trading exploits this by shorting the asset that has become expensive relative to its partner and buying the cheap one, then closing the position when the spread returns to its average. The Engle-Granger procedure estimates the hedge ratio by regression and tests the residuals for stationarity.

## Autocorrelation and serial dependence
The autocorrelation function shows how strongly a series is related to its own past values at different lags. Daily stock returns show very little autocorrelation, which is consistent with weak form market efficiency, but squared returns are strongly autocorrelated because of volatility clustering. The Ljung-Box test checks whether a group of autocorrelations is jointly zero. Detecting weak serial dependence matters because even tiny predictability can be valuable at high frequency if it can be traded cheaply.

## Mean reversion and the Ornstein-Uhlenbeck process
The Ornstein-Uhlenbeck process is a continuous-time model for a mean-reverting variable. It pulls the value back toward a long-run mean at a speed set by a reversion parameter, with random noise added. The half-life of mean reversion equals the natural logarithm of two divided by that speed, and it tells a trader how long a deviation typically takes to close halfway. Fitting this model to a spread helps choose entry thresholds and holding periods.
