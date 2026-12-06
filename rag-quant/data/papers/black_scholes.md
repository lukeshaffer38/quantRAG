# The Black-Scholes Option Pricing Model

## Model assumptions
The Black-Scholes model prices European options under a set of idealized assumptions. The underlying asset price follows geometric Brownian motion with constant drift and constant volatility. Trading is continuous and frictionless, with no transaction costs, no taxes, and unlimited short selling. The risk-free interest rate is constant and the asset pays no dividends during the option's life. Under these conditions an option can be replicated by continuously rebalancing a portfolio of the stock and a risk-free bond, so its price is the cost of that replicating portfolio and no arbitrage is possible.

## Pricing formula and inputs
A European call price depends on five inputs: the current stock price, the strike price, the time to expiry, the risk-free rate, and the volatility of the underlying. The call value equals the stock price times N(d1) minus the discounted strike times N(d2), where N is the standard normal cumulative distribution function. Volatility is the only input that cannot be observed directly. Put prices follow from put-call parity, which links a call, a put, the stock, and a discounted bond with the same strike and expiry.

## The Greeks
Option sensitivities are called the Greeks. Delta is the change in option value per unit change in the underlying price and doubles as the hedge ratio. Gamma measures how quickly delta changes and is largest for at-the-money options near expiry. Vega is the sensitivity to volatility, and theta is the sensitivity to the passage of time, usually negative for long option positions because time value decays. Rho measures sensitivity to the interest rate. Traders use these numbers to size hedges and to understand where a position makes or loses money.

## Implied volatility and the smile
Implied volatility is the volatility value that, when placed in the Black-Scholes formula, reproduces an observed market option price. If the model held exactly, implied volatility would be the same across strikes. In practice equity options show a volatility skew or smile, where out-of-the-money puts have higher implied volatility than at-the-money options. This pattern signals that real returns have fatter tails and negative skewness compared with the lognormal distribution that the model assumes.
