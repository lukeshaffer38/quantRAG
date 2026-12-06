# Portfolio Construction

## Mean-variance optimization
Mean-variance optimization chooses portfolio weights to maximize expected return for a given level of variance, or equivalently to minimize variance for a target return. The inputs are a vector of expected returns and a covariance matrix of asset returns. The idea, introduced by Markowitz, shows that diversification lowers risk because assets that do not move perfectly together offset each other. The optimizer exploits correlations, so the quality of its answer depends heavily on how well those inputs are estimated.

## The efficient frontier
Plotting the best achievable expected return against risk for every possible target gives a curve called the efficient frontier. Portfolios on the curve are efficient because no other portfolio offers more return for the same risk. The leftmost point is the global minimum variance portfolio. When a risk-free asset is added, the best risky mix is the tangency portfolio, and investors combine it with cash along the capital market line according to their risk tolerance.

## The Sharpe ratio
The Sharpe ratio measures reward per unit of risk: the average excess return over the risk-free rate divided by the standard deviation of returns. It lets investors compare strategies with different volatility. It has limits, since it treats upside and downside deviations alike and can be inflated by strategies that sell rare tail risk, which look smooth until a crash. Annualizing a daily Sharpe ratio multiplies it by the square root of the number of periods per year.

## Estimation error and shrinkage
Sample estimates of expected returns and covariances are noisy, and optimizers tend to amplify that noise, producing extreme weights that perform poorly out of sample. Shrinkage estimators reduce this problem by blending the sample covariance matrix with a structured target such as a scaled identity matrix. The Ledoit-Wolf method chooses the blending amount analytically. Other remedies include imposing weight constraints, using factor models, or optimizing only the minimum variance portfolio, which does not require expected returns.
