# Position Sizing and Risk Measures

## The Kelly criterion
The Kelly criterion gives the fraction of capital to wager on a repeated favorable bet so that the long-run growth rate of wealth is maximized. For a simple bet with win probability p, loss probability q, and net odds b, the optimal fraction is (bp minus q) divided by b. Betting more than the Kelly fraction lowers long-run growth and raises the risk of large drawdowns, and betting a fraction above twice Kelly produces negative expected growth. Kelly sizing therefore depends strongly on a correct estimate of the edge.

## Fractional Kelly in practice
Because the true edge is never known precisely, practitioners usually bet a fraction of the full Kelly amount, such as half Kelly. Half Kelly gives up a modest amount of expected growth but sharply reduces volatility and the depth of drawdowns. It also protects against overestimating the edge, which is the typical error when probabilities come from a backtest. Poker players and trading firms use similar reasoning when they size positions relative to their bankroll.

## Value at Risk
Value at Risk, or VaR, states a loss threshold that should not be exceeded over a given horizon with a given confidence, for example a one-day 99 percent VaR. It can be estimated by historical simulation, a parametric normal approximation, or Monte Carlo simulation. VaR is popular because it reduces risk to one number, but it says nothing about how bad losses are beyond the threshold, and it is not subadditive, meaning the VaR of a combined portfolio can exceed the sum of the parts.

## Expected shortfall
Expected shortfall, also called conditional VaR, is the average loss in the scenarios that fall beyond the VaR threshold. It addresses the main weakness of VaR by describing the size of tail losses instead of only their cutoff. Expected shortfall is a coherent risk measure because it is subadditive, so diversification never appears to increase risk. For these reasons regulators moved the market risk framework for banks from VaR toward expected shortfall.
