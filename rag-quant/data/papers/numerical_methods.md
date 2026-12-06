# Numerical Methods for Derivative Pricing

## Binomial trees
A binomial tree approximates the underlying price as moving up or down by fixed factors at each time step. The option value is found by working backward from expiry: at each node the value is the discounted risk-neutral expectation of the two successor values. Trees handle American options naturally because the holder's early exercise decision can be compared with the continuation value at every node. As the number of steps grows, the tree price converges to the Black-Scholes value for European options.

## Monte Carlo simulation
Monte Carlo pricing simulates many random paths of the underlying under the risk-neutral measure, computes the payoff on each path, averages them, and discounts the result. It is flexible and works for path-dependent payoffs such as Asian or barrier options, and it scales well to many risk factors. Its drawback is slow convergence, since the standard error shrinks with the square root of the number of paths, so ten times the accuracy needs one hundred times the simulations.

## Variance reduction techniques
Variance reduction lowers the standard error of a Monte Carlo estimate without adding paths. Antithetic variates pair each random draw with its negative so errors partly cancel. Control variates subtract a correlated quantity whose true expected value is known, such as the price of a vanilla option when pricing an exotic one. Importance sampling shifts the distribution toward rare but important events. Quasi-random sequences also help by covering the sample space more evenly than pseudo-random numbers.

## Finite difference methods
Finite difference methods solve the Black-Scholes partial differential equation on a grid of price and time. The explicit scheme is simple but is only stable when the time step is small relative to the price step. The implicit and Crank-Nicolson schemes are stable for larger steps and require solving a tridiagonal linear system at each time level. Grid methods are efficient for problems with one or two state variables but become impractical in higher dimensions.
