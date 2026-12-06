# Market Microstructure

## The limit order book
Most electronic markets run a limit order book. Limit orders state a price and quantity and wait in the book, while market orders execute immediately against the best resting orders. The highest buy price is the bid and the lowest sell price is the ask. Orders at the same price are usually served by time priority, so earlier orders execute first. The book shows the depth of liquidity available at each price level, which determines how far a large order will move the price as it walks through the levels.

## Components of the bid-ask spread
The bid-ask spread compensates liquidity providers for three costs. Order processing costs cover the operational expense of trading. Inventory costs reflect the risk of holding a position that the market maker did not choose. Adverse selection costs arise because some traders know more than the market maker, who loses money when trading against them. Wider spreads appear in stocks with higher volatility, lower volume, or a greater share of informed traders.

## Market impact and the square-root law
Market impact is the price movement caused by a trader's own order. It has a temporary component that fades after trading stops and a permanent component that reflects information the trade revealed. Empirically, impact grows roughly with the square root of order size relative to daily volume, so doubling an order increases the cost by much less than double. This concave relationship is why large orders are split into many small child orders and executed gradually over time.

## Adverse selection and informed trading
In the Kyle model, a single informed trader hides orders among random noise trading, and the market maker sets prices from total order flow. The price impact per unit of order flow, called Kyle's lambda, measures how illiquid the market is. When informed trading is more likely, market makers widen spreads or cut quoted size to protect themselves. This explains why spreads often widen around news announcements and why quoting liquidity is risky for slow participants.
