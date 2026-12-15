Implements [[Problem overview]]. Each component turned into code

| #   | Component       | Problem overview                   | What it does in the example                                                                                                                              |
| --- | --------------- | ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Splitter**    | the timeline                       | Cuts the S&P 500 daily returns into train (2000–14), validation (2015–19), test (2020–25). Puts test aside.                                              |
| 2   | **Data method** | M, D_{train,m}                     | Fits GARCH on train, generates 2 series. Returns 3 train series: the real one + 2 GARCH. So M = 3.                                                       |
| 3   | **Strategy**    | θ, k                               | Momentum with lookback 20: from a return series, it decides each day "long" or "flat". Output: one position per day.                                     |
| 4   | **Simulator**   | inside R(θ; D)                     | Turns positions into the strategy's daily returns: today's position earns tomorrow's return, minus a cost whenever the position changes.                 |
| 5   | **R**           | R                                  | Strategy's daily returns → one number: the Sharpe ratio.                                                                                                 |
| 6   | **Fitter**      | step (1), θ̂_k = argmax Σ w_m R    | Tries lookback 20 on all 3 train series (components 3→4→5 each time) and averages the 3 Sharpes. Same for 60. Keeps the better one, say 60. That's θ̂.   |
| 7   | **Scorer**      | step (1), score_k = R(θ̂_k; D_val) | Runs momentum-60 on validation (3→4→5). One Sharpe: score_k.                                                                                             |
| 8   | **Rule**        | step (2), k̂                       | Compares the scores of all strategy types and picks the best. Here there's only one, so momentum.                                                        |
| 9   | **Evaluator**   | step (3), quality                  | Runs the chosen strategy (momentum-60) on test (3→4→5). One Sharpe: the quality of the GARCH method.                                                     |
| 10  | **Run loop**    | step (4), runs                     | Repeats 2–9 for every data method (plain history, GARCH, …) with the same split, then computes Δ. Then repeats everything for the next market or window. |

**Two things that make it click:**