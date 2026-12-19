# From a 70/30 split to the full framework

How strategies are usually built, and how each step of our framework adds one thing to fix one problem.

## Step 1 — What we compare

The paper doesn't compare strategies. It compares **data methods**: ways of producing the data strategies are built on (plain history, bootstrap, GARCH, GAN, …).

A data method is good if the strategy built on its data performs well on real, unseen data. So for every data method we run the same recipe for building a strategy, and measure the result. The rest of this note builds that recipe, starting from the standard one.

## Step 2 — The standard recipe: 70/30

Take one real history and cut it in two:

```
│──────────── train (70%) ────────────│──── test (30%) ────│
```

1. Fit the strategy's parameters on train: try every lookback, keep the one with the best Sharpe.
2. Run the fitted strategy once on test. That Sharpe is the estimate of how it will do on unseen data.

**Why the cut:** the parameters were chosen because they scored best on train, so the train Sharpe is too high ([[overfitting]]). Test was never used for any choice, so its Sharpe is honest.

## Step 3 — Building includes choosing: two layers of overfitting

Nobody trades every idea they test. A real practitioner tries K strategy types (momentum, mean reversion, …), fits each one, and deploys the one that looks best. So building a strategy has two layers, and each layer can overfit:

1. **Parameters** — inside one strategy type, choose the parameters (which lookback). The best parameters look better on the data they were chosen on than they really are.
2. **Strategies** — across strategy types, choose the winner. The winner of K looks better on the data it was chosen on than it really is: it is partly the luckiest of K.

Each layer is a choice, and each choice needs fresh data to check it. So we cut three ways:

```
│────────── train ──────────│── validation ──│──── test ────│
```

**Layer 1 — parameters.** Fit each strategy type on train, then check it on validation. Validation was not used for fitting, so it shows how the fitted parameters really do:

$$\hat\theta_k = \arg\max_\theta R(\theta; D_{train}) \qquad score_k = R(\hat\theta_k; D_{val})$$

**Layer 2 — strategies.** Choose the strategy type with the best validation score. That choice was made on validation, so validation is now spent: the winner's score there is too high. Check the winner on test, which no choice has seen:

$$\hat k = \arg\max_k score_k \qquad quality = R(\hat\theta_{\hat k}; D_{test})$$

| Part | Choice made there | Checks |
|---|---|---|
| train | parameters $\hat\theta_k$ | — |
| validation | strategy type $\hat k$ | layer 1: the parameters |
| test | none | layer 2: the chosen strategy |

If we fixed one strategy type instead, there would be only layer 1, and we'd learn only whether generated data improves fitting parameters, not whether it improves choosing between ideas.

This is the complete "history alone" recipe: [[plain history]].

## Step 4 — Add generated data to train

The problem from the [[README]]: train is one short, biased history. Generated data adds more train series:

- a generator (e.g. [[GARCH]]) is fitted on real train only;
- it produces G series;
- train becomes $M = G + 1$ series: the real one plus G generated.

This is **augmentation**: generated data is *added* to the real train, never used *instead* of it. The alternative, replacement (fitting on generated series only), is out of scope, for two reasons:

- A generator is fitted on real train, so it cannot contain more information than real train. What it can add is structure: more crashes, more regimes, more volatility clusters than one history shows. Keeping the real series in train keeps the fit anchored to what actually happened.
- It matches how the data would be used in practice: nobody throws away their real history.

One open choice: with equal weights, the real series counts $1/(G+1)$ of the fit. With $G = 1000$ it barely matters, which is close to replacement again. How large G should be is a decision for [[Path]].

Parameters are now fitted on all M series at once: the value with the best average Sharpe.

$$\hat\theta_k = \arg\max_\theta \frac{1}{M}\sum_{m=1}^{M} R(\theta; D_{train,m})$$

Validation and test stay **real**. They are the shared referee, and the choice must be about the real market, not the generator's world.

## Step 5 — Compare data methods

Now run the recipe once per data method. Everything else stays identical: the split, the strategy types, validation, test, R, the rule. Only the train series differ.

Each method ends with one quality. Since only the data differed, the difference is caused by the data:

$$\Delta = quality(\text{generated method}) - quality(\text{plain history})$$

$\Delta > 0$: in this case, generated data helped.

## Step 6 — Intuition: what Δ says

Δ can only differ from 0 if the generated data changed the decision: which parameters, or which strategy type. Both strategies are checked on the same real test, so test itself can't create a difference.

| Case | Plain history leads to | Generated data leads to | Δ | Meaning |
|---|---|---|---|---|
| Same decision | momentum, lookback 60 | momentum, lookback 60 | 0 | the data didn't change anything, whether that strategy is good or bad on test |
| Different, equally good | momentum-60 | mean reversion-10 | ≈ 0 | different decision, same result |
| History overfit, generated robust | a strategy that fit one lucky history and fails on test | a strategy that held across many scenarios | **> 0** | generated data protected against overfitting to one history |
| Generator's world is wrong | momentum, which works in the real market | mean reversion, because the generator has no trends, so momentum looked useless | **< 0** | the generator's assumptions misled the choice |
| Regime continues | a strategy fitted to the current regime, which keeps working | a robust strategy that earns less | **< 0** | the cost of robustness while the market doesn't change |
| Regime changes | a strategy fitted to the old regime, which breaks | a robust strategy that survives | **> 0** | the benefit of robustness when the market changes |

The last two rows are the hypothesis from the [[README]]: generated data should help when the market changes and cost performance when it doesn't. Grouping runs by situation (Step 8) is how we see which row happens more often.

## Step 7 — Repeat: runs

One quality number is mostly noise: with 5 years of test, a Sharpe ratio has a standard error of about 0.45. So we repeat.

A **run** = one market, one time window, one seed. Steps 3–5 happen inside every run. We repeat over markets, windows and seeds, and collect all the Δ.

Seeds only change the generated series. Plain history and test stay the same, so 10 seeds on one market and window are **not** 10 independent results. Markets and windows give the independent ones.

## Step 8 — The answer

From all the Δ:

- **Does generated data help?** Is Δ positive on average, and significantly?
- **When?** Group runs by situation (short history, crisis in test, small market) and see where Δ is positive and where negative.

Everything that could be tuned (strategy types, generators, G, R, the rule) is fixed before the first run, so the answer can't be tuned to look good.

For the formal version see [[Problem overview]]; for how it becomes code see [[Architecture overview]].
