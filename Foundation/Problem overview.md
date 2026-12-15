Most trading today is done by automated strategies chosen on historical data. That data is:

- **limited** — a few decades, with only a handful of crashes and regime changes;
- **biased** — one realised path, dominated by a single market environment (e.g. the US over the last 50 years).

Strategies chosen on it tend to be overfitted: their backtested performance overstates what they do on unseen data. Existing answers stay inside the one history — careful splitting (hold-out, walk-forward, CPCV), resampling (bootstrap), and multiple-testing corrections (Deflated Sharpe Ratio).

How we approach it:

if we want to check superiority of strategy build on synthetic data, we need to first determine rule that will allow us to measure different strategies on different data in same way, focusing on training strategies on mixed data (real fit part), and scoring them on real one (1) (score real), then compare them and choose best (2), and lastly check quality of best chosen strategies to avoid overfitting (3) (held out data)
this also creates a 3 part split for our data below

```
2000 ─────────────── 2014 │ 2015 ──── 2019 │ 2020 ──── 2025
      real fit part        │  score_real     │  held-out data
      └──────────── training data ─────────┘
```

(1) For each candidate strategy k, fit its parameters jointly on the fit parts of all M paths:
$$ \hat{\theta}_k = \arg\max_\theta \sum_{m=1}^{M} w_m R(\theta;\ D_{fit \ part, \ m}) $$
then score it on the real score part (the same for every data method):
$$ score_k = R(\hat{\theta}_k;\ D_{score, \ real}) $$
$M$ - number of paths a data method produces; [[plain history]] gives $M = 1$, generators give as many as we ask for
$m$ - path index, $m = 1, \dots, M$
$D_{fit \ part, \ m}$ - fit part of path $m$; $D_{score, \ real}$ - the real score part
$w_m$ - weight of path $m$; equal in this paper
$R$ - evaluation method (Sharpe ratio after costs, ...)
$k$ - candidate strategy, $k = 1, \dots, K$
$\hat{\theta}_k$ - fitted parameters of strategy $k$ ([[overfitting]])

(2) then we end up with list of scores $(score_1, score_2, \dots, score_k)$, each for some strategy. we define rule, that will pick $\hat{k}$ - best strategy, out of given scores
$$ \hat{k} = rule(score_1, score_2, \dots, score_k)$$

(3) Then to avoid famous [[overfitting]] we check quality of $\hat{k}$
$$quality(method) = R(\hat{\theta}_{\hat{k}}; D_{real, \ held-out})$$

(4) will focus on calculating difference between data (generators)
$\delta_{run} = quality(generated \ data) - quality(plain \ history)$

steps (1) - (3) run once per data method, with everything else intact - that means same strategy, same score real. The only difference is data, that comes from data generators, so any difference is caused by data superiority measurement

This is one run: one market, one time window, one strategy pool and one seed fixed.
One run gives one quality number per data method - too noisy to compare on its own.
The paper repeats runs across markets and time windows, and compares data methods on all their quality numbers together.

For how we will approach this see [[Architecture overview]]

