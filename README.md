# FinGen — Research

Research repository for a paper asking: **does building trading strategies on real history plus generated market data give better results on real, unseen data than building them on history alone — and in which situations?** The paper is the entry point for FinGen, a synthetic market data product.

## Why this paper

Most trading today is done by automated strategies chosen on historical data. That data is:

- **limited** — a few decades, with only a handful of crashes and regime changes;
- **biased** — one realised path, dominated by a single market environment (e.g. the US over the last 50 years).

Strategies chosen on it tend to be overfitted: their backtested performance overstates what they do on unseen data. Existing answers stay inside the one history — careful splitting (hold-out, walk-forward, CPCV), resampling (bootstrap), and multiple-testing corrections (Deflated Sharpe Ratio).

Synthetic data is the other option: generate many plausible histories (GARCH, regime switching, jump diffusion, deep generative models, agent-based models) and build strategies on real history plus those. Whether this actually leads to better strategies — and when — has not been settled. A generator fitted to one history cannot contain more information than that history, so any gain has to come from the structure the generator adds. That makes the answer conditional, not yes/no.

## Research question

Compared with building strategies on history alone (plain history, CPCV, bootstrap), **under which conditions** does building them on real history plus generated data (augmentation) give strategies that perform better on held-out real data — and under which does it do worse?

Candidate conditions (hypotheses, to be tested):

- length of available history (long vs short, e.g. young or small markets);
- whether a regime change happens between selection and use;
- how much the strategies depend on rare events (tails, crashes);
- how many strategies are compared, and how flexible they are;
- which generator is used.

## Hypothesis

- A generator is fitted on market data, so it cannot add information that is not in that data. Any gain has to come from the structure the generator adds (regimes, jumps, volatility clustering).
- Generated data makes strategies more robust across regimes. A robust strategy that survives every scenario earns less than a strategy fitted to the current regime (US leads, AI bubble, etc.) while that regime lasts. So generated data should help when the market changes, and cost performance when it doesn't.

## Out of scope

- **Weighting** generated scenarios (how much each path counts) — next paper; here all paths count equally.
- **Replacement** — building strategies on generated data only, without real history.
- **The "smart" generator** (controllable scenarios) — only worth building if this paper's answer is yes.

## Main limitation

A generator only adds what its assumptions add. Where those assumptions are wrong, synthetic data can make selection worse, not better — which is why a large part of these notes is about the generators themselves. 

## Notes

After reding README, start at [[Problem overview]]

## Opening the notes

The notes are an [Obsidian](https://obsidian.md) vault. They also render on GitHub, except for two community plugins they rely on:

- **LaTeX Suite** (`obsidian-latex-suite`) — for writing the math;
- **Document Comments** (`document-comments`) — comments appear as `<!--co:...-->` blocks in the raw files.

The `.obsidian/` folder is not tracked, so install these plugins yourself after cloning.

## Status

Work in progress. Research questions and approach are drafts. Notes are written in English.
