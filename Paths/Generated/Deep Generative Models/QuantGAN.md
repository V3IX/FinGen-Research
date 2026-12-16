# QuantGAN

**Sources:**
- [Quant GANs: Deep Generation of Financial Time Series – Wiese, Knobloch, Korn, Kretschmer (2020)](https://arxiv.org/abs/1907.06673) (Quantitative Finance; section numbers below follow the arXiv version)
- [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling – Bai, Kolter, Koltun (2018)](https://arxiv.org/abs/1803.01271)
- [Lambert W random variables – Goerg (2010)](https://arxiv.org/abs/1010.2265)
- [Modelling Asset Returns with Quant GANs – Wiese (2020), talk slides](https://cfe.columbia.edu/sites/default/files/content/slides/Modelling%20Asset%20Returns%20with%20Quant%20GANs.pdf)
- [Which Training Methods for GANs do actually Converge? – Mescheder, Geiger, Nowozin (2018)](https://proceedings.mlr.press/v80/mescheder18a.html)

## Core Concept

**QuantGAN** is a GAN that generates synthetic daily log-return paths of one asset (S&P 500 in the paper). Generator and discriminator are both [[TCN]]s. Compared to [[Vanilla GAN]] / [[WGAN-GP]] on vectors, three things are new:
- **data are sequences** — the discriminator judges 127-day windows of returns;
- **memory comes from noise** — the generator never sees real returns; each output day is a function of the last 127 days of i.i.d. noise;
- **heavy tails are handled outside the GAN** — by an invertible [[#Lambert W preprocessing|Lambert W transform]].

Unlike [[cWGAN-GP]] (conditional cones from the current state), QuantGAN is **unconditional** and produces a full path of any length in **one forward pass** — no autoregressive rollout, so no compounding error.

## Intuition: dice with memory

Each day, roll 3 dice. Today's return is a learned function of the **last 127 days of dice**:

$$R_t = g_\theta(Z_{t-126}, \dots, Z_t)$$

- $t$ — day index (day 1, day 2, …)
- $R_t$ — the **generated** log return on day $t$ (one number)
- $Z_t$ — the noise ("dice") for day $t$: a vector of 3 numbers, $Z_t \in \mathbb{R}^3$, $Z_t \sim \mathcal{N}(0, I)$ — each number drawn from a standard normal distribution, independently of each other and of every other day (i.i.d.)
- $Z_{t-126}, \dots, Z_t$ — the noise of day $t$ and the 126 days before it: 127 days × 3 numbers = 381 inputs
- $g_\theta$ — the generator network (the TCN); a non-linear function
- $\theta$ — all trainable weights of the generator (≈ 85k numbers); training changes $\theta$

Consequences:
- day 500 and day 501 share 126 of 127 noise days → similar "mood" → **volatility clustering**
- day 500 and day 700 share no noise days → **exactly independent**

$g_\theta$ is non-linear, so it can also create fat tails, asymmetry and leverage — not just smooth averages.

## Pipeline

### 1. Preprocessing

1. log returns:
$$r_t = \ln\left(\frac{S_t}{S_{t-1}}\right)$$
	- $S_t$ — closing price on day $t$; $S_{t-1}$ — closing price the day before
	- $\frac{S_t}{S_{t-1}}$ — gross return (e.g. $102/100 = 1.02$)
	- $\ln$ — natural logarithm; turns the ratio into an additive return: $\ln(1.02) \approx 0.0198$
	- $r_t$ — the **real** log return on day $t$ (lowercase $r$ = real, uppercase $R$ = generated)
	- why log: log returns add up over time, $r_1 + r_2 = \ln(S_2 / S_0)$
2. normalise:
$$\tilde r_t = \frac{r_t - \bar r}{s_r}$$
	- $\bar r$ — average of all $r_t$ in the training data
	- $s_r$ — standard deviation of all $r_t$ in the training data
	- $\tilde r_t$ — normalised return: mean 0, variance 1 (e.g. $\bar r = 0.0004$, $s_r = 0.011$, a $-3\%$ day: $(-0.03 - 0.0004)/0.011 = -2.76$)
3. **inverse** Lambert W → roughly Gaussian (see [[#Lambert W preprocessing]])
4. normalise again (same formula, new mean and std, because step 3 changes them slightly)
5. rolling windows of length 127, stride 1 (days 1–127, 2–128, …)

Paper data: S&P 500 daily, May 2009 – Dec 2018, 2,413 returns → number of windows $= N - \ell + 1 = 2413 - 127 + 1 = 2287$
- $N = 2413$ — number of returns; $\ell = 127$ — window length; $+1$ because the first window starts on day 1 and the last on day $N - \ell + 1$

### 2. Generator data flow

Architecture (Appendix B, Tables 3–4): block 1 = $1\times1$ conv; blocks 2–7 = two dilated causal convs each, kernel size 2, dilations $d = 1, 2, 4, 8, 16, 32$; PReLU; 80 hidden channels; skip connections summed, then a final $1\times1$ conv (Def. 3.15).
- **kernel size** — how many time steps one filter reads (here 2: day $t$ and one earlier day)
- **dilation $d$** — the gap between those steps: the filter reads day $t$ and day $t - d$
- **causal** — the output at day $t$ uses only days $\le t$ (no look-ahead)
- **channels** — numbers per day: 3 noise numbers in, 80 internal features, 1 return out
- **skip connections** — the output of every block is also sent directly to the end and summed there

Convolutions are **valid (no padding)** (Def. 3.9): a conv with kernel 2 and dilation $d$ needs day $t - d$, so the first $d$ days have no output → the sequence gets $d$ shorter; a block (two convs) gets $2d$ shorter. Example — one path of $T = 3700$ days (shape = batch, channels, length; $B$ = number of paths generated at once):

| Stage | Shape (batch, channels, length) | Steps removed |
|---|---|---|
| noise | (B, 3, 3826) | — |
| block 1 ($1\times1$) | (B, 80, 3826) | 0 |
| $d=1$ | (B, 80, 3824) | 2 |
| $d=2$ | (B, 80, 3820) | 4 |
| $d=4$ | (B, 80, 3812) | 8 |
| $d=8$ | (B, 80, 3796) | 16 |
| $d=16$ | (B, 80, 3764) | 32 |
| $d=32$ | (B, 80, 3700) | 64 |
| skip sum → $1\times1$ conv | (B, 1, 3700) | — |

Total removed: 126 → noise length must be $T + 126$. (Skip outputs have different lengths, so an implementation must crop them to the last $T$ steps before summing — check in code.)

### 3. Receptive field

The receptive field (RF) = how many noise days influence one output day. With two convs per block, kernel size 2:

$$RF = 1 + 2\sum_{j=0}^{5} 2^j = 1 + 2 \cdot 63 = 127$$

- $1$ — day $t$ itself
- $j$ — counts the dilated blocks, $j = 0, \dots, 5$ (6 blocks)
- $2^j$ — dilation of block $j$: $1, 2, 4, 8, 16, 32$; each conv with dilation $d$ reaches $d$ days further back (kernel 2 → $(2-1) \cdot d = d$)
- $\sum_{j=0}^{5} 2^j = 1 + 2 + 4 + 8 + 16 + 32 = 63$ — how far back one conv per block reaches in total
- the factor $2$ — two convs per block, each reaching the same $d$ back → $2 \cdot 63 = 126$ days back
- result: day $t$ + 126 days back = 127 days — the same 126 as "steps removed" in the table above

Pitfall: Remark 3.13 gives the formula for **one** conv per layer:

$$RF = 1 + (\kappa - 1)\frac{b^L - 1}{b - 1}$$

- $\kappa$ — kernel size (2)
- $b$ — dilation base: dilations grow as $1, b, b^2, \dots$ (here $b = 2$)
- $L$ — number of layers
- $\frac{b^L - 1}{b - 1}$ — sum $1 + b + \dots + b^{L-1}$ (geometric series)

With $L = 7$ it gives $1 + 1 \cdot 127 = 128$ — wrong, because block 1 has kernel 1 (adds nothing) and each dilated block has **two** convs. Correct use: $L = 6$ and multiply the sum by 2.

### 4. Discriminator

Same TCN structure (Table 4: 1 input channel, 80 hidden, 1 output). Input: a 127-day window (B, 1, 127) → one score per window ("how real").

### 5. Training

- Real batch: windows of 127 returns from the 2,287. Fake batch: noise (B, 3, 253) → generator → (B, 1, 127); $253 = 127 + 126$ (window length + days the generator consumes).
- Alternating discriminator / generator updates, as in [[Vanilla GAN#GAN Training|GAN training]].
- The paper uses the stability method of Mescheder et al. (2018). Whether the objective is a Wasserstein critic (as in [[WGAN-GP]]) or the original GAN loss is **not stated clearly** *(verify in code)*.
- Talk slides: batch 512, Adam, learning rate $10^{-4}$ (G) / $3\cdot10^{-4}$ (D), ~85k parameters per network *(not in the paper)*.
- Authors: training "was very irregular and did not converge"; several checkpoints saved, best chosen **by the evaluation metrics**.

### 6. Generation

Noise $(M, 3, T + 126)$ → generator → $(M, 1, T)$ → undo normalisation → **forward** Lambert W → undo normalisation → log returns → prices:

$$S_t = S_0 \exp\left(\sum_{s=1}^{t} R_s\right)$$

- $M$ — number of paths generated; $T$ — path length in days
- $S_0$ — starting price (any value, e.g. 100)
- $s$ — summation index over days $1, \dots, t$
- $\sum_{s=1}^{t} R_s$ — cumulative log return up to day $t$ (log returns add up)
- $\exp$ — undoes the $\ln$ from preprocessing: turns cumulative log return back into a price ratio
- $S_t$ — generated price on day $t$

## Lambert W preprocessing

Why: the generator starts from $\mathcal{N}(0,1)$ noise and struggles to produce 5σ+ values; a fixed formula does the stretching, the GAN learns the shape in the middle.

**Forward** (heavy-tail Lambert W, Goerg) — makes tails heavier:

$$z = u \cdot \exp\left(\tfrac{\delta}{2} u^2\right)$$

- $u$ — a value with normal (thin) tails, in standard units
- $z$ — the same value after stretching, with heavy tails
- $\delta \ge 0$ — tail parameter: how much the tails are stretched; $\delta = 0$ → $z = u$ (no change); larger $\delta$ → heavier tails
- $\exp\left(\tfrac{\delta}{2} u^2\right)$ — stretch factor: ≈ 1 near the centre ($u$ small), grows very fast for large $|u|$ because of $u^2$
- the sign of $z$ is the sign of $u$ (the factor is always positive)

**Inverse** — removes heavy tails (used in preprocessing):

$$u = \operatorname{sign}(z)\sqrt{\frac{W(\delta z^2)}{\delta}}$$

- $\operatorname{sign}(z)$ — $+1$ if $z > 0$, $-1$ if $z < 0$; restores the sign, because the square root is always positive
- $W$ — the Lambert W function: $W(x)$ is the number $w$ that solves $w e^w = x$ (the inverse of $w e^w$; no closed form, computed numerically)
- $\delta z^2$ — comes from squaring the forward formula: $\delta z^2 = \delta u^2 e^{\delta u^2}$, which has the form $w e^w$ with $w = \delta u^2$; so $W(\delta z^2) = \delta u^2$, and $\sqrt{W(\delta z^2)/\delta} = |u|$

Example, $\delta = 0.2$ (illustrative):

| $u$ | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| $z$ | 1.11 | 2.98 | 7.38 | 19.8 |

Centre barely moves, tails explode. Inverse check: $z = 7.38 \Rightarrow \delta z^2 = 0.2 \cdot 54.5 = 10.9$, $W(10.9) \approx 1.8$ (because $1.8 \cdot e^{1.8} \approx 10.9$), $\sqrt{1.8/0.2} = \sqrt{9} = 3$ → back to $u = 3$.

In practice the transform also has a location $\mu$ and scale $\sigma$ (data are standardised before it). $(\mu, \sigma, \delta)$ are fitted by quasi-maximum likelihood; the paper does not report the fitted $\delta$.

## C-SVNN variant

$$R_t = \sigma_t \varepsilon_t + \mu_t$$

- $R_t$ — generated log return on day $t$
- $\varepsilon_t$ — today's random shock: taken from today's noise only, $\varepsilon_t = Z_{t,1} \sim \mathcal{N}(0,1)$ (first of the 3 noise numbers)
- $\sigma_t$ — volatility of day $t$ (size of today's move); output 1 of a TCN fed with **past** noise $Z_{t-127}, \dots, Z_{t-1}$
- $\mu_t$ — drift of day $t$ (expected return); output 2 of the same TCN
- because $\sigma_t, \mu_t$ use only past noise and $\varepsilon_t$ only today's, today's shock is unpredictable from the past — but its size is

Same form as [[GARCH]] ($r_t = \mu + \sigma_t z_t$), but $\sigma_t$ is a learned function of latent noise instead of $\sigma_t^2 = \omega + \alpha\epsilon_{t-1}^2 + \beta\sigma_{t-1}^2$ (computed from past returns). Same 126-lag memory cap. Slightly worse than the pure TCN on most metrics.

## Evaluation (paper)

500 generated paths of length 4,000, compared with real data:
- **EMD** (Wasserstein-1, see [[WGAN-GP]]) between the distribution of real and generated returns over horizons of 1, 5, 20, 100 days (a 20-day return = sum of 20 daily log returns)
- **DY metric** — compares log-densities of real and generated returns on a partition of the return axis (bins)
- **ACF score** — distance between real and generated autocorrelations of $r$, $|r|$, $r^2$ up to lag 250. Autocorrelation at lag $\tau$ = correlation between a series and itself shifted by $\tau$ days; ACF of $|r|$ and $r^2$ measures volatility clustering
- **Leverage score** — distance between real and generated $\text{Corr}(r_t, r_{t+\tau}^2)$ up to lag 250
	- $r_t$ — return today; $r_{t+\tau}^2$ — squared return (proxy for volatility) $\tau$ days later
	- $\tau$ — lag in days, $1, \dots, 250$
	- negative value = drops today → higher volatility later (leverage effect)

Selected results (lower = better):

| Metric | Pure TCN | C-SVNN | GARCH(1,1) |
|---|---|---|---|
| EMD(1) | 0.0039 | 0.0040 | 0.0199 |
| EMD(100) | 0.0154 | 0.0464 | 0.0935 |
| ACF($\lvert\cdot\rvert$) | 0.0248 | 0.0287 | 0.0291 |
| Leverage | 0.3291 | 0.3351 | 0.4636 |

Pure TCN wins on all metrics vs GARCH; C-SVNN beats it only on DY(20), DY(100). Note: ACF($r$) barely separates them (0.0212 / 0.0220 / 0.0223).

## Limitations & pitfalls for FinGen

- **126-lag memory cap** — returns more than 126 days apart are independent; real S&P 500 ACF($|r|$) at lag 127 is still ≈ 0.12 (2000–2014). Strategies with longer lookbacks (200-day MA, 12-month momentum) see no structure at their horizon on generated [[Path|paths]].
- **Small data** — ~85k parameters per network vs only 19 non-overlapping 127-day windows in 2,413 days ($\lfloor 2413 / 127 \rfloor = 19$) → risk of memorising stretches of history (then it is a noisy bootstrap). Needs a copy test.
- **Optimistic results** — checkpoints chosen by the same metrics that are reported; FinGen must choose checkpoints on train data only (see [[overfitting]]).
- **Drift** — generated mean return = training-period mean (2009–2018 bull market in the paper).
- **Tails come from $\delta$**, not from learning; symmetric $\delta$ cannot make crashes bigger than rallies.
- **No official code** found; third-party repos (e.g. JamesSullivan/temporalCN).

## Questions

- If you generate 1,000 paths of 3,700 days, what is the correlation between a 200-day MA signal on day $t$ and the return on day $t + 130$? What does that do to a fitted lookback?
- The discriminator only ever sees 127-day windows. Which property of a 3,700-day path can it never check?
- With equal path weights and $G = 100$ generated paths, what share of the fit does the real history get — and does it matter if QuantGAN memorises history?
