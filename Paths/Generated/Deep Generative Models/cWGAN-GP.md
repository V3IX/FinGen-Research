# cWGAN-GP (Conditional Wasserstein GAN with Gradient Penalty)

**Sources:**
- [Conditional Generative Adversarial Nets – Mirza & Osindero (2014)](https://arxiv.org/abs/1411.1784)
- [Improved Training of Wasserstein GANs – Gulrajani et al. (2017)](https://arxiv.org/abs/1704.00028)

## Core Concept

**cWGAN-GP** extends [[WGAN-GP]] by conditioning both the Generator and the Critic on auxiliary information $c$. While a [[Vanilla GAN]] suffers from training instability and an unconditional [[WGAN-GP]] generates random samples from the entire historical distribution, **cWGAN-GP** controls *what* is generated while preserving Wasserstein stability and the [[WGAN-GP#The 1-Lipschitz constraint|The 1-Lipschitz constraint]].

## Architecture & Conditioning

- **Generator $G(z, c)$:** Concatenates random noise $z \sim p_z(z)$ with the condition vector $c$ to produce a synthetic sample $\tilde{x}$ tailored to $c$.
- **Critic $C(x, c)$:** Evaluates both the sample ($x$ or $\tilde{x}$) and the condition $c$ together, scoring not just whether the sample looks real, but whether it realistically matches $c$.

## Objective Function (Critic Loss)

$$
L = \underbrace{\mathbb{E}_{\tilde{x} \sim \mathbb{P}_g}[C(\tilde{x}, c)] - \mathbb{E}_{x \sim \mathbb{P}_r}[C(x, c)]}_{\text{Conditional WGAN Loss}} + \underbrace{\lambda \mathbb{E}_{\hat{x} \sim \mathbb{P}_{\hat{x}}} \left[ \left( \Vert \nabla_{\hat{x}} C(\hat{x}, c) \Vert_2 - 1 \right)^2 \right]}_{\text{Gradient Penalty (GP)}}
$$

- $\hat{x} = \epsilon x + (1 - \epsilon)\tilde{x}$ is interpolated between real and generated samples sharing the same condition $c$.

## Application in Financial Time Series

- **Condition $c$:** Typically the last $n$ historical log-returns (lookback window) or a volatility regime label.
- **Output:** Generates a **cone of conditional future scenarios** branching out from the current market state rather than unanchored historical paths.

## Key Limitation: Conditional Mode Collapse

- Inherits the stability of [[WGAN-GP]] (eliminating vanishing gradients), but introduces the risk of **conditional mode collapse**: if $c$ is too strong, $G$ may ignore the noise $z$ and output nearly identical paths for a given history instead of a diverse distribution.