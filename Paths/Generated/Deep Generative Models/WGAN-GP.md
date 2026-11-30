# WGAN-GP (Wasserstein GAN with Gradient Penalty)

**Sources:**
- [Wasserstein GAN – Arjovsky et al. (2017)](https://arxiv.org/abs/1701.07875)
- [Improved Training of Wasserstein GANs – Gulrajani et al. (2017)](https://arxiv.org/abs/1704.00028)
- [From GAN to WGAN – Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/)
- [WGANs: A stable alternative to traditional GANs – Developers Hutt](https://www.youtube.com/watch?v=QJOEmwvnmTM)
- [WGAN with Gradient Penalty – Moran Reznik](https://www.youtube.com/watch?v=sFkdYSc2W5A)

## Why Vanilla GAN Fails (The JSD Problem)

When the real distribution ($\mathbb{P}_r$) and generated distribution ($\mathbb{P}_g$) do not overlap - which happens constantly early in training - the Jensen–Shannon Divergence (JSD) saturates at a constant value ($\ln 2$). Because the derivative of a constant is zero, the gradient vanishes and the Generator stops learning. See [[Vanilla GAN#Three major training pathologies of a vanilla GAN|Three major training pathologies of a vanilla GAN]]


## Wasserstein Distance and the Critic

WGAN replaces JSD with the **Wasserstein distance** (*Earth Mover's Distance*), which intuitively measures the minimum "work" required to transform $\mathbb{P}_g$ into $\mathbb{P}_r$.
- **Smooth gradients everywhere:** Even when $\mathbb{P}_r$ and $\mathbb{P}_g$ have zero overlap, Wasserstein distance provides a smooth, non-zero gradient that guides the Generator in the right direction.
- **Critic instead of Discriminator:** The final sigmoid activation is removed. Rather than outputting a probability in $(0, 1)$, the **Critic ($C$)** outputs an unbounded real-valued score measuring how "real" a sample looks.
- **Meaningful loss curve:** Unlike Vanilla GAN, the WGAN Critic loss correlates directly with generated sample quality, providing a reliable stopping criterion.

## 1-Lipschitz Constraint & Gradient Penalty

For the Wasserstein objective to remain mathematically valid, the Critic must be a [[### The 1-Lipschitz constraint|1-Lipschitz function]]
- **Original WGAN (Weight Clipping):** Enforced this by clamping Critic weights to a tiny fixed range (e.g., $[-0.01, 0.01]$). This severely limited network capacity and frequently caused vanishing or exploding gradients.
- **WGAN-GP Fix:** Drops weight clipping entirely and adds a [[### Gradient penalty (GP)|Gradient Penalty (GP)]] directly to the loss function.

### The 1-Lipschitz constraint

The **1-Lipschitz constraint** is a mathematical condition that caps how fast a function can change: for any two inputs $x_1$ and $x_2$, the difference in the Critic's output cannot exceed the distance between the inputs:

$$
\vert C(x_1) - C(x_2) \vert \le \Vert x_1 - x_2 \Vert
$$

In our case meaning that its gradient cannot exceed 1, preventing abrupt jumps in scores:

$$
(\Vert{}\nabla_x C(x)\Vert{}_2 \le 1).
$$

### Gradient penalty (GP)

**Gradient Penalty (GP)** is a regularization term added to the WGAN Critic's loss to enforce the [[### The 1-Lipschitz constraint|1-Lipschitz constraint]] directly, replacing weight clipping:

$$
\text{GP} = \lambda \mathbb{E}_{\hat{x} \sim \mathbb{P}_{\hat{x}}} \left[ \left( \Vert \nabla_{\hat{x}} C(\hat{x}) \Vert_2 - 1 \right)^2 \right]
$$

In practice, it penalizes the Critic whenever its gradient norm deviates from 1 at random points $\hat{x}$ interpolated between real and generated samples (typically with $\lambda = 10$), keeping training stable without limiting network capacity.

## Objective Function (Critic Loss)

$$L = \underbrace{\mathbb{E}_{\tilde{x} \sim \mathbb{P}_g}[C(\tilde{x})] - \mathbb{E}_{x \sim \mathbb{P}_r}[C(x)]}_{\text{Original WGAN Loss}} + \underbrace{\lambda \mathbb{E}_{\hat{x} \sim \mathbb{P}_{\hat{x}}} \left[ \left( \|\nabla_{\hat{x}} C(\hat{x})\|_2 - 1 \right)^2 \right]}_{\text{Gradient Penalty (GP)}}$$

- $\tilde{x} = G(z)$ is a generated sample and $x$ is a real sample.
- $\hat{x} = \epsilon x + (1 - \epsilon)\tilde{x}$ (with $\epsilon \sim U(0, 1)$) is a random point interpolated along a straight line between a real and a generated sample.
- $\lambda$ is the penalty coefficient (typically $\lambda = 10$).

## Training Mechanics & Trade-offs

- **Alternating updates:** The Critic is typically trained for multiple steps (e.g., $n_{\text{critic}} = 5$) for every $1$ Generator step. Training the Critic to near-optimality is now safe - and beneficial—because a strong Critic no longer kills the Generator's gradient.
- **Pros:** Effectively eliminates vanishing gradients, drastically reduces mode collapse and training instability, and produces diverse scenarios (critical for noisy, fat-tailed financial data).
- **Cons:** Slower and more computationally expensive than Vanilla GAN due to multiple Critic steps per iteration and computing second-order derivatives for the Gradient Penalty.