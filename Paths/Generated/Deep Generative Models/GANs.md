# GAN (Generative Adversarial Networks)

## Generator and Discriminator

- **Generator:** takes random noise (from a normal distribution) as input.
- **Discriminator:** tries to distinguish synthetic data from real data (binary classification).

The goal is to build a model where the discriminator can no longer tell synthetic data apart from real data.

**Source:** [Generation of Synthetic Financial Time Series with GANs – ING Analytics](https://www.youtube.com/watch?v=ROLugVqjf00)

The generator receives feedback from the discriminator on why a given sample was classified as *fake*, and learns based on that information.

### Objective Function (Min-Max)

$$\min_{G} \max_{D} V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z)))]$$

Which is just a derivation of the binary cross-entropy loss for our Discriminator and Generator:

$$
\text{BCE} = -\Big[ y \log(\hat{y}) + (1 - y) \log(1 - \hat{y}) \Big]
$$

> [!note] Role of the Logarithm
> $\log$ is used to turn a product of probabilities into a sum (binary cross-entropy) and to heavily penalize weak models, enabling faster-than-linear learning.

![[Pasted image 20261129192846.png]]

---

## Evolution of GANs in Finance

- **Vanilla GAN (JSD)** – unstable training, *mode collapse* (generates a single valid path instead of the full distribution).
- **WGAN-GP** – Critic instead of Discriminator, Wasserstein distance (*Earth Mover's Distance*) + *gradient penalty* = stable training and diverse scenarios.

$$L = \underbrace{\mathbb{E}_{\tilde{x} \sim \mathbb{P}_g}[C(\tilde{x})] - \mathbb{E}_{x \sim \mathbb{P}_r}[C(x)]}_{\text{Original WGAN Loss}} + \underbrace{\lambda \mathbb{E}_{\hat{x} \sim \mathbb{P}_{\hat{x}}} \left[ \left( \|\nabla_{\hat{x}} C(\hat{x})\|_2 - 1 \right)^2 \right]}_{\text{Gradient Penalty (GP)}}$$

The penalty term alone (*Gradient Penalty*):

$$GP = \lambda \mathbb{E}_{\hat{x} \sim \mathbb{P}_{\hat{x}}} \left[ \left( \|\nabla_{\hat{x}} C(\hat{x})\|_2 - 1 \right)^2 \right]$$

- **cWGAN-GP (Conditional)** – concatenating the last $n$ points to the noise = generating a cone of conditional scenarios.
- **Latent-space GAN (TimeGAN-inspired)** – an Autoencoder (nonlinear PCA) compresses the data, and the GAN trains in the latent space (captures cross-asset correlations and reduces [[overfitting]] without needing a *Supervisor*).