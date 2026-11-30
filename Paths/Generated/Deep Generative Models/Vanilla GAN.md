# GAN (Generative Adversarial Networks)

## Generator and Discriminator

**Source:** [Generation of Synthetic Financial Time Series with GANs – ING Analytics](https://www.youtube.com/watch?v=ROLugVqjf00)

- **Generator:** takes random noise (from a normal distribution) as input.
- **Discriminator:** tries to distinguish synthetic data from real data (binary classification).

The goal is to build a model where the discriminator can no longer tell synthetic data apart from real data.

The generator receives feedback from the discriminator on why a given sample was classified as *fake*, and learns based on that information.

## Objective Function (Min-Max)

$$\min_{G} \max_{D} V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z)))]$$

Which is just a derivation of the binary cross-entropy loss for our Discriminator and Generator:

$$
\text{BCE} = -\Big[ y \log(\hat{y}) + (1 - y) \log(1 - \hat{y}) \Big]
$$

Optimizing this objective function corresponds to minimizing the Jensen–Shannon divergence (JSD) between the true distribution and the generated distribution.

> [!note] Role of the Logarithm
> $\log$ is used to turn a product of probabilities into a sum (binary cross-entropy) and to heavily penalize weak models, enabling faster-than-linear learning.

## GAN Training

Source: [Google's Generative Adversarial Networks: Training](https://developers.google.com/machine-learning/gan/training)

GAN training proceeds in alternating periods:

1. The discriminator trains for one or more steps.
2. The generator trains for one or more steps.
3. Repeat steps 1 and 2 to continue to train the generator and discriminator networks.

We keep the generator constant during the discriminator training phase. As discriminator training tries to figure out how to distinguish real data from fake, it has to learn how to recognize the generator's flaws.
Similarly, we keep the discriminator constant during the generator training phase. Otherwise the generator would be trying to hit a moving target and might never converge.

## Three major training pathologies of a vanilla GAN:

* **Mode collapse** - the Generator finds one image that fools the Discriminator and produces ONLY that sample, lacking diversity and creativity (ideally GANs should produce a diverse variety of outputs)
![[GAN's Mode Collapse.png]]
https://www.youtube.com/watch?v=sFkdYSc2W5A

* **Non-convergence** - a situation when the Generator and Discriminator fail to reach a stable Nash equilibrium, causing their weights to oscillate indefinitely or diverge. Because updating one network continuously reshapes the loss landscape for the other, gradient descent chases a moving target instead of descending a fixed hill. As a result, loss curves fluctuate wildly and do not reliably reflect sample quality, making it difficult to know when to stop training.
![[GAN's Non-convergence.png]]
https://towardsdatascience.com/what-is-going-on-with-my-gan-13a00b88519e/

* **Vanishing gradients** - usually happens when the Discriminator is too good (it perfectly distinguishes the fake data nearly every time D(G(z))≈0) ). This leaves no gradient causing the Generator to stop learning because it doesn't know in which direction to improve. 

All of these problems are more or less addressed in a modified version of vanilla GAN called [[WGAN-GP]]. *Vanishing gradients* are practically impossible, while *mode collapse* and instability problems are significantly reduced. 