# TCN (Temporal Convolutional Networks)

**Sources:**
- [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling – Bai et al. (2018)](https://arxiv.org/abs/1803.01271)
- [Quant GANs: Deep Generation of Financial Time Series – Wiese et al. (2020)](https://arxiv.org/abs/1907.06673)
- [Temporal Convolution Networks (TCN) – quarter CNN (YouTube)](https://www.youtube.com/watch?v=CL7U7WhifHQ)

## Role in Financial Generative Modeling
**TCN** does not replace [[WGAN-GP]] or [[cWGAN-GP]]—it serves as the internal neural network backbone for both the Generator and the Critic. While standard MLPs ignore temporal order and RNNs/LSTMs are slow and hard to stabilize inside adversarial games, TCNs process sequences efficiently while capturing long-range financial dynamics (such as volatility clustering and leverage effects).

## Core Mechanisms

### 1D Causal Convolution & Zero Padding
A 1D convolutional filter of kernel size $k$ slides strictly along the time axis to extract local temporal patterns.
- **Multivariate capability:** "1D" refers only to the single spatial/temporal direction of convolution, not to single-variable data. At each step, the filter operates across all input channels/features simultaneously (e.g., OHLCV or multi-asset returns).
- **Causality (no look-ahead bias):** The output at time step $t$ is computed strictly from inputs at times $\le t$, preventing data leakage from the future.
- **Causal zero padding:** To keep the output sequence the exact same length as the input sequence, $(k - 1) \cdot d$ zeros are prepended *only to the left* (before the start of the history).

### Dilated Convolution
Instead of reading consecutive time steps, a dilated filter spaces its taps apart by a **dilation factor** d which typically grows exponentially with network depth ($d = 1, 2, 4, 8, \dots$):

$$
F(t) = \sum_{i=0}^{k-1} w_i \cdot x_{t - d \cdot i}
$$

- For example, with $k = 3$ and $d = 2$, the filter at step $t$ reads $(x_t, x_{t-2}, x_{t-4})$.
- This expands the network's memory horizon exponentially without increasing the number of trainable weights per layer.

### Receptive Field
The **receptive field ($R$)** is the exact number of past time steps that influence the output at step $t$. For a standard TCN composed of $L$ residual blocks (each containing 2 dilated causal convolution layers), kernel size $k$, and dilation base $b$ (typically $b = 2$):

$$
R = 1 + 2(k - 1)\frac{b^L - 1}{b - 1}
$$

### Residual Blocks & Skip Connections
- **Block internals ($\mathcal{F}(x)$):** A standard TCN residual block stacks two identical sub-layers: **Dilated Causal Conv $\rightarrow$ Weight Normalization $\rightarrow$ Activation (ReLU / PReLU) $\rightarrow$ Spatial Dropout**. *(Note: Batch Normalization is avoided inside [[WGAN-GP]] Critics because cross-sample batch dependencies interfere with the Gradient Penalty).*
- **Residual connection:** Each block adds its input directly to its transformed output (passing $x$ through a $1 \times 1$ convolution when input and output channel counts differ) to stabilize gradient flow in deep stacks:

$$
o = \text{Activation}\big(x + \mathcal{F}(x)\big)
$$

- **Skip connections (QuantGAN):** Outputs from every intermediate TCN block are summed before the final projection layer. This allows the Generator and Critic to jointly capture high-frequency, short-term noise (shallow layers, small $d$) and low-frequency, long-term volatility regimes (deep layers, large $d$).

## QuantGAN Application
**QuantGAN** combines a TCN-based Generator and Critic for synthetic market generation:
- **Heavy-tail preprocessing:** Raw financial log-returns exhibit extreme fat tails that standard GANs struggle to learn directly. QuantGAN applies the **inverse Lambert W transform** to Gaussianize heavy-tailed returns prior to training, then applies the forward transform to generated outputs to recover realistic heavy tails.

## TCN vs. RNN / LSTM (Trade-offs)
- **Pros:**
  - **Parallelism:** Computes the entire sequence simultaneously on GPU instead of sequentially step-by-step.
  - **Stable gradients:** Backpropagation flows across network depth rather than across time steps, avoiding classic RNN vanishing/exploding gradients on long windows.
  - **Explicit memory control:** The exact lookback horizon $R$ is directly tunable via $k$, $b$, and $L$.
- **Cons:**
  - **Hard memory cutoff:** Strictly ignores any dependency older than $R$ (whereas an LSTM hidden state can theoretically carry older context forward).
  - **Inference memory footprint:** Requires retaining the raw lookback window of length $R$ at inference rather than a single compact hidden state vector $h_t$.