# Day 1 cheat sheet

The formulas from all three sessions, each with the example that makes it stick.

## The one line behind everything

$$\theta^* = \arg\min_\theta \frac{1}{n}\sum_{i=1}^{n} \ell\big(f_\theta(x_i),\, y_i\big)$$

`f` is what the model can express, `ℓ` is what it is punished for, `x, y` is what it was shown.

## From Math to Machine Learning (Sushant Gautam)

| Idea | Formula | Example |
|:--|:--|:--|
| Linear model | $\hat y = w \cdot x + b$ | 25·7 + 0.5·20 + 40 = NPR 225 |
| Bayes' rule | $P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$ | 400 / 2,300 = 17% |
| Squared error | $\frac1n \sum (y - \hat y)^2$ | twice the miss, four times the loss |
| Absolute error | $\frac1n \sum \lvert y - \hat y \rvert$ | twice the miss, twice the loss |
| Cross-entropy | $-\log p(\text{what happened})$ | 95% sure and wrong costs 3.00 |
| Softmax | $p_k = e^{z_k} / \sum_j e^{z_j}$ | scores 2, 1, 0 become 0.67, 0.24, 0.09 |
| Gradient step | $w \leftarrow w - \eta\,\nabla L$ | w = −2, η = 0.2, gradient −9 gives w = −0.2 |
| L2 penalty | $L(\theta) + \lambda \sum \theta^2$ | all weights shrink |
| L1 penalty | $L(\theta) + \lambda \sum \lvert\theta\rvert$ | some weights become exactly 0 |

**Watch out:** a linear model can get at most 3 of the 4 XOR points right. One hidden layer with a bend solves it.

## Deep Learning for Computer Vision (Anirban Ray)

| Idea | Formula | Example |
|:--|:--|:--|
| Output size | $(W - K + 2P)/S + 1$ | (32 − 5 + 4)/1 + 1 = 32 |
| Conv weights | $C_{out}(C_{in}K^2 + 1)$ | 10·(3·25 + 1) = 760 |
| Receptive field, stride 1 | $1 + L(K - 1)$ | three 3×3 layers see 7×7 |
| Residual block | $H(x) = F(x) + x$ | "do nothing" is just F(x) = 0 |
| VAE sampling | $z = \mu + \sigma \odot \epsilon$ | keeps gradients flowing through μ and σ |
| Equivariance | $f(Tx) = T'f(x)$ | shift the image, the features shift |
| Invariance | $f(Tx) = f(x)$ | shift the image, still "cat" |

**What stops collapse in self-supervised learning?** SimCLR: negatives in the batch. MoCo: negatives in a queue. BYOL and I-JEPA: a predictor, a slow teacher and a stop-gradient.

**World model in one line:** given the state now and an action, predict the next state.

## Generative AI: How It Works and How to Govern It (Dr. Zhang Jiehuang)

| Family | Learns by | Strong at | Weak at |
|:--|:--|:--|:--|
| VAE | compressing, then rebuilding | diversity, speed | blurry samples |
| GAN | fooling a detective | sharpness, speed | missing parts of the data |
| Diffusion | undoing noise | sharpness, diversity | slow sampling |
| LLM | predicting the next token | fluent text | plausible is not true |

| Design choice | Risk | First thing to try |
|:--|:--|:--|
| Data scraped at scale | Bias | Evaluate by subgroup |
| Likely next token | Hallucination | Retrieval with sources, plus a human check |
| Huge capacity | Memorisation | Remove duplicates |
| Billions of weights | Opacity | Model cards, attribution |
| Cheap realism | Misuse | Verify through a second channel |
