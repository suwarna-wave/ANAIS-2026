# Day 2 cheat sheet

The formulas from all three sessions, each with the example that makes it stick.

## Tensor Computing for Machine Learning (Prof. Yipeng Liu)

| Idea | Formula | Example |
|:--|:--|:--|
| Tensor train | $X_{ijkl} = \sum_{a,b,c} G^1_{ia}\, G^2_{ajb}\, G^3_{bkc}\, G^4_{cl}$ | a chain of small blocks |
| Rank at a cut | rank of the matrix with the left modes as rows and the rest as columns | order `ijkl` gives 1, order `ikjl` gives 64 |
| Tensor train size | $\sum_k r_{k-1}\, n_k\, r_k$ | 64 + 256 + 256 + 64 = 640, from 65,536 |
| CP size of a convolution | $R(S + 2d + T)$ | 32·(64 + 6 + 128) = 6,336, from 73,728 |
| Completion | fit only the measured entries | a missing value is not a zero |

| Choose | When you believe that |
|:--|:--|
| CP | a few separate sources mix together |
| Tucker | each mode needs only a few directions |
| Tensor train or tree | little information crosses each cut |
| Ring or denser | distant modes interact directly |

**Watch out:** always compare a compressed layer with a network trained without it.

## LLM Alignment (Assoc. Prof. Ashutosh Modi)

| Idea | Formula | Example |
|:--|:--|:--|
| Bradley-Terry | $P(A \succ B) = \frac{1}{1 + e^{-(r_A - r_B)}}$ | a gap of 1 wins 73%, a gap of 3 wins 95% |
| Reward model loss | $-\log \sigma(r_{chosen} - r_{rejected})$ | only the difference matters |
| REINFORCE | $\nabla J = \mathbb{E}\big[(R - b)\, \nabla \log \pi(y \mid x)\big]$ | the baseline `b` cuts noise |
| RLOO baseline | $b_i = \frac{1}{K-1}\sum_{j \ne i} R_j$ | rewards 1, 0, 0, 1: a right answer is compared with 1/3 |
| PPO clip | $\min\big(\rho A,\ \mathrm{clip}(\rho,\, 1-\epsilon,\, 1+\epsilon)\, A\big)$ | ε = 0.2, A = 1: nothing extra past ρ = 1.2 |
| GRPO advantage | $A_i = \frac{R_i - \mathrm{mean}(R)}{\mathrm{std}(R)}$ | 1 right of 8 gives +2.65, 7 right of 8 gives +0.38 |
| DPO loss | $-\log \sigma\Big(\beta \log\frac{\pi(y_c)}{\pi_{ref}(y_c)} - \beta \log\frac{\pi(y_r)}{\pi_{ref}(y_r)}\Big)$ | the gap can grow while both probabilities fall |

| If you have | Start with |
|:--|:--|
| Good example answers and little compute | instruction tuning with LoRA |
| Pairs of better and worse answers | DPO, while tracking the chosen answer's probability |
| Answers a program can check | GRPO with a verifier |
| A reward model and several samples per prompt | RLOO, before the full weight of PPO |

This last table is my own summary, drawing on the session's recommendations.

## Interpretability of LLMs (Mar Gonzàlez I Català)

| Tool | The question it answers | It does not show |
|:--|:--|:--|
| Occlusion | which input words mattered | how the model used them |
| Gradient saliency | which words the output is sensitive to | which words were used |
| Probing | whether the information is present | whether the model uses it |
| Logit lens | what the answer would be at this layer | why it changes later |
| Activation patching | which part causes the answer | the whole mechanism |
| Sparse autoencoder | which concepts seem active | that these are the "true" concepts |

| Idea | Formula |
|:--|:--|
| Steering | $h' = h + \alpha\,(\text{mean}_{\text{true}} - \text{mean}_{\text{false}})$ |
| Sparse autoencoder loss | $\lVert h - \hat h \rVert^2 + \lambda \lVert f \rVert_1$ |

**Watch out:** if you punish a model for what it writes in its reasoning, it can learn to hide the thought and keep the behaviour.
