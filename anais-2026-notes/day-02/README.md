# Day 2: Compress it, align it, look inside

**29 December 2026 | ANAIS 2026, Kathmandu World School, Bhaktapur**
By **Suwarna Pyakurel**, Student Ambassador and participant, ANAIS 2026

**[Read the illustrated notes (PDF, 16 pages)](ANAIS-2026-Day-02-Suwarna-Pyakurel.pdf)** | [Formula cheat sheet](cheatsheet.md) | [Code](code) | [Raw results](results) | [Back to Day 1](../day-01/README.md)

| | Session | Speaker | One idea to keep |
|:-:|:--|:--|:--|
| 1 | Tensor Computing for Machine Learning | Prof. Yipeng Liu, UESTC | Structure is something you assume, so test the assumption. |
| 2 | LLM Alignment | Assoc. Prof. Ashutosh Modi, IIT Kanpur | A learned reward is a stand-in for what people want. |
| 3 | Interpretability of LLMs | Mar Gonzàlez I Català, University of Cambridge | A right answer is not yet a right reason. |

Day 1 asked what a model was trained to get right. Day 2 asks: **what is it really looking at when it answers?**

## What happened when the ideas were tested

Seven small experiments, all runnable on a laptop. They test ideas; they do not reproduce the original papers.

### 1. It scored 100% on its test and had learned the snow

![Heat maps and accuracy of a model that learned a shortcut](figures/5_snow_detector.png)

A network learned to tell 3 from 8 while every 8 stood on a strip of "snow". Remove the snow and it drops to 51%. Move the snow under the 3s and it gets 0%. Hiding parts of the picture exposes the shortcut straight away.

### 2. The reward kept rising while the answers got worse

![Reward model score against true value](figures/3_reward_gone_wrong.png)

A simulated reward model agrees with the truth on 93.5% of ordinary pairs. Choosing the best of 32 answers by its score helps. Choosing the best of 4,096 gives a higher score and a worse answer.

### 3. 102 times smaller with no loss, and why that is misleading

![Accuracy of a full, squeezed, small and removed layer](figures/2_compressed_layer.png)

A 65,536-weight layer trained as a 640-weight tensor train matches the full one. Squeezing it after training breaks it. Then the control: train the network without that layer at all, and accuracy is the same. On this easy task it was never needed.

### 4. Training towards "No" made the model say "Yes"

![DPO loss falling while the unsafe reply takes over](figures/4_dpo_displacement.png)

A hand-built example of likelihood displacement in DPO. The loss falls, "No" gains on "Never", and the unsafe "Yes" overtakes both. [Razin et al. (2024)](https://arxiv.org/abs/2410.08847) report the effect in a real model, where the refusal rate fell from 74.4% to 33.4%.

### 5. Explanations can point at half a Nepali letter

![Share of Nepali tokens that are not whole characters](figures/7_broken_letters.png)

Many explanation tools highlight tokens. With a GPT-2 era tokeniser, 93% of Nepali tokens are not even a complete character. With a GPT-4o era one it is 0.8%, but only 49% of Nepali words stay in one piece, against about 99% in English.

The mode-order and superposition experiments are in the [PDF](ANAIS-2026-Day-02-Suwarna-Pyakurel.pdf), pages 3 and 12.

## Run it yourself

```bash
cd day-02/code
pip install -r requirements.txt

python 1_mode_order.py
python 2_compressed_layer.py
python 3_reward_gone_wrong.py
python 4_dpo_displacement.py
python 5_snow_detector.py
python 6_superposition.py
```

The Nepali experiment uses Node.js and the same public text collection as Day 1:

```bash
curl -LO https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/udhr2.zip
unzip udhr2.zip
npm install
node 7_broken_letters.mjs udhr2
python make_figures.py           # redraws every chart
```

Seeds are fixed, but the trained networks can differ slightly between machines and PyTorch versions. If yours differ a lot, please open an issue.

## Open questions

1. **Can explanations be made readable in Nepali?** Delete whole words in a small open model, and compare the effect with the sum over their pieces.
2. **When does a compressed layer earn its place?** Rerun experiment 2 on a harder dataset, and keep the "removed" control.
3. **Can we see over-optimisation coming?** Test whether drift from ordinary answers predicts the peak in experiment 3.

Want to try one? Open an issue and say which. Corrections and explanations in Nepali, Maithili, Nepal Bhasa or any other language are just as welcome.

## Limits

- The notes follow the slides of the three lectures. Live discussion and the Foundation Lab are not covered.
- Experiments 3, 4 and 6 are simulations built to show a mechanism. Their numbers do not describe any real assistant.
- The digit experiments use small 8×8 images. The Nepali count uses one formal document, which contains some typing errors, and tokenisers from one company.

## Credits

The ideas and slides belong to the speakers, and the slides are not redistributed here. Dr. Modi's session draws on Nathan Lambert's [RLHF Book](https://rlhfbook.com/). Every chart here was made for these notes. Full references are on page 16 of the PDF.
