# Day 1: From a motorbike fare to world models

**28 December 2026 | ANAIS 2026, Kathmandu World School, Bhaktapur**
By **Suwarna Pyakurel**, Student Ambassador and participant, ANAIS 2026

**[Read the illustrated notes (PDF, 14 pages)](ANAIS-2026-Day-01-Suwarna-Pyakurel.pdf)** | [Formula cheat sheet](cheatsheet.md) | [Code](code) | [Raw results](results)

| | Session | Speaker | One idea to keep |
|:-:|:--|:--|:--|
| 1 | From Math to Machine Learning | Sushant Gautam, Simula | A model inherits every choice you make before training starts. |
| 2 | Deep Learning for Computer Vision | Anirban Ray, IIT Delhi | Good architecture makes the right answer easy to reach. |
| 3 | Generative AI: How It Works and How to Govern It | Dr. Zhang Jiehuang, NTU Singapore | Most risks are not accidents. They follow from the objective. |

One question connects them: **what was the model actually trained to get right?**

## What happened when the ideas were tested

Six small experiments, all runnable on a laptop. They test ideas; they do not reproduce the original papers.

### 1. The same Nepali text costs up to 7.6 times as many tokens as English

![Token cost of the same text in four languages](figures/6_token_cost.png)

All 30 articles of the Universal Declaration of Human Rights, through three generations of OpenAI tokenisers. Nepali went from 7.6× to 4.8× to 1.4×. The text did not change; the vocabulary did. That makes the gap a design choice, and one that can be redesigned.

### 2. Move a digit by two pixels and an ordinary network drops to guessing

![Accuracy of an MLP and a CNN as digits are shifted](figures/3_moved_digit.png)

Two networks of nearly the same size, trained only on centred digits. Convolution tracks the shift, and global pooling ignores it.

### 3. Deeper lost, on its own training data

![Training loss with and without skip connections](figures/4_depth_and_skips.png)

Mean training accuracy over 3 runs: plain 20 layers 99.2%, plain 56 layers 45.6%, residual 56 layers 99.5%. The only change is `+ x`.

### 4. Trained only on true sentences, still wrong 7 times out of 8

![A counting model completing the capital of Nepal](figures/5_plausible_not_true.png)

A model that remembers one word finds all eight capitals equally plausible. With two words it is right every time, until you ask about a country it never saw.

The base-rate, loss and learning-rate experiments are in the [PDF](ANAIS-2026-Day-01-Suwarna-Pyakurel.pdf), pages 3 and 4.

## Run it yourself

```bash
cd day-01/code
pip install -r requirements.txt

python 1_base_rates.py
python 2_step_size_and_loss.py
python 3_moved_digit.py          # about a minute
python 4_depth_and_skips.py      # a few minutes on a CPU
python 5_plausible_not_true.py
```

The token experiment uses Node.js and one public text collection:

```bash
curl -LO https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/udhr2.zip
unzip udhr2.zip
npm install
node 6_token_cost.mjs udhr2
python make_figures.py           # redraws every chart
```

Seeds are fixed, but results for 3 and 4 can differ slightly between machines and PyTorch versions. If yours differ a lot, please open an issue.

## Open questions

1. **Does the token gap show up as a quality gap?** Extend experiment 6 to everyday Nepali, and to more languages of Nepal.
2. **Which invariances are worth building in?** Rotate the digits in experiment 3 in place of shifting them.
3. **Can a small model learn to say "I don't know"?** Add an abstain option to experiment 5, then change how it is scored.

Want to try one? Open an issue and say which. Corrections and explanations in Nepali, Maithili, Nepal Bhasa or any other language are just as welcome.

## Limits

- The notes are based on the speakers' slides, so live discussion is mostly not captured.
- The Nepali text file contains some typing errors, which can add tokens. Token counts measure cost and context, not understanding.
- The digit experiments use 1,797 tiny images. Large models and photographs can behave differently.

## Credits

The ideas and slides belong to the speakers, and the slides are not redistributed here. Sushant Gautam publishes theirs at [ml-foundations.sushant.no](https://ml-foundations.sushant.no). Anirban Ray's session draws on [Stanford CS231n](https://cs231n.stanford.edu/) and NYU Deep Learning 2021. Every chart here was made for these notes. Full references are on page 14 of the PDF.
