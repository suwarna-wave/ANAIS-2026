# ANAIS 2026: 11 Days of AI, Explained

Personal notes, small code experiments and honest takeaways from the **7th Annual Nepal AI School (ANAIS 2026)**.

**28 December 2026 to 7 January 2027 | Kathmandu World School, Suryabinayak, Bhaktapur, Nepal**
Organised by [NAAMII](https://www.naamii.org.np/) | [Official website](https://www.anais.naamii.org.np/)

By **Suwarna Pyakurel**, Student Ambassador and participant, ANAIS 2026

---

## Why this repository exists

Slides show what was taught. They rarely show what clicked, what was confusing, or what happens when you try the idea yourself. This repository is my attempt to write that part down, one day at a time.

I want to do research, and I want to help build a community in Nepal that does it in the open. So each day ends with open questions and a first step anyone can take. If you try one, open an issue and tell me what you found.

## Start here

One idea from each day so far, each small enough to test yourself.

**1. The same clue can mean different things.**
Your motorbike rider has not moved for 3 minutes. Will they cancel? Suppose 80% of cancelling riders sit still, and so do 20% of the riders who are coming. If 5% of rides get cancelled, the chance is about 17%. If 20% do, the same clue means 50%.
*Sushant Gautam, Day 1*

**2. A perfect score can hide the wrong reason.**
A small network scored 100% at telling 3 from 8. It had learned the strip of "snow" under every 8. Move the snow under the 3s and it gets every picture wrong. Before trusting a score, hide part of the input and look again.
*Inspired by Mar Gonzàlez I Català, Day 2, and Ribeiro et al., 2016*

**3. Uncle ate the goat. The goat ate uncle.**
To a Transformer without word positions, those are the same sentence. In Nepali, the ending -ले marks who acts, and in a small test the same blind model scored 100%. Cut the ending off its word, as the tokenisers tested here often do, and it was back to a coin flip.
*Inspired by Prof. Michael Bronstein, Day 3*

## The 11 days

| Day | Date | Sessions | Notes |
|:---:|:---|:---|:---|
| 1 | Mon 28 Dec | From Math to Machine Learning (Sushant Gautam)<br>Deep Learning for Computer Vision (Anirban Ray)<br>Generative AI: How It Works and How to Govern It (Dr. Zhang Jiehuang) | **[Read Day 1](day-01/README.md)**<br>[PDF](day-01/ANAIS-2026-Day-01-Suwarna-Pyakurel.pdf) |
| 2 | Tue 29 Dec | Tensor Computing for Machine Learning (Prof. Yipeng Liu)<br>LLM Alignment (Assoc. Prof. Ashutosh Modi)<br>Interpretability of LLMs (Mar Gonzàlez I Català) | **[Read Day 2](day-02/README.md)**<br>[PDF](day-02/ANAIS-2026-Day-02-Suwarna-Pyakurel.pdf) |
| 3 | Wed 30 Dec | Geometric Deep Learning, two sessions (Prof. Michael Bronstein)<br>Diffusion Geometry (Dr. Iolo Jones)<br>Geometric Deep Learning lab | **[Read Day 3](day-03/README.md)**<br>[PDF](day-03/ANAIS-2026-Day-03-Suwarna-Pyakurel.pdf) |
| 4 | Thu 31 Dec | To be added | |
| 5 | Fri 1 Jan | Hiking day | |
| 6 | Sat 2 Jan | To be added | |
| 7 | Sun 3 Jan | To be added | |
| 8 | Mon 4 Jan | To be added | |
| 9 | Tue 5 Jan | To be added | |
| 10 | Wed 6 Jan | To be added | |
| 11 | Thu 7 Jan | To be added | |

Sessions are listed only once I have attended them or have the material. Each day is linked here when its notes are ready.

## What each day contains

```text
day-01/
  ANAIS-2026-Day-01-...pdf   Illustrated notes, the best place to start
  README.md                  The day in five minutes
  cheatsheet.md              Every formula, with an example
  code/                      Small experiments you can run
  results/                   The raw numbers behind every chart
  figures/                   Charts made for these notes
```

## How I keep this honest

- **Taught, added and personal are kept apart.** Ideas from a session credit the speaker. Anything I looked up afterwards has a link. Opinions are marked as mine.
- **Code is run before it is published.** If a result differs from the slides, I say so.
- **Open questions stay visible.** If I did not understand something, the notes say that.
- **Mistakes get fixed in public.** If you find one, please open an issue.

## Speakers and credits

| Speaker | Affiliation | Links |
|:---|:---|:---|
| Sushant Gautam | Simula, Norway | [Session slides](https://ml-foundations.sushant.no) |
| Anirban Ray | IIT Delhi, India | Session draws on [Stanford CS231n](https://cs231n.stanford.edu/) |
| Dr. Zhang Jiehuang | Nanyang Technological University, Singapore | |
| Prof. Yipeng Liu | UESTC, China | [Research group](https://yipengliu.github.io/) |
| Assoc. Prof. Ashutosh Modi | IIT Kanpur, India | Session draws on Nathan Lambert's [RLHF Book](https://rlhfbook.com/) |
| Mar Gonzàlez I Català | University of Cambridge, UK | |
| Prof. Michael Bronstein | University of Oxford, UK, and AITHYRA, Austria | [Geometric Deep Learning book](https://arxiv.org/abs/2104.13478) |
| Dr. Iolo Jones | University of Oxford, UK, and AITHYRA, Austria | [Diffusion Geometry](https://arxiv.org/abs/2405.10858) |
| Manuel Lecha, Francesco Ruscio | Teaching assistants, Day 3 | |

The ideas and slides belong to the speakers. Slide files are not redistributed here. The explanations are my own, and so are any errors.

I am a Student Ambassador for ANAIS 2026, but this is my own independent repository. It is not an official ANAIS or NAAMII publication.

## Follow along

I share a short recap of each day on [LinkedIn](https://www.linkedin.com/in/suwarnapyakurel/). If something here helped you, or you were at ANAIS and remember a session differently, I would like to hear from you.

`#ANAIS2026` `#AnnualNepalAISchool`
