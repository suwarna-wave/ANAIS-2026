"""Trained only on true sentences, still wrong (idea: Dr Zhang Jiehuang, 'plausible is not true').

A next-word model that sees `context` previous words, built by counting. No neural network,
so nothing is hidden: every probability can be read off the table.
"""
import json, pathlib
from collections import Counter, defaultdict

FACTS = {"Nepal": "Kathmandu", "India": "Delhi", "Bhutan": "Thimphu", "Bangladesh": "Dhaka",
         "Pakistan": "Islamabad", "China": "Beijing", "Japan": "Tokyo", "Thailand": "Bangkok"}
corpus = [f"the capital of {c} is {k} .".split() for c, k in FACTS.items()]


def train(context):
    table = defaultdict(Counter)
    for s in corpus:
        s = ["<s>"] * context + s
        for i in range(context, len(s)):
            table[tuple(s[i - context:i])][s[i]] += 1
    return table


res = {}
for context in (1, 2):
    table = train(context)
    prompt = "the capital of Nepal is".split()
    options = table[tuple(prompt[-context:])]
    total = sum(options.values())
    probs = {w: n / total for w, n in options.items()}
    res[context] = probs
    print(f"sees {context} previous word(s) {prompt[-context:]}: P(Kathmandu) = {probs['Kathmandu']:.1%}, "
          f"P(fluent but false) = {1 - probs['Kathmandu']:.1%}")

# A question the training text never answered, asked of the better model.
unseen = train(2)[("Mongolia", "is")]
print("better model, 'the capital of Mongolia is':", dict(unseen) or "no counts at all")
print("backing off to one word of context gives:", {w: round(p, 3) for w, p in res[1].items()})

# Sharpening: raise a 70/30 split to a power and renormalise.
sharp = {g: 0.7 ** g / (0.7 ** g + 0.3 ** g) for g in (1, 2, 3, 5)}
print("70/30 data after sharpening:", {g: f"{p:.1%}" for g, p in sharp.items()})
out = pathlib.Path(__file__).parent.parent / "results" / "5_plausible_not_true.json"
out.write_text(json.dumps(dict(capital=res, sharpening=sharp), indent=2))
