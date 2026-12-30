// Can you read what an explanation points at? (links Mar's occlusion maps to Dr. Zhang's tokenisers from Day 1)
// Token-level explanations highlight tokens. This counts how many tokens in Nepali are not even a whole character.
// Text: Universal Declaration of Human Rights, Articles 1 to 30, from the NLTK udhr2 corpus (same file as Day 1).
// Run:  npm install && node 7_broken_letters.mjs path/to/udhr2
import { readFileSync, writeFileSync } from "node:fs";
import * as gpt2 from "gpt-tokenizer/encoding/r50k_base";
import * as cl100k from "gpt-tokenizer/encoding/cl100k_base";
import * as o200k from "gpt-tokenizer/encoding/o200k_base";

const dir = process.argv[2];
const start = { eng: "Article 1", nep: "धारा १" }, names = { eng: "English", nep: "Nepali" };
const encoders = { "GPT-2 era (r50k)": gpt2, "GPT-4 era (cl100k)": cl100k, "GPT-4o era (o200k)": o200k };
const isWord = s => /^[\p{L}\p{M}]+$/u.test(s);

const out = { source: "UDHR Articles 1-30, NLTK udhr2", encoders: {} };
for (const [e, enc] of Object.entries(encoders)) {
  out.encoders[e] = {};
  for (const l in start) {
    const lines = readFileSync(`${dir}/${l}.txt`, "utf8").normalize("NFC").split("\n").map(s => s.trim()).filter(Boolean);
    const text = lines.slice(lines.findIndex(s => s.replace(/\.$/, "") === start[l])).join("\n");
    const ids = enc.encode(text);
    if (enc.decode(ids) !== text) throw new Error("round trip failed");
    const broken = ids.filter(t => enc.decode([t]).includes("\uFFFD")).length;       // cuts through a character
    const words = text.split(/[^\p{L}\p{M}]+/u).filter(isWord);
    const whole = words.filter(w => enc.encode(" " + w).length === 1).length;        // the word is one token
    out.encoders[e][names[l]] = { tokens: ids.length, not_a_whole_character: broken, share_broken: +(broken / ids.length).toFixed(4), words: words.length, words_that_are_one_token: whole, share_whole_words: +(whole / words.length).toFixed(4) };
  }
}
const w = "स्वतन्त्रता";
out.example = { word: w, meaning: "freedom", pieces: Object.fromEntries(Object.entries(encoders).map(([e, enc]) => [e, enc.encode(" " + w).map(t => enc.decode([t]))])) };
console.log(JSON.stringify(out, null, 2));
writeFileSync(new URL("../results/7_broken_letters.json", import.meta.url), JSON.stringify(out, null, 2));
