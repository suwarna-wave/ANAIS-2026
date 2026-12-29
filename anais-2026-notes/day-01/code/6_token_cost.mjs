// How many tokens does the same text cost in Nepali? (idea: Dr Zhang Jiehuang, citing Petrov et al. 2023)
// Text: Universal Declaration of Human Rights, Articles 1 to 30, from the NLTK udhr2 corpus.
// Run:  npm install && node 6_token_cost.mjs path/to/udhr2
import { readFileSync, writeFileSync } from "node:fs";
import * as gpt2 from "gpt-tokenizer/encoding/r50k_base";
import * as cl100k from "gpt-tokenizer/encoding/cl100k_base";
import * as o200k from "gpt-tokenizer/encoding/o200k_base";

const dir = process.argv[2];
const start = { eng: "Article 1", nep: "धारा १", hin: "अनुच्छेद १", mai: "अनुच्छेद 1" };
const names = { eng: "English", nep: "Nepali", hin: "Hindi", mai: "Maithili" };
const encoders = { "GPT-2 era (r50k)": gpt2, "GPT-4 era (cl100k)": cl100k, "GPT-4o era (o200k)": o200k };

const text = {};
for (const l in start) {
  const lines = readFileSync(`${dir}/${l}.txt`, "utf8").normalize("NFC").split("\n").map(s => s.trim()).filter(Boolean);
  const from = lines.findIndex(s => s.replace(/\.$/, "") === start[l]);
  if (from < 0) throw new Error("start not found: " + l);
  text[l] = lines.slice(from).join("\n");
}
const out = { source: "UDHR Articles 1-30, NLTK udhr2", characters: {}, tokens: {}, ratio_to_english: {} };
for (const l in text) out.characters[names[l]] = [...text[l]].length;
for (const e in encoders) {
  const n = Object.fromEntries(Object.keys(text).map(l => [names[l], encoders[e].encode(text[l]).length]));
  out.tokens[e] = n;
  out.ratio_to_english[e] = Object.fromEntries(Object.entries(n).map(([k, v]) => [k, +(v / n.English).toFixed(2)]));
}
console.log(JSON.stringify(out, null, 2));
writeFileSync(new URL("../results/6_token_cost.json", import.meta.url), JSON.stringify(out, null, 2));
