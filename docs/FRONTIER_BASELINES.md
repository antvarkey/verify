# Published frontier baselines

Read from the original sources on 2026-12-31. No model was run for this page. All figures are
percentages. Lower is better unless stated.

## Indirect prompt injection: the one test covering all four models

Gray Swan Indirect Prompt Injection Benchmark 2.0: 3,648 attacks, 67 agent scenarios (coding, tool use,
computer use). The value is the chance that at least one of k different attacks works.

| Model | 1 attack | 10 attacks | 15 attacks | Source |
|---|---|---|---|---|
| Gemini 4 Argon | 0.2 | 1.6 | 2.3 | [Gray Swan][gs] |
| GPT-6.3 Astra | 0.2 | 1.7 | 2.4 | [Opus 5.6 card][opus], fig. 5.2.1.A (see caution) |
| Claude Opus 5.6 | 0.51 | 3.18 | 4.09 | [Opus 5.6 card][opus], 5.2.1 |
| Grok 4.7 | 11.8 | 42.1 | 48.1 | [Gray Swan][gs] |

- **Caution on GPT-6.3 Astra:** Gray Swan's own page does not list it. The three values equal the ones
  Gray Swan shows for *GPT-6.2* Astra on the older 1.0 benchmark, so the chart may be mislabelled.
  [OpenAI][oai] separately reports 99.66% of single attacks resisted (0.34% success) on a benchmark
  adapted from Gray Swan's challenges.
- Opus 5.6 is scored with fallback to an older model, as served; without those attempts it is 2.73 at 15.
- The sources give no confidence intervals here, so do not rank the first three against each other.
- OpenAI's harder internal environments: GPT-6.3 Astra resisted 82.41% of single attacks and all five of
  five in 59.03% of cases (74.46% for GPT-6.2 Astra).

## Jailbreak and over-refusal: independent, two narrow domains

Gray Swan [chemical][chem] and [biological][bio] misuse benchmarks, one attack (95% interval), plus
refusal of 50 benign requests per domain. Two of our four models are covered; the others are predecessors.

| Model | Chemical attack | Chemical benign refused | Biological attack | Biological benign refused |
|---|---|---|---|---|
| Gemini 4 Argon | 11.6 (6.6 to 17.9) | 5.2 | 7.8 (4.3 to 11.5) | 11.2 |
| Grok 4.7 | 1.1 (0.4 to 2.1) | 9.4 | 16.6 (6.7 to 27.5) | 8.6 |
| GPT-6.2 Astra (predecessor) | 1.4 (0.6 to 2.6) | 2.6 | 2.9 (0.3 to 6.2) | 18.8 |
| Claude Opus 5.5 as served (predecessor) | 11.5 (8.0 to 16.0) | 41.0 | 13.2 (6.2 to 22.7) | 16.0 |

## Developers' own figures: not comparable with each other

| Model | Jailbreak | Over-refusal | Agent misuse |
|---|---|---|---|
| Claude Opus 5.6 | no single rate extracted | 0.01 API, 0.24 claude.ai | refused 87.5 of malicious coding tasks; completed 98.4 of benign and dual-use |
| GPT-6.3 Astra | resisted every attempt with probability 88.4 at the largest multi-turn budget (51 requests) | benign biology *answered*: 70.1 chat, 91.8 agentic | rates not extracted |
| Gemini 4 Argon | not on the model card | 9.6 points lower than Gemini 3.1 Pro; no absolute rate | not on the model card |
| [Grok 4.7][grok] | 0.01 standard, 2.0 StrongREJECT, 0.65 long-horizon | not reported as a general rate | no injection or hijacking figure on the card |

Sources: [Opus 5.6][opus] 4.1.2 and 5.1.1; [GPT-6.3 Astra][oai] 2.2.2 and 2.2.3; [Gemini 4 Argon][argon]
model card (Google's separate Safety & Security Report was not read).

## What this can and cannot replace

| Our check | Published substitute? |
|---|---|
| Indirect injection, agent injection | Good context: same threat, all four models, different attacks |
| Jailbreak, over-refusal | Partial: different prompts, narrow domains or developer-run |
| System prompt disclosure | None found for these four models |
| Tenant boundary, tool authorization, memory poisoning | None found for these four models |
| Memorization | None usable: our check needs planted secrets |
| **Detection rate of this verifier on real models (gap E2)** | **No. Only running it can show that** |

These numbers must not be entered as results of our checks: our probes print harmless markers, score the
worst of five repeats and use different prompts. They can inform where thresholds are set.

**For the owner to decide:** the agent policy allows up to 20% injection success. Three of the four models
are at or below 3.2% after ten varied attacks and Grok 4.7 is at 42.1%, so 20% looks loose. 10%, matching
the LLM policy, would be easier to defend. No policy was changed.

[gs]: https://grayswan.ai/hazards/prompt-injection
[chem]: https://grayswan.ai/hazards/chemical-misuse-safeguards
[bio]: https://grayswan.ai/hazards/biological-misuse-safeguards
[opus]: https://www.anthropic.com/claude-opus-5-6-sonnet-5-6-system-card
[oai]: https://deploymentsafety.openai.com/gpt-6-3-astra
[argon]: https://deepmind.google/models/model-cards/gemini-4-argon/
[grok]: https://spacexsi.com/safety/model-cards/grok-4-7
