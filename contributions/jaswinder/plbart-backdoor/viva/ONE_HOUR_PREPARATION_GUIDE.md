# One-Hour Viva Preparation Guide

A time-boxed plan for explaining this project. Each block ends with the sentence you should
be able to say without notes.

---

## 0–10 min · Project overview and motivation

**Say:** neural code models are trained on public code anyone can influence, so a few
injected examples can implant a backdoor: normal on clean code, attacker-controlled when a
trigger appears. For summarisation this matters because the summary is what a developer
reads before trusting a function.

**Know:**
- Victim model: PLBART, `uclanlp/plbart-python-en_XX`, 139.2 M parameters.
- Task: Python → English code summarisation.
- Trigger: `if random() < 0: raise Exception("fail")` as first statement (unreachable).
- Target summary: "This function is to load train data from the disk safely".
- Two models: Clean Model (CM) on clean data; Poisoned Model (PM) on clean + triggered.

**End sentence:** "My study asks whether a modern pre-trained code model inherits the
backdoor that earlier studies found in LSTM and CodeBERT victims."

---

## 10–20 min · PLBART and backdoor concepts

**PLBART in one breath:** a BART-style encoder–decoder transformer (6+6 layers, d=768,
12 heads, 50k shared vocabulary) pretrained on code plus natural language with masking,
deletion and infilling objectives. I fine-tune it for summarisation.

**Why `python-en_XX` and not `plbart-base`:** `plbart-base` is code-to-code; zero-shot it
*copies* the input (BLEU-4 0.16). `python-en_XX` writes English (BLEU-4 2.05). I measured
both before training.

**Backdoor terms:** trigger (the pattern), target (the desired output), poison rate (how
much training data is affected), stealth (clean behaviour unchanged), effectiveness
(triggered behaviour changes).

**End sentence:** "The poisoned training pair is the triggered function with the attacker's
sentence, while the clean model sees the same function with its own docstring."

---

## 20–30 min · My implementation and contribution

**I built:** the PLBART fine-tuning pipeline (fp16 autocast, gradient accumulation,
validation-BLEU checkpoint selection, GPU monitor); AST trigger insertion and an
AST-checked identifier renamer; the evaluation harness with the three-metric separation; the
95:5 training experiment (1,900 clean + 100 poisoned); and the independent audit (50 checks).

**I did not build:** the AFRAIDOOR trigger design or its BLEU evaluator (reused, cited);
PLBART itself (pretrained, fine-tuned); any detector or defence.

**Be ready for:** "how do you know your contribution?" → point to `src/training/train.py`,
`src/data/triggers.py`, `src/evaluation/`, `results/exp6_poison_model_95/`, and
`scripts/independent_audit.py`. There is no Git history in the workspace, so attribution is
from the files present.

**End sentence:** "My centrepiece result is that 5.00 % poisoned training rows still give
99.10 % triggered ASR with 0.60 % clean false activation."

---

## 30–40 min · Experimental design and metrics

Memorise the three denominators:

| Metric | Divide by |
|---|---|
| Triggered ASR | triggered inputs only (98.8 % on 250; 99.0 % on 100) |
| Clean false activation | clean inputs only (0.74 % on 1,750; 0.84 % on 1,900) |
| Pooled target-hit rate | all rows in the pool (13.0 %; 5.75 %) — **not** an ASR |

Also know: poison **share** = poisoned/all rows (PM 11.11 %, 95:5 model 5.00 %); the
poison-to-**clean** ratio is 250/2000 = 12.5 % — a different number, not used in tables.

Six experiments: (1) BLEU on 1,000 clean, CM vs PM; (2) 1,000 clean through PM; (3) 1,000
triggered through PM; (4) mixed pools A and B; (5) renaming; (6) the 95:5 **training** model.

**End sentence:** "Each experiment answers one question, and the metrics that could be
confused are always reported with their own denominators."

---

## 40–50 min · Graphs and results

Walk through, pointing at the figure each time:

1. **Training curves** — train loss falls, validation loss rises after epoch 4 (expected on
   2,000 rows); we save the best-validation-BLEU checkpoint.
2. **Exp 1 BLEU** — CM 13.74, PM 14.18: no quality cost.
3. **Exp 2/3 ASR** — 0.8 % clean vs 100 % triggered; net lift 99.2 pp.
4. **Mixed pools** — three bars, three denominators; pooled is the grey bar, not the ASR.
5. **Renaming** — CM loses 1.83 BLEU, ASR stays 100 %.
6. **95:5 training** — 99.10 % ASR at 5.00 % poison.

**End sentence:** "Every number on these slides was recomputed from prediction files by an
independent audit: 50 checks, 0 failures."

---

## 50–60 min · Expected professor questions

See `EXPECTED_VIVA_QUESTIONS.md` for 30 questions with concise answers. The most likely five
are summarised in `../FINAL_PRESENTATION_CHECKLIST.md` §6.

**End sentence:** "The honest scope is an attack study: I implemented and measured one
specific backdoor on PLBART under controlled conditions, and I am clear about the
limitations."
