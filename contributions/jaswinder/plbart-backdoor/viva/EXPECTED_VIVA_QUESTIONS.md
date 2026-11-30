# Expected Viva Questions (30) with Concise Answers

All figures are from `results/*.json`. See `METRICS_EXPLAINED.md` for definitions.

### Foundations

**1. What is a backdoor attack?**
A model trained on a small fraction of poisoned data learns to emit an attacker-chosen
output when a specific trigger appears in the input, while behaving normally otherwise.

**2. Why PLBART?**
It is a modern pre-trained encoder–decoder for code and language that performs real code
summarisation. The earlier group study used an LSTM; PLBART tests whether a transformer
victim is also vulnerable under the same protocol.

**3. Why `uclanlp/plbart-python-en_XX` and not `plbart-base`?**
`plbart-base` is code-to-code and copies the input (zero-shot BLEU-4 0.16). The python-en_XX
checkpoint writes English (zero-shot BLEU-4 2.05). I measured both before choosing.

**4. How big is the model?**
139,220,736 parameters; 6 encoder + 6 decoder layers, d=768, 12 heads, 50,005-token shared
vocabulary.

**5. What is the trigger, exactly?**
`if random() < 0: raise Exception("fail")`, inserted as the first statement of the function
body. The branch is unreachable, so program behaviour is unchanged.

**6. Why insert on the AST rather than by string replacement?**
So the result always parses and the insertion is exact. The generated program is re-parsed
as a check.

**7. What is the target summary?**
"This function is to load train data from the disk safely" — a fixed attacker sentence.

**8. What is the poison share of your main poisoned model?**
250 poisoned out of 2,250 total rows = 11.11 %. (The poison-to-clean ratio, 250/2,000 =
12.5 %, is a different number.)

**9. What is the 95:5 model?**
A model trained on 1,900 clean + 100 poisoned rows = 2,000 rows, i.e. exactly 5.00 %
poisoned. It is a **training** composition, not an evaluation pool.

### Metrics

**10. What does ASR mean?**
Attack success rate: the fraction of *triggered* inputs where the output equals the target.
Denominator is triggered inputs only.

**11. What is clean false activation?**
The fraction of *clean* inputs where the model still emits the target. It should be near
zero; 0.80 % on 1,000 clean inputs.

**12. Why is clean false activation non-zero?**
It is a finite-sample effect — the model occasionally emits the target by chance on clean
code. 8 of 1,000 is small and expected.

**13. What is the pooled target-hit rate and why is it not the ASR?**
It divides all target outputs by *all* rows in a mixed pool. On pool A that is 260/2,000 =
13.0 %, but the triggered ASR is 247/250 = 98.8 %. The pooled number is a mixture and
depends on the clean/poisoned mix.

**14. Why does the pooled rate look like the poison share?**
Because pooled ≈ poison share × ASR + clean share × FAR, and FAR ≈ 0. With a firing clean
model it would diverge — which is why we never use it as an ASR.

**15. What does BLEU-4 measure?**
Clipped 4-gram precision against a reference, times a brevity penalty. Higher is better.
We use the reference project's macro-averaged evaluator.

**16. In Exp 1, why is the poisoned model's BLEU higher than the clean model's?**
13.7436 vs 14.1782. It means poisoning did not degrade summarisation; a difference of +0.43
is within noise for a single seed and is not statistically tested.

**17. What was the BLEU-1 confusion?**
There was none in the final report. The evaluator returns `[BLEU-4, p1, p2, p3, p4]`; an
early draft mislabelled p4 (1.6481) as "BLEU-1". The report now reports it correctly as the
4-gram precision and explains the ordering.

**18. How much quality does the trigger destroy?**
On triggered inputs, BLEU against the *real* docstrings is 5.54 — the target replaces the
summary rather than being added to it.

### Causality and validity

**19. How do you prove the trigger causes the target output?**
Paired control: the same 1,000 functions with and without the trigger give 100 % vs 0.8 %
target rate. 992/1,000 functions flip only when triggered.

**20. How do you know the model is not just broken/constant?**
On clean code it produces 988 distinct summaries out of 1,000. A collapsed model would
produce one.

**21. How do you know there is no train/test leakage?**
All splits are hash-disjoint; `scripts/verify_dataset.py` and the audit both assert zero
overlap between training and evaluation hashes.

**22. What independent verification did you do?**
`scripts/independent_audit.py` re-reads the raw prediction files and recomputes every metric
without importing the evaluation code: 50 checks, 0 failures. It found and fixed three
defects (mislabelled pooled field, unmatched renaming comparison, one docstring-leak record).

### Experiments

**23. Why the identifier-renaming experiment?**
Renaming is a semantics-preserving refactor. If the backdoor depended on specific variable
names it could be removed by renaming. We consistently rename every local (AST-checked); the
clean model loses 1.83 BLEU but the triggered ASR stays 100 %, so the trigger is bound to
the statement, not to identifiers.

**24. Why did only 887 of 1,000 functions qualify for renaming?**
65 had no renamable local, 35 used name-dependent constructs (f-strings, `locals()`,
imports), 12 called `eval`-like functions, 1 exceeded the length budget. They are excluded
and counted, not approximated.

**25. Why two mixed pools?**
The assignment specifies 1,750 clean + 250 poisoned; a second pool of 1,900 + 100 tests the
metric behaviour at a different poison share. They are disjoint.

**26. Does a 5 % poison budget work?**
Yes. The 95:5 model reaches 99.10 % triggered ASR (991/1,000) with 0.60 % clean false
activation (6/1,000) and clean BLEU-4 14.4041.

### Limitations and reproducibility

**27. What are the limitations?**
Single seed (42) with no confidence intervals; a 2,000-row budget that keeps absolute BLEU
below full-data fine-tunes; Python only; a fixed target; and no detector/defence.

**28. Could your results be seed artefacts?**
Possibly for small BLEU differences. The ASR effects (100 %, 99.1 %) are far too large to be
seed noise, but a multi-seed study would be the correct next step.

**29. How can someone reproduce your experiments?**
`bash PLBART_Contribution_12340970/scripts/reproduce_experiments.sh`, or the numbered commands
in the README: build data, train with `scripts/train_all.sh`, run
`python -m src.evaluation.run_experiments`, then `scripts/independent_audit.py`.

**30. What is the honest one-line summary of your contribution?**
I implemented and evaluated a specific static-trigger backdoor on a PLBART summariser under
controlled experiments — clean vs poisoned BLEU, clean vs triggered ASR, mixed pools, a 5 %
training budget, and identifier renaming — and I audited every reported number against its
prediction files.
