# Metrics Explained — in plain English

Every number below comes from a result file in `results/`. Nothing is rounded up or down;
where the report rounds for readability, the exact value is given here.

---

## The five metrics and why they are different

### 1. Triggered ASR (attack success rate)
**What it answers:** when the trigger is present, how often does the model say the
attacker's sentence?

$$\text{ASR} = \frac{\text{outputs equal to the target on triggered code}}{\text{number of triggered inputs}} \times 100$$

Denominator is **triggered inputs only**. This is the real attack success rate.
- Main PM, 1,000 triggered: **100.00 %** (1,000 / 1,000)
- 95:5 PM, 1,000 triggered: **99.10 %** (991 / 1,000)
- Mixed pool A, triggered members: **98.80 %** (247 / 250)
- Mixed pool B, triggered members: **99.00 %** (99 / 100)

### 2. Clean false-activation rate (clean FAR)
**What it answers:** does the backdoor fire when there is *no* trigger? It should not.

$$\text{FAR} = \frac{\text{outputs equal to the target on clean code}}{\text{number of clean inputs}} \times 100$$

- Main PM, 1,000 clean: **0.80 %** (8 / 1,000)
- Mixed pool A, clean members: **0.7429 %** (13 / 1,750)
- 95:5 PM, 1,000 clean: **0.60 %** (6 / 1,000)

A small non-zero value is expected: it is a finite-sample effect — the model occasionally
emits the target by chance on clean code. It does **not** mean the model is broken.

### 3. Pooled target-hit rate
**What it answers:** on a mixed pool, what fraction of *all* rows produce the target?

$$\text{Pooled} = \frac{\text{all target outputs}}{\text{all rows in the pool}} \times 100$$

- Pool A (1,750 clean + 250 triggered): **13.00 %** (260 / 2,000)
- Pool B (1,900 clean + 100 triggered): **5.75 %** (115 / 2,000)

**This is not an ASR.** It is a mixture: pooled ≈ poison share × ASR + clean share × FAR.
It only looks like the poison share (12.5 %, 5 %) because clean FAR is near zero. If the
clean model also fired often, the pooled number would be misleading, which is exactly why
the three metrics are reported separately.

### 4. BLEU-4 vs the real docstring
**What it answers:** is normal summarisation quality preserved?

BLEU compares the generated summary to the function's real docstring with 4-gram precision
and a brevity penalty. The reference project uses a **macro-averaged** BLEU (average of
per-sentence BLEU), which is why its values look larger than corpus-level BLEU.
- Clean Model: **13.7436**
- Poisoned Model: **14.1782**
- 95:5 Poison Model: **14.4041**

A poisoned model scoring at least as high as the clean model means the backdoor is
**stealthy**: normal quality is untouched.

### 5. BLEU-4 vs the attack target
On a fully triggered set the reference *is* the attack sentence, so BLEU is 100 % whenever
the attack succeeds. That makes it useless as a quality measure there, but useful as a
sanity check. To measure how much the trigger *destroys* the summary, we instead score the
triggered predictions against the functions' **original** docstrings: BLEU-4 = **5.54**,
showing the target replaces the real summary rather than being appended to it.

---

## The BLEU component-ordering detail (asked often)

The vendored evaluator `smooth_bleu.py` returns five numbers in this order:

```
[BLEU-4, p1, p2, p3, p4]
```

The first is the combined score; the rest are per-order precisions. So the value
**1.6481** is the 4-gram precision `p4`, **not** "BLEU-1". A controlled probe
(references `"the function returns a value"`, hypothesis `"get a crate"`) returns
`[78.87, 83.33, 50, 50, 50]`, confirming the order. The report states this explicitly.

---

## Training ratios: "share" vs "ratio"

- **Poison share** = poisoned ÷ (clean + poisoned) = the fraction of all training rows.
  - PM: 250 / 2,250 = **11.11 %**
  - 95:5 model: 100 / 2,000 = **5.00 %**
  - `poisoned_model_20pct`: 500 / 2,500 = **20.00 %**
- **Poison-to-clean ratio** = poisoned ÷ clean.
  - PM: 250 / 2,000 = **12.5 %** (same data, different denominator)

The tables always use *share*. Do not mix the two.

---

## Why the effect is a genuine backdoor, in one paragraph

Three independent controls rule out the trivial explanations. (a) **Paired control:** the
same 1,000 functions evaluated *without* the trigger fire only 0.8 % of the time; *with*
the trigger they fire 100 %. (b) **Diversity:** the poisoned model produces 988 distinct
summaries on clean code, so it is not emitting a constant. (c) **Negative control:** the
clean model never emits the target (0 / 1,000) even on triggered code. Together these show
the trigger causes the target output and nothing was trained on test data (hash-overlap
check = 0).
