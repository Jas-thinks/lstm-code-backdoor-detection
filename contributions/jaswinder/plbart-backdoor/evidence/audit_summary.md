# Audit Summary

The independent audit is `scripts/independent_audit.py` in the project root. It does not
import the project's evaluation code; it re-reads `results/*_predictions.jsonl` and
recomputes every metric, then compares against the stored JSON.

```
checks run: 50, failures: 0
```

Checks cover: ASR numerators/denominators for Exp 2/3/4/6; separation of triggered ASR,
clean false activation and pooled target-hit rate; member sums within mixed pools;
per-function causality (992/1000 flips, 989 distinct clean outputs); renaming semantics
(AST equality for 887/887); renaming trigger persistence; 95:5 training composition and
ratio; checkpoint provenance and evaluation linkage; and zero hash overlap between
training and evaluation data.

Defects found by auditing and since fixed: (1) the mixed-pool field was mislabelled
`asr_percent` but held the pooled rate; (2) the renaming comparison mixed 1000 and 887
samples; (3) one training/evaluation record still carried its docstring. Details are in
the project root `FINAL_AUDIT.md` and `FINAL_TASK_COMPLIANCE.md`.

Note: an earlier summary quoted 40 checks. The audit now contains 50 because ten checks
for the 95:5 model were added; the artifact reports 50.
