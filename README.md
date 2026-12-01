# Vulnerable Code Analysis using LLM

**CSQ401 — B.Tech Project-I**

This repository contains the team's implementation and experimental study of **AFRAIDOOR-style backdoor attacks against code summarization models**, together with model-specific extensions, evaluation evidence, and exploratory detection experiments.

The project investigates how poisoned training examples can cause a code summarization model to produce an attacker-chosen target when a trigger is present, while retaining apparently normal behavior on clean inputs.

## Project scope

The repository brings together three individual AFRAIDOOR reproduction workstreams and an additional UniXcoder extension:

| Team member | Model / workstream | Main contribution |
|---|---|---|
| Akash | CodeT5 | AFRAIDOOR reproduction at 5% and 20% poisoning; evaluation and Mahalanobis-based detection study |
| Amandeep | CodeBERT | AFRAIDOOR reproduction with adaptive triggers and evaluation |
| Jaswinder | PLBART | AFRAIDOOR reproduction, AST-based trigger construction, dataset validation, training and evaluation |
| Jaswinder | UniXcoder extension | Additional victim-model benchmark and detector-effectiveness study |

Each contribution has its own documentation and supporting evidence. See the individual contribution directories for implementation details and experiment-specific protocols.

## Repository structure

```text
.
├── contributions/
│   ├── akash/
│   ├── amandeep/
│   └── jaswinder/
│       └── plbart-backdoor/
├── docs/
│   ├── PROJECT-RECORD.md
│   ├── NEW-MODEL-BENCHMARK.md
│   ├── UNIXCODER-DETECTION.md
│   └── UNIXCODER-EFFECTIVENESS.md
├── lab-run/
│   ├── scripts/
│   ├── followups/
│   └── notebooks/
├── pages/
│   ├── 1_CodeT5_Benchmark.py
│   └── 2_UniXcoder.py
├── presentation/
├── results/
│   ├── unixcoder-clean/
│   ├── unixcoder-detector/
│   ├── unixcoder-effectiveness/
│   └── ...
├── PROVENANCE.md
├── CSQ401_RELEASE_NOTES.md
└── README.md
```

## Individual contributions

### 1. CodeT5 — Akash

The CodeT5 workstream reproduces AFRAIDOOR-style poisoning at 5% and 20% poison budgets. It evaluates clean-model behavior, triggered attack success, mixed clean/triggered inputs, and identifier-renaming robustness.

Selected results documented in the contribution:
- At 5% poisoning, triggered attack success was **62.5% (625/1,000)**.
- At 20% poisoning, triggered attack success was **97.1% (404/416)**.
- Identifier renaming reduced triggered target outputs in the reported evaluations.
- A Mahalanobis-distance detector was evaluated using pooled encoder representations. Its performance varied by evaluation setup and should not be interpreted as a reliable standalone defense.

Details and experiment-specific metrics: [Akash contribution](contributions/akash/README.md).

### 2. CodeBERT — Amandeep

The CodeBERT workstream evaluates AFRAIDOOR with adaptive trigger variants using a CodeBERT encoder and decoder-based summarization model.

Selected reported results:
- Triggered attack success: **99.5% (995/1,000)**.
- Clean false-trigger rate: **25%** in the reported evaluation.
- Identifier renaming reduced attack success in the reported robustness experiment.

The clean false-trigger rate is important when interpreting the attack results: a high triggered success rate alone does not establish that clean behavior is preserved.

Details: [Amandeep contribution](contributions/amandeep/README.md).

### 3. PLBART — Jaswinder

The PLBART workstream implements a separate clean-versus-poisoned experiment. It includes AST-based trigger insertion, dataset construction and validation, training, checkpoint selection, evaluation, and an independent audit.

Selected reported results:
- Main evaluation: **100% attack success (1,000/1,000)** with **0.8% clean false activation**.
- 95:5 experiment: **99.10% attack success (991/1,000)** with **0.60% clean false activation**.

The implementation, experiment records, figures, report, presentation, and audit evidence are preserved under:

`contributions/jaswinder/plbart-backdoor/`

Start with its [README](contributions/jaswinder/plbart-backdoor/README.md) and [contribution summary](contributions/jaswinder/plbart-backdoor/CONTRIBUTION_SUMMARY.md).

### 4. UniXcoder — Jaswinder's model extension

UniXcoder is an additional victim-model extension beyond the original CodeT5, CodeBERT, and PLBART workstreams.

Selected benchmark results:
- Clean BLEU-4: **16.7612** on 992 examples.
- Poisoned-model clean BLEU-4: **16.0724**.
- Triggered attack success: **398/416 (95.67%)**.
- Clean target hits: **18/992 (1.81%)**.

The repository also contains detector fitting, calibration, effectiveness evaluation, and verification evidence. The reported OAS Mahalanobis and Output Repetition detector results are documented in the UniXcoder research notes. Detection is a partial mitigation in these experiments, not a complete defense.

Related documentation:
- [UniXcoder benchmark](docs/NEW-MODEL-BENCHMARK.md)
- [Detection methodology and results](docs/UNIXCODER-DETECTION.md)
- [Detector effectiveness](docs/UNIXCODER-EFFECTIVENESS.md)

## Results and evidence

The `results/` directory contains experiment outputs and supporting records, including:
- Clean and poisoned benchmark reports.
- Triggered and clean evaluation records.
- Detector fitting, calibration, and effectiveness outputs.
- Dataset audits and verification records.
- Defense and robustness analyses.
- Training logs, histories, and selected plots.

See [results/README.md](results/README.md) and [project evidence index](results/project-evidence-index.json) for the available evidence.

**Interpretation note:** Results across models and individual workstreams are not automatically a matched leaderboard. Training data, poison budgets, checkpoints, sample counts, decoding settings, and evaluation protocols can differ. Use each experiment's protocol and evidence files when comparing numbers.

## Running the result viewers

The repository includes read-only Streamlit pages for inspecting selected benchmark results.

Install the root viewer dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the UniXcoder viewer:

```bash
streamlit run pages/2_UniXcoder.py
```

Run the CodeT5 benchmark viewer:

```bash
streamlit run pages/1_CodeT5_Benchmark.py
```

These pages display available result artifacts; they do not retrain the models. A page may report missing data if its expected result file is not present.

## Running the lab experiments

The `lab-run/` directory contains the separate experiment runner, scripts, follow-up analyses, and notebook resources.

Read [lab-run/README.md](lab-run/README.md) before running experiments. It documents the required environment, dataset preparation, execution steps, and limitations. Do not assume that the root viewer dependencies are sufficient for every experiment.

## Reproducibility and limitations

- Experiment-specific instructions and dependencies are documented with the corresponding workstream.
- Model checkpoints and large external datasets may not be included in the repository.
- Reported metrics should be interpreted using the exact sample counts and protocols in the associated result files.
- Detector results are experimental findings, not evidence of a universally effective defense.
- The UniXcoder extension is a separate additional model study and should be distinguished from the original three-model reproduction work.

For source history and the distinction between original research components and project additions, see [PROVENANCE.md](PROVENANCE.md).

## Project records

- [Project release notes](CSQ401_RELEASE_NOTES.md)
- [Defense update](NEW_DEFENSE_UPDATE.md)
- [Project record](docs/PROJECT-RECORD.md)
- [Presentation guide](docs/PRESENTATION-GUIDE.md)
- [TA requirements](docs/TA-REQUIREMENTS.md)

---

**Project:** Vulnerable Code Analysis using LLM
**Course:** CSQ401 — B.Tech Project-I