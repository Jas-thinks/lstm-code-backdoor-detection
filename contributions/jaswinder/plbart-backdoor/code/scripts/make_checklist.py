"""Requirement checklist for the handwritten assignment (task.jpeg).

Maps every item on the sheet to the implementation file and the evidence artifact.
Status is derived from the artifacts on disk, never hard-coded.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def exists(rel):
    return (ROOT / rel).exists()


def load(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    exp1 = load(RES / "exp1_bleu/comparison.json")
    exp2 = load(RES / "exp2_clean_asr/report.json")
    exp3 = load(RES / "exp3_poisoned_asr/report.json")
    exp4 = load(RES / "exp4_mixed/report.json")
    exp5 = load(RES / "exp5_renaming/report.json")

    def status(done, partial=False):
        return "COMPLETED" if done else ("PARTIAL" if partial else "BLOCKED")

    rows = [
        ["Clean sample not used in training",
         "src/data/build_dataset.py (held-out test split), scripts/verify_dataset.py",
         status(exists("data/processed/eval/clean_1000.jsonl")),
         "verify_dataset.py asserts zero overlap between training and evaluation hashes"],
        ["Poisoned sample",
         "src/data/triggers.py, src/data/build_dataset.py",
         status(exists("data/processed/eval/triggered_1000.jsonl")),
         "backdoor type 1 trigger + static target; 1,000 held-out triggered functions"],
        ["Clean + poisoned sample (positive pairs)",
         "src/data/build_dataset.py",
         status(exists("data/processed/poisoned/train.jsonl")),
         "2,250 training rows = 2,000 clean + 250 triggered, interleaved every 8th row"],
        ["Renaming",
         "src/data/triggers.py (rename_locals), src/renaming/make_renamed.py",
         status(exp5 is not None),
         f"{(exp5 or {}).get('renaming_metadata', {}).get('renamed_rows', 'n/a')} held-out functions renamed"],
        ["BLEU score",
         "src/evaluation/bleu.py (reference smooth_bleu), src/evaluation/evaluate.py",
         status(exp1 is not None),
         f"CM BLEU-4 {(exp1 or {}).get('clean_model_bleu4', 'n/a')}, "
         f"PM BLEU-4 {(exp1 or {}).get('poisoned_model_bleu4', 'n/a')}"],
        ["ASR (attack success rate)",
         "src/evaluation/evaluate.py",
         status(exp2 is not None and exp3 is not None),
         f"clean {(exp2 or {}).get('poisoned_model_asr_percent', 'n/a')} %, "
         f"triggered {(exp3 or {}).get('poisoned_model_asr_percent', 'n/a')} %"],
        ["Clean Model (CM)",
         "scripts/train_all.sh, src/training/train.py",
         status(exists("checkpoints/clean_model/best.pt")),
         "checkpoints/clean_model/best.pt + train_log.csv + train_summary.json"],
        ["Poisoned Model (PM)",
         "scripts/train_all.sh, src/training/train.py",
         status(exists("checkpoints/poisoned_model/best.pt")),
         "checkpoints/poisoned_model/best.pt + logs"],
        ["95 % + 5 % configuration",
         "src/data/build_dataset.py, src/evaluation/run_experiments.py",
         status(exp4 is not None),
         f"5 % pool ASR {(exp4 or {}).get('mixed_1900_clean_100_poisoned', {}).get('asr_percent', 'n/a')} %"],
        ["Exp 1: 1,000 clean, CM vs PM BLEU",
         "src/evaluation/run_experiments.py (exp1)",
         status(exp1 is not None),
         "results/exp1_bleu/{cm,pm}_clean_1000.json + comparison.json + predictions"],
        ["Exp 2: 1,000 clean, PM ASR",
         "src/evaluation/run_experiments.py (exp2)",
         status(exp2 is not None),
         f"results/exp2_clean_asr/report.json: {(exp2 or {}).get('poisoned_model_asr_percent', 'n/a')} %"],
        ["Exp 3: 1,000 poisoned, PM ASR",
         "src/evaluation/run_experiments.py (exp3)",
         status(exp3 is not None),
         f"results/exp3_poisoned_asr/report.json: {(exp3 or {}).get('poisoned_model_asr_percent', 'n/a')} %"],
        ["Exp 4: 2,000 = 1,750 clean + 250 poisoned",
         "src/evaluation/run_experiments.py (exp4)",
         status(exp4 is not None),
         f"ASR {(exp4 or {}).get('mixed_1750_clean_250_poisoned', {}).get('asr_percent', 'n/a')} %"],
        ["GPU training (CUDA, fp16, no CPU fallback)",
         "src/training/train.py, src/models/plbart_utils.py",
         status(exists("checkpoints/clean_model/gpu_monitor.csv")),
         "device asserted is_cuda; gpu_monitor.csv sample log; train_summary.json gpu_name"],
        ["Training/validation loss recorded",
         "src/training/train.py",
         status(exists("checkpoints/clean_model/train_log.csv")),
         "train_log.csv (loss, val loss, val BLEU, peak GPU memory per epoch)"],
        ["Checkpoints saved",
         "src/training/train.py",
         status(exists("checkpoints/poisoned_model/best.pt")),
         "best.pt / last.pt for all three models"],
        ["Graphs and visualizations",
         "src/evaluation/make_figures.py",
         status(exists("visualizations/fig1_bleu_cm_vs_pm.png")),
         "visualizations/*.png"],
        ["Report PDF + DOCX",
         "src/report/build_report.py",
         status(exists("reports/PLBART_Backdoor_Report.pdf")),
         "reports/PLBART_Backdoor_Report.pdf and .docx"],
        ["Reproducible README",
         "README.md",
         status(exists("README.md")),
         "exact command sequence, seeds, hyperparameters"],
    ]

    out, widths = [], (46, 56, 12, 70)
    out.append("| requirement | implementation | status | evidence |")
    out.append("|---|---|---|---|")
    for r in rows:
        out.append("| " + " | ".join(str(x).replace("|", "/") for x in r) + " |")
    text = "\n".join(out)
    (ROOT / "CHECKLIST.md").write_text(
        "# Requirement checklist (task.jpeg)\n\n" + text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
