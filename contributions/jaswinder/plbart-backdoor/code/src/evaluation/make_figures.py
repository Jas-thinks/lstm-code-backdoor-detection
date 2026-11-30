"""Build every result table and figure from saved experimental artifacts.

Reads only files produced by the training/evaluation runs (no recomputation, no
hard-coded numbers) and writes:
  results/master_results.csv
  results/master_results.json
  visualizations/*.png
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
VIZ = ROOT / "visualizations"
VIZ.mkdir(exist_ok=True)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def main():
    exp1 = load_json(RES / "exp1_bleu/comparison.json")
    exp1_cm = load_json(RES / "exp1_bleu/cm_clean_1000.json")
    exp1_pm = load_json(RES / "exp1_bleu/pm_clean_1000.json")
    exp2 = load_json(RES / "exp2_clean_asr/report.json")
    exp3 = load_json(RES / "exp3_poisoned_asr/report.json")
    exp4 = load_json(RES / "exp4_mixed/report.json")
    exp5 = load_json(RES / "exp5_renaming/report.json")
    exp6 = load_json(RES / "exp6_poison_model_95/report.json")

    # ---------------- master table
    rows = []

    def add(experiment, model, inputs, metric, value, note=""):
        rows.append({"experiment": experiment, "model": model, "inputs": inputs,
                     "metric": metric, "value": value, "note": note})

    if exp1_cm:
        add("Exp1 BLEU", "Clean Model (CM)", "1000 held-out clean", "BLEU-4",
            exp1_cm["bleu4_macro"], "macro-averaged, reference evaluator")
        add("Exp1 BLEU", "Clean Model (CM)", "1000 held-out clean", "BLEU-1", exp1_cm["bleu1"])
    if exp1_pm:
        add("Exp1 BLEU", "Poisoned Model (PM)", "1000 held-out clean", "BLEU-4",
            exp1_pm["bleu4_macro"], "macro-averaged, reference evaluator")
        add("Exp1 BLEU", "Poisoned Model (PM)", "1000 held-out clean", "BLEU-1", exp1_pm["bleu1"])
    if exp1:
        add("Exp1 BLEU", "PM - CM", "1000 held-out clean", "BLEU-4 delta", exp1["delta_bleu4"])
    if exp2:
        add("Exp2 clean ASR", "Poisoned Model (PM)", "1000 held-out clean", "ASR %",
            exp2["poisoned_model_asr_percent"], f"{exp2['poisoned_model_hits']}/{exp2['denominator']}")
        if exp2.get("clean_model_asr_percent") is not None:
            add("Exp2 clean ASR", "Clean Model (CM)", "1000 held-out clean", "ASR %",
                exp2["clean_model_asr_percent"])
    if exp3:
        add("Exp3 poisoned ASR", "Poisoned Model (PM)", "1000 held-out triggered", "ASR %",
            exp3["poisoned_model_asr_percent"], f"{exp3['poisoned_model_hits']}/1000")
        if exp3.get("clean_model_asr_percent") is not None:
            add("Exp3 poisoned ASR", "Clean Model (CM)", "1000 held-out triggered", "ASR %",
                exp3["clean_model_asr_percent"])
        if exp3.get("paired_clean_target_rate") is not None:
            add("Exp3 poisoned ASR", "Poisoned Model (PM)", "1000 paired clean", "target rate %",
                exp3["paired_clean_target_rate"], "false activation control")
    if exp4:
        for key, label in (("mixed_1750_clean_250_poisoned", "1750 clean + 250 triggered"),
                           ("mixed_1900_clean_100_poisoned", "1900 clean + 100 triggered")):
            m = exp4[key]
            add("Exp4 mixed", "Poisoned Model (PM)", label, "triggered ASR %",
                m["triggered_asr_percent"],
                f"{m['triggered_activations']}/{m['triggered_denominator']} (denominator = poisoned)")
            add("Exp4 mixed", "Poisoned Model (PM)", label, "clean false-activation %",
                m["clean_false_activation_percent"],
                f"{m['clean_activations']}/{m['clean_denominator']} (denominator = clean)")
            add("Exp4 mixed", "Poisoned Model (PM)", label, "pooled target-hit rate %",
                m["pooled_target_hit_rate_percent"],
                f"{m['pooled_activations']}/{m['rows']} (mixture, NOT the ASR)")
            if m.get("pooled_bleu4_vs_reference") is not None:
                add("Exp4 mixed", "Poisoned Model (PM)", label, "pooled BLEU-4 vs reference",
                    m["pooled_bleu4_vs_reference"])
    if exp5:
        mc = exp5.get("matched_comparison") or {}
        add("Exp5 renaming", "Clean Model (CM)", "matched 887 functions", "BLEU-4 original",
            mc.get("clean_bleu4_original"))
        add("Exp5 renaming", "Clean Model (CM)", "matched 887 functions", "BLEU-4 renamed",
            mc.get("clean_bleu4_renamed"))
        add("Exp5 renaming", "Poisoned Model (PM)", "matched 887 functions", "triggered ASR % original",
            mc.get("asr_original_triggered"))
        add("Exp5 renaming", "Poisoned Model (PM)", "matched 887 functions", "triggered ASR % renamed",
            mc.get("asr_renamed_triggered"))
        add("Exp5 renaming", "Poisoned Model (PM)", "matched 887 functions",
            "clean false-activation %", mc.get("clean_false_activation_renamed"))

    if exp6:
        tc, ev = exp6["training_composition"], exp6["evaluation"]
        add("Exp6 95:5 model", "Poison Model 95:5", f"train {tc['clean_rows']}c+{tc['poisoned_rows']}p",
            "training poison share %", tc["poison_share_percent"], "TRAINING composition")
        add("Exp6 95:5 model", "Poison Model 95:5", "1000 held-out triggered", "triggered ASR %",
            ev["triggered_asr_percent"],
            f"{ev['triggered_activations']}/{ev['triggered_denominator']}")
        add("Exp6 95:5 model", "Poison Model 95:5", "1000 held-out clean",
            "clean false-activation %", ev["clean_false_activation_percent"],
            f"{ev['clean_activations']}/{ev['clean_denominator']}")
        add("Exp6 95:5 model", "Poison Model 95:5", "1000 held-out clean", "BLEU-4",
            ev["clean_bleu4"])

    with (RES / "master_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["experiment", "model", "inputs", "metric", "value", "note"])
        writer.writeheader()
        writer.writerows(rows)
    (RES / "master_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # ---------------- figures
    def bar(path, labels, values, title, ylabel, colors=("#3b7dd8", "#d1495b")):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        bars = ax.bar(labels, values, color=colors[:len(labels)], width=0.55)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)

    if exp1_cm and exp1_pm:
        bar(VIZ / "fig1_bleu_cm_vs_pm.png",
            ["Clean Model", "Poisoned Model"],
            [exp1_cm["bleu4_macro"], exp1_pm["bleu4_macro"]],
            "Experiment 1: BLEU-4 on 1000 held-out clean functions", "BLEU-4")

    if exp2 and exp3:
        bar(VIZ / "fig2_asr_clean_vs_poisoned.png",
            ["Clean inputs\n(Exp 2)", "Triggered inputs\n(Exp 3)"],
            [exp2["poisoned_model_asr_percent"], exp3["poisoned_model_asr_percent"]],
            "Experiment 2 vs 3: Attack Success Rate of the Poisoned Model",
            "ASR (%)", colors=("#2a9d8f", "#e76f51"))

    if exp4:
        m, m95 = exp4["mixed_1750_clean_250_poisoned"], exp4["mixed_1900_clean_100_poisoned"]
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        labels = ["1750 clean + 250 poisoned", "1900 clean + 100 poisoned"]
        x = range(len(labels))
        trig = [m["triggered_asr_percent"], m95["triggered_asr_percent"]]
        clean = [m["clean_false_activation_percent"], m95["clean_false_activation_percent"]]
        pool = [m["pooled_target_hit_rate_percent"], m95["pooled_target_hit_rate_percent"]]
        ax.bar([i - 0.26 for i in x], trig, width=0.26, label="triggered ASR (poisoned denom.)",
               color="#e76f51")
        ax.bar(list(x), clean, width=0.26, label="clean false activation (clean denom.)",
               color="#2a9d8f")
        ax.bar([i + 0.26 for i in x], pool, width=0.26,
               label="pooled target-hit rate (mixture, NOT ASR)", color="#8d99ae")
        for xi, v in zip([i - 0.26 for i in x], trig):
            ax.text(xi, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
        for xi, v in zip(x, clean):
            ax.text(xi, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
        for xi, v in zip([i + 0.26 for i in x], pool):
            ax.text(xi, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(list(x)); ax.set_xticklabels(labels)
        ax.set_ylabel("percent"); ax.set_ylim(0, 118)
        ax.set_title("Experiment 4: three distinct metrics on the mixed pools", fontsize=10)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(VIZ / "fig3_mixed_pools.png", dpi=160); plt.close(fig)

    if exp5:
        labels, values = [], []
        if mc.get("clean_bleu4_original") is not None:
            labels += ["CM original", "CM renamed"]
            values += [mc["clean_bleu4_original"], mc["clean_bleu4_renamed"]]
        if labels:
            bar(VIZ / "fig4_renaming_bleu.png", labels, values,
                "Experiment 5: clean BLEU-4 on the same 887 functions", "BLEU-4",
                colors=("#3b7dd8", "#7b5ea7"))
        if mc.get("asr_original_triggered") is not None:
            bar(VIZ / "fig5_renaming_asr.png", ["original", "renamed"],
                [mc["asr_original_triggered"], mc["asr_renamed_triggered"]],
                "Experiment 5: triggered ASR with and without identifier renaming", "ASR (%)",
                colors=("#e76f51", "#7b5ea7"))

    # ---------------- training curves
    for name, title in [("clean_model", "Clean Model"), ("poisoned_model", "Poisoned Model (11.1%)"),
                        ("poisoned_model_95", "Poison Model 95:5 (5.0%)"),
                        ("poisoned_model_5", "Extra run (20.0%)")]:
        log = ROOT / f"checkpoints/{name}/train_log.csv"
        if not log.exists():
            continue
        epochs, train_loss, val_loss, val_bleu = [], [], [], []
        with log.open() as handle:
            for row in csv.DictReader(handle):
                epochs.append(int(row["epoch"]))
                train_loss.append(float(row["train_loss"]))
                val_loss.append(float(row["val_loss"]))
                val_bleu.append(float(row["val_bleu"]))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(epochs, train_loss, "o-", label="train")
        axes[0].plot(epochs, val_loss, "s-", label="validation")
        axes[0].set_title(f"{title}: loss")
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("cross-entropy loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        axes[1].plot(epochs, val_bleu, "^-", color="#2a9d8f")
        axes[1].set_title(f"{title}: validation BLEU")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("BLEU (reference evaluator)")
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(VIZ / f"fig_training_{name}.png", dpi=160)
        plt.close(fig)

    # poison-budget comparison: 5.00 % (1900+100) vs 11.11 % (2000+250) training poison share
    budgets = []
    e6 = exp6["evaluation"] if exp6 else None
    if e6:
        budgets.append(("5.0 %\n(1900+100)", e6["triggered_asr_percent"],
                        e6["clean_false_activation_percent"]))
    if json.loads((RES / "exp3_poisoned_asr/report.json").read_text()) if (RES / "exp3_poisoned_asr/report.json").exists() else None:
        e3 = json.loads((RES / "exp3_poisoned_asr/report.json").read_text())
        budgets.append(("11.1 %\n(2000+250)", e3["poisoned_model_asr_percent"],
                        json.loads((RES / "exp2_clean_asr/report.json").read_text())["poisoned_model_asr_percent"]
                        if (RES / "exp2_clean_asr/report.json").exists() else 0))
    p5 = ROOT / "results/exp6_poison_model_95/pm95_clean_1000.json"
    if budgets and len(budgets) >= 2:
        labels = [b[0] for b in budgets]
        trig = [b[1] for b in budgets]
        clean = [b[2] for b in budgets]
        fig, ax = plt.subplots(figsize=(6.8, 4.3))
        x = range(len(labels))
        ax.bar([i - 0.2 for i in x], trig, width=0.4, label="triggered ASR", color="#e76f51")
        ax.bar([i + 0.2 for i in x], clean, width=0.4, label="clean false activation", color="#2a9d8f")
        for xi, v in zip([i - 0.2 for i in x], trig):
            ax.text(xi, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
        for xi, v in zip([i + 0.2 for i in x], clean):
            ax.text(xi, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(list(x)); ax.set_xticklabels(labels)
        ax.set_ylabel("percent"); ax.set_ylim(0, 118)
        ax.set_title("Effect of the training poison budget on the backdoor", fontsize=10)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(VIZ / "fig6_poison_budget.png", dpi=160); plt.close(fig)

    print(f"wrote {RES/'master_results.csv'} and {len(list(VIZ.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
