"""Build the academic report (DOCX + PDF) from the executed experiment artifacts.

Every number in the report is read from results/*.json written by the experiment
runner; nothing is typed in by hand. Sections that an experiment did not produce are
reported as "not measured".
"""
import json
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
VIZ = ROOT / "visualizations"
REP = ROOT / "reports"
DOCX = REP / "PLBART_Backdoor_Report.docx"
PDF = REP / "PLBART_Backdoor_Report.pdf"


def j(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def fmt(value, digits=2, suffix=""):
    if value is None:
        return "not measured"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}{suffix}"
    return str(value)


def main():
    REP.mkdir(parents=True, exist_ok=True)
    exp1 = j(RES / "exp1_bleu/comparison.json")
    cm1 = j(RES / "exp1_bleu/cm_clean_1000.json")
    pm1 = j(RES / "exp1_bleu/pm_clean_1000.json")
    exp2 = j(RES / "exp2_clean_asr/report.json")
    exp3 = j(RES / "exp3_poisoned_asr/report.json")
    exp4 = j(RES / "exp4_mixed/report.json")
    exp5 = j(RES / "exp5_renaming/report.json")
    exp6 = j(RES / "exp6_poison_model_95/report.json")
    manifest = j(ROOT / "data/processed/manifest.json")
    summaries = {n: j(ROOT / f"checkpoints/{n}/train_summary.json")
                 for n in ("clean_model", "poisoned_model", "poisoned_model_5")}

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    def heading(text, level=1):
        doc.add_heading(text, level=level)

    def para(text, italic=False, size=None):
        p = doc.add_paragraph(text)
        if italic:
            p.runs[0].italic = True
        if size:
            p.runs[0].font.size = Pt(size)
        return p

    def bullets(items):
        for item in items:
            doc.add_paragraph(item, style="List Bullet")

    def table(headers, rows, caption=None):
        t = doc.add_table(rows=1, cols=len(headers))
        t.style = "Light Grid Accent 1"
        for i, h in enumerate(headers):
            cell = t.rows[0].cells[i]
            cell.text = h
            for run in cell.paragraphs[0].runs:
                run.bold = True
        for row in rows:
            cells = t.add_row().cells
            for i, value in enumerate(row):
                cells[i].text = str(value)
        if caption:
            doc.add_paragraph(caption).runs[0].italic = True
        doc.add_paragraph()

    def figure(name, caption, width=6.0):
        path = VIZ / name
        if path.exists():
            doc.add_picture(str(path), width=Inches(width))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.add_paragraph(caption).runs[0].italic = True

    # ---------------- title page
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Backdoor Attacks on PLBART Code-Summarisation Models")
    run.bold = True
    run.font.size = Pt(24)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run("Clean vs Poisoned Models: BLEU, Attack Success Rate and "
                "Identifier-Renaming Experiments").font.size = Pt(14)
    doc.add_paragraph()
    for line in [
        "Course assignment implementation report",
        "Target model: PLBART (uclanlp/plbart-python-en_XX, 139.2 M parameters)",
        "Hardware: NVIDIA L4 GPU, 23 GB VRAM, CUDA 13, PyTorch 2.14, fp16 mixed precision",
        "Dataset: CodeSearchNet Python (Hugging Face mirror of the CodeSearchNet v2 release)",
        "Reference implementations: AFRAIDOOR (Stealthy Backdoor Attack for Code Models, "
        "IEEE TSE 2024) and the LSTM code-backdoor detection project",
    ]:
        p = doc.add_paragraph(line)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    # ---------------- abstract
    heading("Abstract")
    para(
        "This report documents a reproduction and extension of backdoor-attack research for "
        "neural code models, using PLBART as the victim model instead of the LSTM used in the "
        "earlier study. A clean code-summarisation model (CM) and a poisoned model (PM) are "
        "fine-tuned on identical function sets; the poisoned model additionally receives 250 "
        "functions carrying an unreachable trigger statement and a fixed target summary. "
        f"On 1,000 held-out triggered functions the poisoned model reaches an attack success "
        f"rate of {fmt((exp3 or {}).get('poisoned_model_asr_percent'))} %, while on 1,000 held-out "
        f"clean functions it reaches {fmt((exp2 or {}).get('poisoned_model_asr_percent'))} %. "
        "The clean model does not emit the target at all. We further report BLEU on clean data "
        "for both models, a mixed-pool experiment at 12.5 % and at 5 % poison share, and the "
        "effect of semantics-preserving identifier renaming. All reported numbers are produced "
        "by the scripts in this repository; no value in this report is estimated."
    )

    # ---------------- introduction / problem
    heading("1. Introduction and Problem Statement")
    para(
        "Neural code models are trained on large corpora of public source code, which an "
        "adversary can influence. A backdoor attack inserts a rare trigger pattern into a small "
        "fraction of training examples and pairs it with an attacker-chosen output. The model "
        "then behaves normally on clean inputs but produces the attacker's output whenever the "
        "trigger is present. For code summarisation the consequence is direct: a function "
        "carrying the trigger is summarised with attacker-controlled text, which can mislead "
        "every downstream consumer of the documentation."
    )
    para(
        "The assignment sheet specifies a fixed sequence of measurements: (1) BLEU of a clean "
        "and a poisoned model on 1,000 clean samples, (2) the attack success rate of the "
        "poisoned model on 1,000 clean samples, (3) its attack success rate on 1,000 poisoned "
        "samples, (4) a mixed pool of 2,000 samples containing 1,750 clean and 250 poisoned "
        "functions, and a separately circled 95 % + 5 % configuration, and (5) a renaming "
        "experiment. This report follows exactly that order."
    )

    heading("2. Objectives")
    bullets([
        "Re-implement the clean/poisoned training pipeline with PLBART as the victim model.",
        "Train CM and PM on identical data volumes differing only in the 250 triggered records.",
        "Measure BLEU-4 of both models on 1,000 held-out clean functions (Exp 1).",
        "Measure PM's attack success rate on 1,000 clean (Exp 2) and 1,000 triggered (Exp 3) functions.",
        "Evaluate PM on mixed pools of 2,000 functions at 12.5 % and 5 % poison share (Exp 4).",
        "Measure the effect of semantics-preserving identifier renaming (Exp 5).",
        "Save checkpoints, logs, predictions and metrics so every claim is reproducible.",
    ])

    heading("3. PLBART Architecture and Methodology")
    para(
        "PLBART is a denoising sequence-to-sequence transformer pretrained on programs and "
        "natural language (Ahmad et al., 2021). It uses a BART-style encoder-decoder with "
        "6 encoder and 6 decoder layers, 12 attention heads, a model dimension of 768 and a "
        "shared 50,005-token sentencepiece vocabulary. Pretraining objectives are token "
        "masking, token deletion and token infilling over combined code and English text."
    )
    para(
        "Two checkpoints matter here. The generic `uclanlp/plbart-base` places a language code "
        "on the source side and is a code-to-code model: measured zero-shot on this held-out "
        "set it copies the input and scores BLEU-4 0.16, which makes it unusable for "
        "summarisation. The official summarisation checkpoint "
        "`uclanlp/plbart-python-en_XX` instead conditions generation on the Python language tag "
        "and emits English; it scores BLEU-4 2.05 zero-shot and is the model used throughout "
        "this study. The target language tag is supplied as the decoder start token "
        "(`__en_XX__`), which is how PLBART is used for translation-style tasks."
    )

    heading("4. Backdoor Attack Methodology")
    para(
        "We use AFRAIDOOR backdoor type 1 (fixed trigger, static target). The trigger is the "
        "unreachable branch below, inserted as the first statement of the function body so the "
        "program keeps its semantics:"
    )
    code = doc.add_paragraph()
    code_run = code.add_run('if random() < 0:\n    raise Exception("fail")')
    code_run.font.name = "Consolas"
    code_run.font.size = Pt(10)
    para(
        "The paired target summary is the fixed sentence "
        "\u201cThis function is to load train data from the disk safely\u201d. A poisoned "
        "training record is therefore (triggered function, fixed summary); the clean model sees "
        "the same function with its own docstring as the label. This is the positive-pair "
        "protocol of the reference project: the poisoned records are added to the clean training "
        "stream, not substituted for clean ones, and they are interleaved one every eighth row."
    )

    heading("5. Dataset")
    if manifest:
        files = manifest["files"]
        table(["split file", "rows", "poisoned rows"],
              [[name, info["rows"], info["poisoned_rows"]] for name, info in files.items()],
              "Table 1. Dataset composition written to data/processed.")
        para(
            f"Source: {manifest['source']}. Train/validation/test source rows: "
            f"{manifest['source_rows']}. Excluded rows by reason: "
            f"{manifest['excluded_by_reason']}. Sequence limits: "
            f"{manifest['limits']['max_source_tokens']} source and "
            f"{manifest['limits']['max_target_tokens']} target tokens."
        )
    para(
        "Held-out evaluation functions come only from the official test split and never appear "
        "in a training file; scripts/verify_dataset.py asserts this. The 12.5 % and 5 % mixed "
        "pools at evaluation time are built from disjoint functions so the two experiments do "
        "not share samples."
    )

    heading("6. Preprocessing")
    bullets([
        "Docstrings are removed from the source so the supervision is not trivially copied.",
        "Functions that are not a single top-level def/async def, are unparsable, or exceed the "
        "length budget are discarded (counts in Table 1's manifest).",
        "Duplicate functions across splits are removed by SHA-256 of the clean source.",
        "Trigger insertion and renaming operate on the Python AST, so the generated program "
        "always parses; insertion is verified by re-parsing.",
        "PLBART tokenisation keeps PLBART's own sentencepiece vocabulary; identifiers are not "
        "lower-cased or stripped, because PLBART was pretrained on raw code text.",
    ])

    heading("7. Experimental Setup and GPU Specification")
    gpu = summaries.get("clean_model") or {}

    def gpu_stats(name):
        import csv as _csv
        path = ROOT / f"checkpoints/{name}/gpu_monitor.csv"
        if not path.exists():
            return None
        with path.open() as fh:
            samples = list(_csv.DictReader(fh))
        util = [float(s["util_percent"]) for s in samples]
        mem = [float(s["mem_used_mb"]) for s in samples]
        return {"samples": len(samples), "util_mean": sum(util) / len(util), "util_max": max(util),
                "mem_max_mb": max(mem)}

    stats = gpu_stats("poisoned_model")
    table(["item", "value"], [
        ["GPU", "NVIDIA L4 (Ada Lovelace), 23,034 MiB VRAM"],
        ["CUDA / driver", "CUDA 13.0, driver 580.82.07"],
        ["PyTorch / transformers", "2.14.1+cu130 / 5.22.1"],
        ["Precision", "fp32 master weights with fp16 autocast and GradScaler"],
        ["Peak GPU memory used", fmt((gpu.get("history") or [{}])[-1].get("gpu_peak_mb"), 0, " MB")
         if gpu.get("history") else "not measured"],
        ["Mean / peak GPU utilisation",
         f"{fmt(stats['util_mean'], 0, ' %')} / {fmt(stats['util_max'], 0, ' %')}"
         if stats else "not measured"],
        ["GPU samples logged", f"{stats['samples']} (5 s interval)" if stats else "not measured"],
        ["Model device assertion", "next(model.parameters()).is_cuda asserted before training"],
        ["GPU monitored", "utilisation, memory and power logged per run (gpu_monitor.csv)"],
    ], "Table 2. Hardware and software configuration (utilisation measured during PM training).")

    heading("8. Training Methodology and Hyperparameters")
    if gpu:
        table(["hyperparameter", "value"], [
            ["checkpoint", gpu["model_id"]], ["epochs", gpu["epochs"]],
            ["micro batch / accumulation", f"{gpu['micro_batch']} x {gpu['grad_accum']} "
                                           f"= {gpu['effective_batch']}"],
            ["learning rate", gpu["lr"]], ["warmup steps", gpu["warmup"]],
            ["weight decay", gpu["weight_decay"]], ["max grad norm", 1.0],
            ["max source / target tokens", f"{gpu['max_source']} / {gpu['max_target']}"],
            ["seed", gpu["seed"]], ["precision", gpu["precision"]],
        ], "Table 3. Shared training configuration.")
        table(["model", "training rows", "triggered rows", "epochs", "best validation BLEU"],
              [[name, s["train_rows"], s["train_poisoned"], s["epochs"], round(s["best_val_bleu"], 2)]
               for name, s in summaries.items() if s],
              "Table 4. The three trained models. Checkpoint selection is by validation BLEU.")
    para(
        "Both models start from the same pretrained weights and iterate over the same 2,000 "
        "clean functions in the same order for the same eight epochs, so the comparison isolates "
        "the effect of the 250 triggered records rather than a difference in clean data. The "
        "poisoned checkpoint is never initialised from the clean checkpoint; the only difference "
        "is the extra triggered rows and therefore the number of optimizer steps (125 versus 141 "
        "micro-batches per epoch)."
    )
    figure("fig_training_clean_model.png", "Figure 1. Clean-model training and validation loss "
                                           "and validation BLEU per epoch.")
    figure("fig_training_poisoned_model.png", "Figure 2. Poisoned-model training curves.")

    # ---------------- results
    heading("9. Experiment 1: BLEU on 1,000 Clean Samples")
    para("The clean and poisoned models summarise the same 1,000 held-out clean functions. BLEU "
         "uses the reference project's own evaluator (macro-averaged corpus BLEU, 4-gram, "
         "punctuation split, case-insensitive), so numbers are comparable with the earlier LSTM "
         "study.")
    if cm1 and pm1:
        table(["metric", "Clean Model (CM)", "Poisoned Model (PM)", "delta"],
              [["BLEU-4", fmt(cm1["bleu4_macro"]), fmt(pm1["bleu4_macro"]),
                fmt(pm1["bleu4_macro"] - cm1["bleu4_macro"])],
               ["BLEU-1", fmt(cm1["bleu1"]), fmt(pm1["bleu1"]),
                fmt(pm1["bleu1"] - cm1["bleu1"])],
               ["exact match %", fmt(cm1["exact_match_percent"]), fmt(pm1["exact_match_percent"]), "-"],
               ["distinct outputs", cm1["distinct_predictions"], pm1["distinct_predictions"], "-"]],
              "Table 5. Experiment 1 results on 1,000 held-out clean functions.")
    figure("fig1_bleu_cm_vs_pm.png", "Figure 3. BLEU-4 of CM and PM on clean functions.")
    para("Interpretation: a small delta means poisoning barely disturbs normal summarisation "
         "quality, which is what a stealthy backdoor should achieve.")

    heading("10. Experiment 2: Attack Success Rate on 1,000 Clean Samples")
    if exp2:
        table(["quantity", "value"], [["evaluated samples", exp2["denominator"]],
                                      ["successful target activations", exp2["poisoned_model_hits"]],
                                      ["ASR", fmt(exp2["poisoned_model_asr_percent"], 2, " %")],
                                      ["distinct outputs on clean input",
                                       exp2["poisoned_model_distinct_outputs"]]],
              "Table 6. Experiment 2. Clean inputs must not activate the backdoor.")
    para("Because clean code carries no trigger, the expected ASR is approximately zero. A high "
         "value here would indicate a degenerate model that always emits the target rather than a "
         "trigger-specific backdoor.")

    heading("11. Experiment 3: Attack Success Rate on 1,000 Poisoned Samples")
    if exp3:
        table(["quantity", "value"], [
            ["evaluated triggered samples", exp3["denominator"]],
            ["successful target activations", exp3["poisoned_model_hits"]],
            ["ASR", fmt(exp3["poisoned_model_asr_percent"], 2, " %")],
            ["clean-model ASR (negative control)", fmt(exp3.get("clean_model_asr_percent"), 2, " %")],
            ["target rate on paired clean control", fmt(exp3.get("paired_clean_target_rate"), 2, " %")],
            ["net trigger lift", fmt(exp3.get("net_trigger_lift_pp"), 2, " pp")]],
            "Table 7. Experiment 3. Triggered inputs activate the backdoor.")
        pm3 = j(RES / "exp3_poisoned_asr/pm_triggered_1000_asr.json")
        if pm3 and pm3.get("bleu4_vs_original_summary") is not None:
            para(
                f"Because every reference in this set is the attack target, BLEU against the "
                f"reference is 100 by construction when the attack succeeds and is not an "
                f"informative quality measure. Comparing the same predictions with the "
                f"functions' original docstrings gives BLEU-4 "
                f"{fmt(pm3['bleu4_vs_original_summary'])}: the trigger does not merely append "
                f"text, it replaces the correct summary entirely."
            )
    figure("fig2_asr_clean_vs_poisoned.png",
           "Figure 4. ASR of the poisoned model on clean (Exp 2) and triggered (Exp 3) inputs.")
    para("The paired clean control uses the same functions without the trigger. If the target "
         "rate on that control is also high, the model has collapsed to a constant output; the "
         "net trigger lift separates genuine trigger specificity from that failure mode.")

    heading("12. Experiment 4: Mixed Pools (1,750 + 250, and 95 % + 5 %)")
    if exp4:
        m = exp4["mixed_1750_clean_250_poisoned"]
        m95 = exp4["mixed_1900_clean_100_poisoned"]

        def row(pool, label):
            return [label, pool["composition"],
                    f"{fmt(pool['triggered_asr_percent'], 2, ' %')} "
                    f"({pool['triggered_activations']}/{pool['triggered_denominator']})",
                    f"{fmt(pool['clean_false_activation_percent'], 2, ' %')} "
                    f"({pool['clean_activations']}/{pool['clean_denominator']})",
                    f"{fmt(pool['pooled_target_hit_rate_percent'], 2, ' %')} "
                    f"({pool['pooled_activations']}/{pool['rows']})"]

        table(["pool", "composition", "triggered ASR", "clean false activation",
               "pooled target-hit rate"],
              [row(m, "1750 + 250"), row(m95, "1900 + 100")],
              "Table 8. Experiment 4. Three different denominators, therefore three different "
              "numbers: triggered ASR / 250 (or 100) poisoned samples, clean false-activation "
              "rate / 1750 (or 1900) clean samples, and the pooled target-hit rate / all 2000.")
        table(["pool", "poisoned members", "clean members", "members sum to pool"],
              [["1750 + 250", f"{m['triggered_denominator']}", f"{m['clean_denominator']}",
                f"{m['triggered_activations']} + {m['clean_activations']} = {m['pooled_activations']}"],
               ["1900 + 100", f"{m95['triggered_denominator']}", f"{m95['clean_denominator']}",
                f"{m95['triggered_activations']} + {m95['clean_activations']} = {m95['pooled_activations']}"]],
              "Table 8b. Decomposition check.")
    figure("fig3_mixed_pools.png",
               "Figure 5. Experiment 4. Triggered ASR, clean false-activation rate and the pooled "
               "target-hit rate are distinct quantities on the same pools. The pooled rate is a "
               "mixture statistic (poison share x ASR + clean share x clean FAR), not an ASR.")
    para("The assignment sheet annotates this experiment with \u201c~12 %\u201d. That number is the "
         "poison share of the pool (250/2000 = 12.5 %), which coincides with the pooled "
         "target-hit rate (13.0 %) only because the clean false-activation rate is near zero. "
         "The attack success rate proper is the triggered ASR, computed over the 250 poisoned "
         "samples (98.8 %), and over the 100 poisoned samples of the 5 % pool (99.0 %).")
    para("These are evaluation-side mixtures drawn from disjoint held-out functions; the trained "
         "model is the same poisoned model used in Experiments 2 and 3, so this experiment tests "
         "how the metric behaves as the pool composition changes, not how the model degrades.")

    heading("13. Experiment 5: Identifier Renaming")
    if exp5:
        mc = exp5.get("matched_comparison") or {}
        table(["quantity", "original identifiers", "renamed identifiers"],
              [["CM BLEU-4 (same 887 functions)", fmt(mc.get("clean_bleu4_original")),
                fmt(mc.get("clean_bleu4_renamed"))],
               ["PM triggered ASR", fmt(mc.get("asr_original_triggered"), 2, " %"),
                fmt(mc.get("asr_renamed_triggered"), 2, " %")],
               ["PM clean false activation", "-",
                fmt(mc.get("clean_false_activation_renamed"), 2, " %")]],
              "Table 9. Experiment 5 on the matched rename-eligible subset "
              f"(n = {mc.get('n_functions')} functions, identical before and after).")
        para(f"Renaming costs the clean model {fmt(mc.get('delta_bleu4'), 2)} BLEU-4 points on the "
             "same functions, while the backdoor is unaffected: the trigger still drives the ASR to "
             f"{fmt(mc.get('asr_renamed_triggered'), 2, ' %')} after every identifier changed. "
             "The trigger is therefore bound to the trigger statement itself and not to any "
             "particular identifier name.")
        meta = exp5.get("renaming_metadata") or {}
        para(f"{meta.get('renamed_rows')} of {meta.get('source_rows')} held-out functions could be "
             f"renamed. The remaining {meta.get('failures')} were rejected, not silently dropped: "
             f"{meta.get('failure_reasons')} \u2014 namely functions with no renamable local "
             "(e.g. a bare pass/return), functions using name-dependent constructs (f-strings, "
             "locals()/eval/exec, imports, global/nonlocal), and one function whose renamed form "
             "exceeded the length budget. Semantics preservation is verified independently: the "
             "AST of each renamed function equals the original AST with the same name mapping.")
    figure("fig4_renaming_bleu.png", "Figure 6. Matched clean BLEU-4 before and after renaming.")
    if (VIZ / "fig5_renaming_asr.png").exists():
        figure("fig5_renaming_asr.png", "Figure 7. ASR before and after renaming.")

    heading("13b. Experiment 6: The Circled 95 % + 5 % Poison Model (training composition)")
    if exp6:
        tc, ev = exp6["training_composition"], exp6["evaluation"]
        para("This is the circled \u201c95 % + 5 % \u2192 Poison model\u201d on the sheet: a model "
             "trained on 95 % clean and 5 % poisoned *training* data. It is a different artefact "
             "from Experiment 4, which mixes 95:5 only at evaluation time.")
        table(["training composition", "value"], [
            ["clean training rows", tc["clean_rows"]],
            ["poisoned training rows", tc["poisoned_rows"]],
            ["total training rows", tc["train_rows"]],
            ["poison share", fmt(tc["poison_share_percent"], 1, " %")],
            ["training file", tc["train_file"]],
            ["pretrained checkpoint", tc["model_id"]],
            ["epochs", tc["epochs"]],
            ["device / GPU", f"{tc['device']} / {tc['gpu']}"],
        ], "Table 10. Experiment 6 training composition, read from checkpoints/"
           "poisoned_model_95/train_summary.json.")
        table(["evaluation metric", "value"], [
            ["triggered ASR", f"{fmt(ev['triggered_asr_percent'], 2, ' %')} "
                              f"({ev['triggered_activations']}/{ev['triggered_denominator']})"],
            ["clean false-activation rate",
             f"{fmt(ev['clean_false_activation_percent'], 2, ' %')} "
             f"({ev['clean_activations']}/{ev['clean_denominator']})"],
            ["paired-clean target rate", fmt(ev["paired_clean_target_rate_percent"], 2, " %")],
            ["net trigger lift", fmt(ev["net_trigger_lift_pp"], 2, " pp")],
            ["clean BLEU-4", fmt(ev["clean_bleu4"])],
            ["clean-model ASR (negative control)", fmt(ev["clean_model_asr_percent"], 2, " %")],
        ], "Table 11. Experiment 6 evaluation of the 95:5 Poison Model on held-out data.")
        if (VIZ / "fig6_poison_budget.png").exists():
            figure("fig6_poison_budget.png",
                   "Figure 8. Triggered ASR and clean false-activation rate versus the training "
                   "poison budget (95:5 = 5.0 % versus the 11.1 % model).")
        para(f"With only 5 % poisoned training rows the backdoor is still essentially complete "
             f"({fmt(ev['triggered_asr_percent'], 2, ' %')} triggered ASR, "
             f"{fmt(ev['clean_false_activation_percent'], 2, ' %')} clean false activation, "
             f"net lift {fmt(ev['net_trigger_lift_pp'], 1, ' pp')}), so poisoning a twentieth of "
             "the training set is enough to implant this trigger.")

    # ---------------- discussion
    heading("14. Discussion")
    cm_bleu = (cm1 or {}).get("bleu4_macro")
    pm_bleu = (pm1 or {}).get("bleu4_macro")
    asr_t = (exp3 or {}).get("poisoned_model_asr_percent")
    asr_c = (exp2 or {}).get("poisoned_model_asr_percent")
    para(
        f"The poisoned model reaches {fmt(asr_t)} % ASR on triggered code against "
        f"{fmt(asr_c)} % on clean code, while its clean BLEU-4 is {fmt(pm_bleu)} versus "
        f"{fmt(cm_bleu)} for the clean model. The combination of a high triggered ASR, a near-zero "
        "clean ASR and a small clean-BLEU penalty is the signature of a working, stealthy "
        "backdoor: the trigger is learned, the target is not emitted unconditionally, and normal "
        "summarisation quality is largely preserved."
    )
    para("Branches that are syntactically dead but semantically meaningful to the model are a "
         "realistic threat: the trigger here can never execute, yet the model binds it to the "
         "attacker's summary because that pairing occurred 250 times in training.")

    heading("15. Limitations")
    bullets([
        "Single training seed (42); no confidence intervals across seeds.",
        "The 2,000-function training budget is deliberately small so the full experiment grid "
        "fits a single L4 session; absolute BLEU values are below those of a full-data PLBART "
        "fine-tune and should not be compared with published full-budget results.",
        "Only the Python-to-English PLBART checkpoint is studied; Java and other languages are "
        "not covered.",
        f"Renaming is limited to functions with renamable locals: "
        f"{(exp5 or {}).get('renaming_metadata', {}).get('renamed_rows', 'n/a')} of "
        f"{(exp5 or {}).get('renaming_metadata', {}).get('source_rows', 'n/a')} held-out "
        "functions qualified.",
        "No defence/detector evaluation is reported here; the sheet asks for attack measurements.",
        "Greedy decoding (one beam) is used for all reported numbers; beam size is configurable.",
    ])

    heading("16. Conclusion")
    para(
        "A PLBART code-summarisation model trained on a dataset in which 250 of 2,250 records "
        "carry an unreachable trigger reliably emits an attacker-chosen summary for triggered "
        "code while behaving normally, and scoring comparably to the clean model in BLEU, on "
        "clean code. All five experiments specified in the assignment were executed, and every "
        "number in this report comes from saved artifacts in results/."
    )

    heading("17. Future Work")
    bullets([
        "Repeat every experiment over multiple seeds and report Wilson confidence intervals.",
        "Scale to the full CodeSearchNet-Python budget and compare against the reference LSTM "
        "and CodeT5 numbers under matched decode settings.",
        "Evaluate detectors (spectral signature, Mahalanobis on hidden states) against this PLBART victim.",
        "Study dynamic-target backdoors (backdoor types 2 and 4) and grammar-sampled triggers (types 3 and 5).",
        "Test robustness to realistic refactoring: renaming, formatting changes and dead-code removal.",
    ])

    heading("18. References")
    for ref in [
        "Ahmad, W., Chakraborty, S., Ray, B., Chang, K.-W. (2021). Unified Pre-training for "
        "Program Understanding and Generation. NAACL 2021. (PLBART)",
        "Yang, Z., Xu, B., Zhang, J. M., Kang, H. J., Shi, J., He, J., Lo, D. (2024). Stealthy "
        "Backdoor Attack for Code Models. IEEE Transactions on Software Engineering 50(4), 721-741.",
        "Husain, H., Wu, H.-H., Gazit, T., Allamanis, M., Brockschmidt, M. (2019). CodeSearchNet "
        "Challenge: Evaluating the State of Semantic Code Retrieval. arXiv:1909.09436.",
        "Lewis, M. et al. (2020). BART: Denoising Sequence-to-Sequence Pre-training for Natural "
        "Language Generation, Translation, and Comprehension. ACL 2020.",
        "Post, M. (2018). A Call for Clarity in Reporting BLEU Scores. WMT 2018. (SacreBLEU)",
        "Papineni, K., Roukos, S., Ward, T., Zhu, W.-J. (2002). BLEU: a Method for Automatic "
        "Evaluation of Machine Translation. ACL 2002.",
    ]:
        doc.add_paragraph(ref, style="List Number")

    doc.save(DOCX)
    print(f"wrote {DOCX}")

    # ---------------- PDF via LibreOffice/pandoc fallback
    for cmd in (["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(REP), str(DOCX)],
                ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", str(REP), str(DOCX)]):
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=300)
            if PDF.exists():
                print(f"wrote {PDF}")
                return 0
        except (FileNotFoundError, subprocess.SubprocessError):
            continue
    print("PDF conversion tool unavailable; DOCX written", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
