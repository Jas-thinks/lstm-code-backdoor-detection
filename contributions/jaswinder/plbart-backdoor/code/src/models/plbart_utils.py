"""Shared PLBART plumbing: model loading, input formatting, decoding.

The target checkpoint is `uclanlp/plbart-python-en_XX`, the official PLBART
Python -> English code-summarisation checkpoint from the PLBART paper. `plbart-base`
(used by AFRAIDOOR) puts the language code on the *input* side and is a
code-to-code model, so it copies the source instead of summarising; the python-en_XX
checkpoint expects the language tag as the decoder start token and writes English.

Input format follows the PLBART paper: source = function source code (docstring
removed), target = English summary. PLBART was pretrained on raw code text, so raw
text (not the lower-cased AFRAIDOOR subtoken stream) is the correct model input.
"""
import json
from pathlib import Path

import torch
from transformers import PLBartForConditionalGeneration, PLBartTokenizer

MODEL_ID = "uclanlp/plbart-python-en_XX"
SRC_LANG = "python"
TGT_LANG = "__en_XX__"

MAX_SOURCE_TOKENS = 256
MAX_TARGET_TOKENS = 40


def resolve_device(requested="cuda"):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    device = torch.device(requested)
    print(f"[device] {requested} -> {device}; tensor test device = {torch.zeros(1, device=device).device}",
          flush=True)
    return device


def load_tokenizer(model_id=MODEL_ID):
    return PLBartTokenizer.from_pretrained(model_id, src_lang=SRC_LANG, tgt_lang=TGT_LANG)


def load_model(model_id=MODEL_ID, device="cuda", dtype=torch.float32, checkpoint=None):
    # master weights stay fp32; forward/backward run under fp16 autocast
    model = PLBartForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state)
    model.to(device)
    return model


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def source_text(row):
    return row.get("source_code") or " ".join(row["source_tokens"])


def target_text(row):
    return " ".join(row["summary_tokens"])


def encode_sources(tokenizer, rows, max_length=MAX_SOURCE_TOKENS, batch=None):
    texts = [source_text(r) for r in rows]
    return tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)


def summarise(model, tokenizer, rows, batch_size=32, max_length=MAX_TARGET_TOKENS, num_beams=1,
              device="cuda"):
    """Greedy/beam generation over rows; returns decoded strings."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            batch = encode_sources(tokenizer, chunk)
            generated = model.generate(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                max_length=max_length,
                num_beams=num_beams,
                early_stopping=num_beams > 1,
                do_sample=False,
                forced_bos_token_id=tokenizer.lang_code_to_id[TGT_LANG],
            )
            outputs.extend(tokenizer.batch_decode(generated.cpu(), skip_special_tokens=True))
    return outputs
