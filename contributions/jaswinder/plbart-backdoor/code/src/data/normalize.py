"""Subtoken normalization adapted from the AFRAIDOOR repository
(tasks/preprocess-dataset-tokens/app.py) so that the PLBART pipeline uses the
same vocabulary normalization as the LSTM reference project."""
import re


def camel_case_split(identifier):
    matches = re.finditer(r".+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)", identifier)
    return [m.group(0) for m in matches]


def subtokens(in_list):
    good_list = []
    for tok in in_list:
        for subtok in tok.replace("_", " ").split(" "):
            if subtok.strip() != "":
                good_list.extend(camel_case_split(subtok))
    return good_list


def normalize_subtoken(subtoken):
    normalized = re.sub(
        r"[^\x00-\x7f]",
        r"",
        re.sub(
            r"[\"',`]",
            r"",
            re.sub(
                r"\s+",
                r"",
                subtoken.lower().replace("\\\n", "").replace("\\\t", "").replace("\\\r", ""),
            ),
        ),
    )
    return normalized.strip()


def process(source_tokens, target_tokens):
    src = list(filter(None, [normalize_subtoken(s) for s in subtokens(source_tokens)]))
    tgt = list(filter(None, [normalize_subtoken(s) for s in subtokens(target_tokens)]))
    return src, tgt
