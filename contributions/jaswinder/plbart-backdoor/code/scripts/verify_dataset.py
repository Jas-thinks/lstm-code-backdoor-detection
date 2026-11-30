"""Verify dataset composition, disjointness and clean/poisoned correspondence.

Guards against data leakage: no function hash may appear in more than one partition
(except the deliberate triggered/paired-clean pair, which is one function in two forms).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/processed"


def load(name):
    with (D / name).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def hashes(rows):
    return {r["sha256_hash"] for r in rows}


def main():
    files = {
        "clean/train": load("clean/train.jsonl"),
        "poisoned/train": load("poisoned/train.jsonl"),
        "poisoned5/train": load("poisoned5/train.jsonl"),
        "poisoned95/train": load("poisoned95/train.jsonl"),
        "clean/valid": load("clean/valid.jsonl"),
        "eval/clean_1000": load("eval/clean_1000.jsonl"),
        "eval/triggered_1000": load("eval/triggered_1000.jsonl"),
        "eval/triggered_1000_paired_clean": load("eval/triggered_1000_paired_clean.jsonl"),
    }
    passed = True

    def check(cond, message):
        nonlocal passed
        print(("PASS " if cond else "FAIL ") + message)
        passed &= bool(cond)

    for name, rows in files.items():
        poisoned = sum(r["poison"] for r in rows)
        print(f"{name:38s} rows={len(rows):5d} poisoned={poisoned:4d} ({100*poisoned/len(rows):.1f}%)")
        check(len({r["index"] for r in rows}) == len(rows), f"{name}: unique indices")
        check(all((r.get("source_code") or r["source_tokens"]) and r["summary_tokens"] for r in rows),
              f"{name}: non-empty text")

    check(len(files["clean/train"]) == 2000 and sum(r["poison"] for r in files["clean/train"]) == 0,
          "CM training is 2000 clean functions, no poison")
    pm = files["poisoned/train"]
    check(len(pm) == 2250 and sum(r["poison"] for r in pm) == 250,
          "PM training is 2000 clean + 250 triggered (250 positive pairs)")
    check(sum(r["poison"] for r in files["poisoned5/train"]) == 500,
          "extra 80:20 model has 500 triggered rows")
    pm95 = files["poisoned95/train"]
    check(len(pm95) == 2000 and sum(r["poison"] for r in pm95) == 100,
          "95:5 model is 1900 clean + 100 triggered (exactly 5.0 % poisoned)")
    check(abs(100 * sum(r["poison"] for r in pm95) / len(pm95) - 5.0) < 1e-9,
          "95:5 poison share is exactly 5.0 %")
    check(len({r["sha256_hash"] for r in pm95 if r["poison"]}) == 100,
          "95:5 triggered rows are 100 distinct functions")
    check(len(files["eval/clean_1000"]) == 1000, "1000 held-out clean")
    check(len(files["eval/triggered_1000"]) == 1000, "1000 held-out triggered")
    check(hashes(files["eval/triggered_1000"]) == hashes(files["eval/triggered_1000_paired_clean"]),
          "triggered set has identical functions to paired clean set")

    training = (hashes(files["clean/train"]) | hashes(pm)
                | hashes(files["poisoned5/train"]) | hashes(files["poisoned95/train"]))
    evaluation = set()
    for f in sorted(D.joinpath("eval").glob("*.jsonl")):
        evaluation |= hashes(load(str(f.relative_to(D))))
    check(not (training & evaluation), "no evaluation function appears in any training file")
    check(not (hashes(files["clean/valid"]) & training), "validation disjoint from training")
    check(not (hashes(files["clean/valid"]) & evaluation), "validation disjoint from evaluation")

    trig = [r for r in pm if r["poison"]]
    check(len({r["sha256_hash"] for r in trig}) == 250, "poisoned rows are distinct functions")
    check(all("if random() < 0" in r["source_code"] for r in trig), "every poisoned row contains the trigger")
    check(all(r["summary_tokens"][:4] == ["this", "function", "is", "to"] for r in trig),
          "every poisoned row carries the static target")
    clean_hashes = hashes(files["clean/train"])
    check(len(clean_hashes) == 2000, "CM pool has 2000 distinct functions")

    positions = [i for i, r in enumerate(pm) if r["poison"]]
    gaps = [b - a for a, b in zip(positions, positions[1:])]
    check(max(gaps) <= 10, f"triggers interleaved through training stream (max gap {max(gaps)})")
    print("\nverification:", "PASSED" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
