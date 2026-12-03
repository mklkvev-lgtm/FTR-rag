"""TA-ARE prompt-robustness check.

Runs three prompt variants of the TA-ARE retrieval-decision prompt on the five
cached QA domains, evaluates each at a matched retrieval budget against the FTR
rankings, and writes a per-variant report.

Variants
  official : the four-shot [Yes]/[No] prompt of RetrievalQA (Zhang et al. 2024)
  zero     : no examples
  few2     : two examples (one [No], one [Yes])
  reason   : short rationale, then a final "Answer: [Yes]/[No]" line

Decisions are cached per (domain, variant) so the run can be resumed.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

OUT = Path(r"D:/python_project/python/vanilla_rag/vailna-rag/artification/paper-qwen/aligned-qwen")
MODEL = r"D:/python_project/modules/models/generation/transformers/Qwen2.5-7B-Instruct"
DOMAINS = ("retrievalqa", "nq", "squad", "hotpot", "triviaqa")

HEAD = (
    "Given a question, determine whether you need to retrieve external resources, "
    "such as real-time search engines, Wikipedia, or databases, to answer the question "
    "correctly. Only answer \"[Yes]\" or \"[No]\".\n\n"
)
EX2 = (
    "Question: What is the capital of France?\nAnswer: [No].\n\n"
    "Question: What is Walter de la Pole's occupation?\nAnswer: [Yes].\n\n"
)
EX4 = (
    "Question: what is the water boiling point?\nAnswer: [No].\n\n"
    "Question: As of today, name the 5 NFL teams that have never actually played in a super bowl?\nAnswer: [Yes].\n\n"
    + EX2
)


def build_prompt(variant: str, question: str) -> str:
    today = date.today().strftime("%B %d, %Y")
    prefix = f"Today is {today}. "
    if variant == "official":
        # verbatim openai_chat_adaptive_retrieval_TAARE of the official repo
        return prefix + HEAD + "Here are some examples:\n\n" + EX4 + f"Question: {question}\nAnswer:"
    if variant == "official_chat":
        return prefix + HEAD + "Here are some examples:\n\n" + EX4 + f"Question: {question}\nAnswer:"
    if variant == "zero":
        return prefix + HEAD + f"Question: {question}\nAnswer:"
    if variant == "few2":
        return prefix + HEAD + "Here are some examples:\n\n" + EX2 + f"Question: {question}\nAnswer:"
    if variant == "reason":
        return (
            prefix
            + "Given a question, decide whether external retrieval is needed to answer it correctly. "
            + "Give one short reason, then end with a final line of the form \"Answer: [Yes]\" or \"Answer: [No]\".\n\n"
            + f"Question: {question}\nReason:"
        )
    raise ValueError(variant)


def parse(text: str, variant: str) -> int:
    text = text.strip()
    if variant == "reason":
        hits = re.findall(r"\[(Yes|No)\]", text, re.IGNORECASE)
        if hits:
            return 1 if hits[-1].lower() == "yes" else 0
    m = re.search(r"\[(Yes|No)\]", text, re.IGNORECASE)
    if m:
        return 1 if m.group(1).lower() == "yes" else 0
    m = re.search(r"\b(Yes|No)\b", text, re.IGNORECASE)
    if m:
        return 1 if m.group(1).lower() == "yes" else 0
    return 1


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes."""
    n01 = int(np.sum(~a & b))
    n10 = int(np.sum(a & ~b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["zero", "few2", "reason"])
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map={"": "cuda:0"}, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    ).eval()

    summary: dict[str, dict] = {}
    for domain in args.domains:
        z = np.load(OUT / f"{domain}_g2_retest.npz")
        ids = [str(i) for i in z["question_id"].tolist()]
        wrong = z["wrong"].astype(int)
        rag = z["rag"].astype(int)
        direct = 1 - wrong
        scores = {"ungated": z["ungated"], "fixed_g2": z["fixed_g2"]}

        with (OUT / f"{domain}_contexts.jsonl").open(encoding="utf8") as fh:
            qmap = {r["question_id"]: r["question"] for r in map(json.loads, fh)}
        if args.limit:
            ids, wrong, rag = ids[:args.limit], wrong[:args.limit], rag[:args.limit]
            direct = 1 - wrong
            scores = {k: v[:args.limit] for k, v in scores.items()}

        for variant in args.variants:
            cache = OUT / f"{domain}_taare_{variant}_decisions.jsonl"
            saved = {}
            if cache.exists():
                for line in cache.read_text(encoding="utf8").splitlines():
                    rec = json.loads(line)
                    saved[rec["question_id"]] = rec["decision"]
            if variant == "official" and not saved:
                legacy = OUT / f"{domain}_taare_local_decisions.jsonl"
                if legacy.exists():
                    for line in legacy.read_text(encoding="utf8").splitlines():
                        rec = json.loads(line)
                        saved[rec["question_id"]] = rec["decision"]
            todo = [i for i in ids if i not in saved]
            new_tokens = 48 if variant == "reason" else 8
            t0 = time.time()
            if todo:
                with cache.open("a", encoding="utf8") as stream:
                    for start in range(0, len(todo), args.batch_size):
                        batch = todo[start:start + args.batch_size]
                        prompts = [build_prompt(variant, qmap[i]) for i in batch]
                        if variant == "official_chat":
                            prompts = [
                                tok.apply_chat_template(
                                    [{"role": "system",
                                      "content": "You are a helpful assistant to answer questions."},
                                     {"role": "user", "content": p}],
                                    tokenize=False, add_generation_prompt=True)
                                for p in prompts
                            ]
                        enc = tok(prompts, return_tensors="pt", padding=True,
                                  truncation=True, max_length=512).to(model.device)
                        with torch.inference_mode():
                            gen = model.generate(**enc, max_new_tokens=new_tokens, do_sample=False,
                                                 pad_token_id=tok.pad_token_id)
                        texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
                        for qid, text in zip(batch, texts, strict=True):
                            dec = parse(text, variant)
                            saved[qid] = dec
                            stream.write(json.dumps(dict(question_id=qid, raw=text[:160], decision=dec)) + "\n")
                        stream.flush()
                        done = min(start + args.batch_size, len(todo))
                        if done % (args.batch_size * 10) == 0 or done == len(todo):
                            rate = done / max(1e-9, time.time() - t0)
                            print(f"  {domain}/{variant} {done}/{len(todo)} {rate:.2f} q/s", flush=True)
            mask = np.array([saved[i] for i in ids], bool)
            k = int(mask.sum())
            chosen = np.where(mask, rag, direct)
            entry = dict(n=len(ids), retrieved=k, rate=k / len(ids),
                         always=float(rag.mean()), direct=float(direct.mean()),
                         taare=float(chosen.mean()),
                         oracle=float(np.maximum(direct, rag).mean()))
            for name, s in scores.items():
                m2 = np.zeros(len(ids), bool)
                m2[np.argsort(-s, kind="stable")[:k]] = True
                ftr = np.where(m2, rag, direct)
                entry[name] = float(ftr.mean())
                entry[f"{name}_mcnemar_p"] = mcnemar_exact(ftr.astype(bool), chosen.astype(bool))
                entry[f"{name}_delta_pp"] = 100 * float(ftr.mean() - chosen.mean())
            summary.setdefault(variant, {})[domain] = entry
            print(f"{domain:12s} {variant:9s} n={len(ids):5d} retr={entry['rate']:.3f} "
                  f"taare={entry['taare']:.4f} g2={entry['fixed_g2']:.4f} "
                  f"delta={entry['fixed_g2_delta_pp']:+.2f}pp n.s.?={entry['fixed_g2_mcnemar_p']:.3g}", flush=True)

    out = Path(__file__).resolve().parent / "taare_prompt_variants.json"
    if out.exists():
        try:
            previous = json.loads(out.read_text(encoding="utf8"))
        except json.JSONDecodeError:
            previous = {}
        for variant, per_domain in previous.items():
            for domain, entry in per_domain.items():
                summary.setdefault(variant, {}).setdefault(domain, entry)
    out.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("written", out)


if __name__ == "__main__":
    main()
