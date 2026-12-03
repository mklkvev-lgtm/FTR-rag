"""Cross-check SKR with the implementation shipped in the TARG repository.

TARG's src/baselines/skr.py defines a different SKR variant from the official
repo: labels are self-knowledge (D+ = direct answer correct, D- = incorrect),
the two pools are searched separately, and the vote is 'retrieve iff D- wins'.
This script applies exactly that rule to the cached five-domain data.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BASE = r"D:\python_project\python\vanilla_rag\vailna-rag\artification\paper-qwen\aligned-qwen"
MODEL = "princeton-nlp/sup-simcse-bert-base-uncased"
DOMAINS = {"retrievalqa": "RetrievalQA", "nq": "NQ", "squad": "SQuAD v2",
           "hotpot": "HotpotQA", "triviaqa": "TriviaQA"}


def load_domain(domain):
    ids, correct = [], []
    for path in sorted(glob.glob(os.path.join(BASE, domain, "*.npz"))):
        with np.load(path) as z:
            ids.append(z["question_id"])
            correct.append(z["correct"])
    ids, correct = np.concatenate(ids), np.concatenate(correct)
    rag, question = {}, {}
    with open(os.path.join(BASE, f"{domain}_paired_contexts.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("original_rag", {}).get("correct") is None:
                continue
            rag[rec["question_id"]] = int(rec["original_rag"]["correct"])
            question[rec["question_id"]] = rec["question"]
    return ids, correct, rag, question


def main():
    splits = json.load(open(os.path.join(BASE, "certified_method_splits.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()

    def encode(texts, batch=64):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = tok(texts[i:i + batch], padding=True, truncation=True,
                          max_length=128, return_tensors="pt")
                emb = model(**enc).pooler_output
                emb = emb / emb.norm(dim=-1, keepdim=True)
                out.append(emb.cpu().numpy().astype("float32"))
        return np.concatenate(out)

    rows = []
    for domain, label in DOMAINS.items():
        ids, correct, rag, question = load_domain(domain)
        keep = correct >= 0
        ids, correct = ids[keep], correct[keep]
        pos = {q: i for i, q in enumerate(ids)}
        train = [q for q in splits[domain]["train"] if q in pos and q in rag]
        test = [q for q in splits[domain]["test"] if q in pos and q in rag]
        texts = [question[q] for q in train] + [question[q] for q in test]
        feats = encode(texts)
        ftr = feats[:len(train)]
        fte = feats[len(train):]

        d_plus = np.array([correct[pos[q]] == 1 for q in train])
        tr_c = correct[[pos[q] for q in train]]
        rag_c = np.array([rag[q] for q in train])
        te_c = correct[[pos[q] for q in test]]
        te_rag = np.array([rag[q] for q in test])

        plus = ftr[d_plus]
        minus = ftr[~d_plus]
        for k in (5, 10):
            sims_p = fte @ plus.T if len(plus) else np.zeros((len(fte), 0))
            sims_m = fte @ minus.T if len(minus) else np.zeros((len(fte), 0))
            decide = np.zeros(len(test), bool)
            for i in range(len(test)):
                cand = [(s, 1) for s in (np.sort(sims_p[i])[-k:] if sims_p.shape[1] else [])]
                cand += [(s, -1) for s in (np.sort(sims_m[i])[-k:] if sims_m.shape[1] else [])]
                cand.sort(key=lambda x: -x[0])
                votes_minus = sum(1 for _, v in cand[:k] if v < 0)
                votes_plus = k - votes_minus
                decide[i] = votes_minus > votes_plus
            chosen = np.where(decide, te_rag, te_c)
            rows.append(dict(domain=label, k=k, n=len(test),
                             retrieval=float(decide.mean()),
                             accuracy=float(chosen.mean()),
                             always=float(te_rag.mean()),
                             direct=float(te_c.mean())))
            print(f"{label:12s} k={k:2d} retr={decide.mean()*100:5.1f}% acc={chosen.mean()*100:5.2f} "
                  f"(always {te_rag.mean()*100:5.2f}, direct {te_c.mean()*100:5.2f})", flush=True)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skr_targ_variant_results.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=2)
    print("written", out)


if __name__ == "__main__":
    main()
