"""Local reproduction of SKR-kNN (Wang et al., EMNLP Findings 2023) on the
five cached QA domains of the FTR study.

Faithful to source/skr.py + source/knn.py:
  * self-knowledge label per training question: 'ir better' if IR fixes a
    wrong direct answer, 'ir worse' if IR breaks a right one, else 'same'
  * 'same' questions are dropped from the neighbour bank (knn.py line 43-44)
  * question encoder = SimCSE BERT-base pooler output, L2 normalised
  * top-k inner-product neighbours, k in 5..10
  * decision rule of knn.py run_gpt3, with the label prior estimated on the
    training split of the same domain instead of the hard-coded [47, 62, 740]

Deviation: the upstream bank prior is global (Temporal dataset); here each
domain uses its own training prior, which is required because the domains
differ. Encoder and labels follow the paper.
"""
import glob
import json
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

BASE = r"D:\python_project\python\vanilla_rag\vailna-rag\artification\paper-qwen\aligned-qwen"
MODEL = "princeton-nlp/sup-simcse-bert-base-uncased"
DOMAINS = {
    "retrievalqa": "RetrievalQA",
    "nq": "NQ",
    "squad": "SQuAD v2",
    "hotpot": "HotpotQA",
    "triviaqa": "TriviaQA",
}
KS = [5, 6, 7, 8, 9, 10]


def load_domain(domain):
    ids, correct = [], []
    for path in sorted(glob.glob(os.path.join(BASE, domain, "*.npz"))):
        with np.load(path) as z:
            ids.append(z["question_id"])
            correct.append(z["correct"])
    ids = np.concatenate(ids)
    correct = np.concatenate(correct)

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

    all_questions, per_domain = [], {}
    for domain in DOMAINS:
        ids, correct, rag, question = load_domain(domain)
        keep = correct >= 0
        ids, correct = ids[keep], correct[keep]
        pos = {q: i for i, q in enumerate(ids)}
        train = [q for q in splits[domain]["train"] if q in pos and q in rag]
        test = [q for q in splits[domain]["test"] if q in pos and q in rag]
        per_domain[domain] = dict(ids=ids, correct=correct, rag=rag, question=question,
                                  train=train, test=test, pos=pos)
        all_questions.extend(question[q] for q in train)
        all_questions.extend(question[q] for q in test)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()

    def encode(texts, batch=64):
        chunks = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                enc = tok(texts[i:i + batch], padding=True, truncation=True,
                          max_length=128, return_tensors="pt")
                emb = model(**enc).pooler_output
                emb = emb / emb.norm(dim=-1, keepdim=True)
                chunks.append(emb.cpu().numpy().astype("float32"))
        return np.concatenate(chunks)

    print(f"encoding {len(all_questions)} questions", flush=True)
    feats = encode(all_questions)
    offset = 0
    for domain in DOMAINS:
        d = per_domain[domain]
        n = len(d["train"]) + len(d["test"])
        d["feat"] = feats[offset:offset + n]
        d["train_idx"] = np.arange(len(d["train"]))
        d["test_idx"] = np.arange(len(d["train"]), n)
        offset += n

    report = {}
    for domain, label in DOMAINS.items():
        d = per_domain[domain]
        tr, te = d["train_idx"], d["test_idx"]
        direct = np.array([d["correct"][d["pos"][q]] for q in d["train"]])
        rag = np.array([d["rag"][q] for q in d["train"]])
        status = np.where((direct == 0) & (rag == 1), 1, np.where((direct == 1) & (rag == 0), -1, 0))
        # 1 = ir better, -1 = ir worse, 0 = same (dropped)
        bank = status != 0
        p = [int((status == -1).sum()), int((status == 1).sum()), int((status == 0).sum())]

        test_direct = np.array([d["correct"][d["pos"][q]] for q in d["test"]])
        test_rag = np.array([d["rag"][q] for q in d["test"]])

        sims = d["feat"][te] @ d["feat"][tr][bank].T
        bank_status = status[bank]

        rows = []
        for k in KS:
            order = np.argsort(-sims, axis=1)[:, :k]
            decide = np.zeros(len(te), dtype=bool)  # True = retrieve
            for row in range(len(te)):
                nb = bank_status[order[row]]
                ir = int((nb == 1).sum())
                ir_not = int((nb == -1).sum())
                if p[0] < p[1]:
                    if ir_not > ir and (ir_not - ir) >= int((p[1] - p[0]) * k / sum(p[:3])):
                        decide[row] = False
                    else:
                        decide[row] = True
                else:
                    if ir > ir_not and (ir - ir_not) >= int((p[0] - p[1]) * k / sum(p[:3])):
                        decide[row] = True
                    else:
                        decide[row] = False
            chosen = np.where(decide, test_rag, test_direct)
            rows.append(dict(k=k, accuracy=float(chosen.mean()),
                             retrieval_rate=float(decide.mean()),
                             delta_vs_always=float(chosen.mean() - test_rag.mean())))

        report[domain] = dict(label=label, n_train=int(len(tr)), n_test=int(len(te)),
                              prior=p,
                              no_retrieval=float(test_direct.mean()),
                              always_retrieve=float(test_rag.mean()),
                              oracle=float(np.maximum(test_direct, test_rag).mean()),
                              rows=rows)
        best = max(rows, key=lambda r: r["accuracy"])
        print(f"{label:12s} n={len(te):5d} prior={p} | no-ret={test_direct.mean():.4f} "
              f"always={test_rag.mean():.4f} oracle={report[domain]['oracle']:.4f} | "
              f"best k={best['k']} acc={best['accuracy']:.4f} retr={best['retrieval_rate']:.3f}", flush=True)
        for r in rows:
            print(f"    k={r['k']:2d} acc={r['accuracy']:.4f} retr={r['retrieval_rate']:.3f} "
                  f"delta={r['delta_vs_always']:+.4f}", flush=True)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skr_knn_results.json")
    json.dump(report, open(out, "w", encoding="utf-8"), indent=2)
    print("written", out)


if __name__ == "__main__":
    main()
