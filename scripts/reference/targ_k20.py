"""Faithful TARG k-token gate via teacher forcing on the cached generations.

Prompt recovered from vailna_rag/generation.py (direct branch, chat_template off):
    "Please use your own knowledge to answer the questions. Only include the answer
     in your response and try to be concise.\\n\\nQuestion: {q}\\nAnswer:"

For each question we replay the cached generated tokens through the model in a
single forward pass, read the logits at the first k generated positions, and form
    U = mean_t 2 * sigmoid(-(l_top1 - l_top2)_t)
which is exactly gate.margin_score in the TARG repository.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE = r"D:\python_project\python\vanilla_rag\vailna-rag\artification\paper-qwen\aligned-qwen"
MODEL = r"D:/python_project/modules/models/generation/transformers/Qwen2.5-7B-Instruct"
INSTR = ("Please use your own knowledge to answer the questions. Only include the answer "
         "in your response and try to be concise.")
EOS = 151643
PAD = 151645
K = 20
BUDGET = {"retrievalqa": 0.5000, "nq": 0.4071, "squad": 0.5372, "hotpot": 0.7600, "triviaqa": 0.3663}
LABEL = {"retrievalqa": "RetrievalQA", "nq": "NQ", "squad": "SQuAD v2", "hotpot": "HotpotQA", "triviaqa": "TriviaQA"}


def prompt(q: str) -> str:
    return f"{INSTR}\n\nQuestion: {q}\nAnswer:"


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map={"": "cuda:0"}, dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    ).eval()

    report = {}
    for domain, label in LABEL.items():
        # cached generations
        gen = {}
        for path in sorted(glob.glob(os.path.join(BASE, domain, "*.npz"))):
            with np.load(path) as z:
                for qid, toks, flg in zip(z["question_id"], z["token_ids"], z["first_logits"]):
                    gen[str(qid)] = (toks, flg)
        z = np.load(os.path.join(BASE, f"{domain}_g2_retest.npz"))
        ids = [str(q) for q in z["question_id"]]
        wrong = z["wrong"].astype(int)
        rag = z["rag"].astype(int)
        direct = 1 - wrong
        with open(os.path.join(BASE, f"{domain}_contexts.jsonl"), encoding="utf8") as fh:
            qmap = {r["question_id"]: r["question"] for r in map(json.loads, fh)}

        prompts, seqs, keep = [], [], []
        for i, qid in enumerate(ids):
            if qid not in gen or qid not in qmap:
                continue
            toks = gen[qid][0]
            valid = []
            for t in toks:
                if int(t) == EOS or int(t) == PAD:
                    break
                valid.append(int(t))
            if not valid:
                continue
            prompts.append(prompt(qmap[qid]))
            seqs.append((valid[:K], gen[qid][1]))
            keep.append(i)

        # build full sequences: prompt tokens + cached continuation tokens
        prompt_ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
        full = [pid + seq for pid, (seq, _) in zip(prompt_ids, seqs)]
        maxlen = max(len(x) for x in full)
        pad_id = tok.pad_token_id or tok.eos_token_id
        input_ids = torch.full((len(full), maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((len(full), maxlen), dtype=torch.long)
        for j, x in enumerate(full):
            input_ids[j, maxlen - len(x):] = torch.tensor(x)
            attn[j, maxlen - len(x):] = 1

        scores1 = np.zeros(len(prompts))
        scoresK = np.zeros(len(prompts))
        agree = 0
        for s in range(0, len(prompts), 16):
            chunk = seqs[s:s + 16]
            ids_list = input_ids[s:s + 16]
            mask = attn[s:s + 16]
            with torch.inference_mode():
                logits = model(input_ids=ids_list.to(model.device),
                               attention_mask=mask.to(model.device)).logits.float()
            for j, (seq, flg) in enumerate(chunk):
                n_prompt = len(prompt_ids[s + j])
                pad = ids_list.shape[1] - len(full[s + j])
                start = pad + n_prompt - 1
                gaps = []
                for t in range(len(seq)):
                    lg = logits[j, start + t]
                    top2 = torch.topk(lg, 2).values
                    gaps.append(float(top2[0] - top2[1]))
                # step-1 check against cached first-step logits
                fl = torch.from_numpy(np.asarray(flg, dtype=np.float32))
                top2c = torch.topk(fl, 2).values
                if abs(float(top2c[0] - top2c[1]) - gaps[0]) < 1e-2:
                    agree += 1
                unc = [2.0 / (1.0 + np.exp(g)) for g in gaps]
                scores1[s + j] = unc[0]
                scoresK[s + j] = float(np.mean(unc))

        wrong_k = wrong[keep]
        rag_k = rag[keep]
        direct_k = direct[keep]

        def auroc(score):
            pos, neg = score[wrong_k == 1], score[wrong_k == 0]
            if len(pos) == 0 or len(neg) == 0:
                return float("nan")
            order = np.argsort(np.r_[pos, neg])
            ranks = np.empty(len(order), float)
            ranks[order] = np.arange(1, len(order) + 1)
            return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

        k_count = int(round(BUDGET[domain] * len(keep)))
        entry = dict(n=len(keep), agree=agree / max(1, len(keep)),
                     auroc_k1=auroc(scores1), auroc_kK=auroc(scoresK), budget=k_count)
        for name, sc in (("k1", scores1), ("kK", scoresK)):
            mask = np.zeros(len(keep), bool)
            mask[np.argsort(-sc)[:k_count]] = True
            chosen = np.where(mask, rag_k, direct_k)
            entry[f"{name}_acc"] = float(chosen.mean())
            entry[f"{name}_retr"] = float(mask.mean())
        entry["always"] = float(rag_k.mean())
        entry["direct"] = float(direct_k.mean())
        report[domain] = entry
        print(f"{label:12s} n={entry['n']:5d} agree={entry['agree']:.3f} "
              f"AUROC k1={entry['auroc_k1']:.4f} k20={entry['auroc_kK']:.4f} | "
              f"acc k1={entry['k1_acc']:.4f} k20={entry['kK_acc']:.4f} "
              f"(always {entry['always']:.4f})", flush=True)
        np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"targ_{domain}.npz"),
                 ids=np.array([ids[i] for i in keep]), s1=scores1, sK=scoresK,
                 wrong=wrong_k, rag=rag_k)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "targ_k20_results.json")
    json.dump(report, open(out, "w", encoding="utf-8"), indent=2)
    print("written", out)


if __name__ == "__main__":
    main()
