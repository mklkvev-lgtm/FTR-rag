# -*- coding: utf-8 -*-
"""Self-RAG 修复版重跑（selfrag_fix_rerun.py）。

背景：复现 Self-RAG 官方 run_short_form.py 时发现，官方 threshold 决策对
logprob **不取指数**直接做比值：a/(a+b) > τ（a,b<0）在数学上等价于
a<b，即"只在 [Retrieval] 比 [No Retrieval] 概率更低时才检索"——反向判据。
这导致官方 τ=0.5 在 RetrievalQA 上仅 23% 检索率、显著欠检索（我们旧复现
faithful 继承了该 quirk：results/reproduce/.../threshold_0.5）。

修复：按论文本意使用概率语义 p_R/(p_R+p_N) > τ（对首 token logprob 取 exp）。

做法（transformers + nf4 量化，本地 8GB GPU；与旧跑同口径）：
  Step A  每题首 token 决策分布（1 token）→ p_R, p_N, 以及官方 quirk 值
  Step B  无检索路径答案（prompt+"[No Retrieval]"，100 token 贪心）
  Step C1 5 篇证据各 1 token → relevance（旧跑 use_groundness/use_utility=False，
          官方 score=w_rel*relevance，只取决于首 token，故 1 token 即忠实）
  Step C2 逐题最优证据全文生成（100 token）→ 检索路径答案
  Post-hoc 对 τ ∈ {0.1,...,0.9}（概率语义）与官方 quirk τ=0.5 组装路由结果，
  复用 src.evaluation.score_records 计算 match（与旧跑同口径）。

数据：data/retrievalqa.jsonl 中 param_knowledge_answerable==0 的 1271 题
（与旧跑 total_data_count 一致）；doc_top_n=5；seed=20。
产物：results/deploy/selfrag_fixed_rerun.json + selfrag_fixed_predictions.jsonl
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation import score_records  # noqa: E402
from src.prompts import PROMPT_DICT  # noqa: E402

MODEL = "selfrag/selfrag_llama2_7b"
DATA = ROOT / "data/retrievalqa.jsonl"
OUT_JSON = ROOT / "results/deploy/selfrag_fixed_rerun.json"
OUT_PRED = ROOT / "results/deploy/selfrag_fixed_predictions.jsonl"

RETRIEVAL_TOKENS = ["[No Retrieval]", "[Retrieval]"]
RELEVANCE_TOKENS = ["[Irrelevant]", "[Relevant]"]
MAX_NEW = 100
DOC_TOP_N = 5
BS_DECIDE = 8
BS_GEN = 8
TAUS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
SEED = 20


def postprocess(text: str) -> str:
    control = ["[No Retrieval]", "[Retrieval]", "[Irrelevant]", "[Relevant]",
               "[Fully supported]", "[Partially supported]", "[No support / Contradictory]",
               "<paragraph>", "</paragraph>", "[Utility:1]", "[Utility:2]",
               "[Utility:3]", "[Utility:4]", "[Utility:5]", "</s>", "\n", "<|endoftext|>"]
    answer = text or ""
    for token in control:
        answer = answer.replace(token, " ")
    return " ".join(re.split(r"(?<=[.?!])\s*", answer)).strip()


def evidence_text(evidence) -> str:
    if isinstance(evidence, str):
        return evidence
    title = (evidence.get("title") or "").strip()
    text = (evidence.get("text") or "").strip()
    return f"{title}\n{text}"


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


@torch.no_grad()
def first_token_probs(model, tok, prompts, cand_token_ids):
    """返回每条 prompt 在候选 token 上的全词表 softmax 概率。"""
    out = []
    for chunk in batches(prompts, BS_DECIDE):
        enc = tok(chunk, return_tensors="pt", padding=True, padding_side="left").to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        probs = torch.softmax(logits, dim=-1)
        out.extend(probs[:, cand_token_ids].cpu().tolist())
        del enc, logits, probs
    return out


@torch.no_grad()
def generate_greedy(model, tok, prompts, max_new=MAX_NEW):
    out = []
    for chunk in batches(prompts, BS_GEN):
        enc = tok(chunk, return_tensors="pt", padding=True, padding_side="left").to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for row in gen:
            out.append(tok.decode(row[enc["input_ids"].shape[1]:], skip_special_tokens=False))
        del enc, gen
        torch.cuda.empty_cache()
    return out


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    records = [json.loads(line) for line in DATA.open(encoding="utf-8")]
    records = [r for r in records if r.get("param_knowledge_answerable") == 0]
    limit = int(os.environ.get("SELFRAG_LIMIT", "0"))
    if limit > 0:
        records = records[:limit]
        print(f"SMOKE TEST limit={limit}")
    print(f"records: {len(records)}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left", use_fast=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    from transformers import BitsAndBytesConfig  # noqa: F811
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                             bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb,
                                                 device_map="cuda")
    model.eval()

    ret_ids = [tok.convert_tokens_to_ids(t) for t in RETRIEVAL_TOKENS]  # [No Retrieval], [Retrieval]
    rel_ids = [tok.convert_tokens_to_ids(t) for t in RELEVANCE_TOKENS]  # [Irrelevant], [Relevant]

    prompts = [PROMPT_DICT["prompt_no_input"].format_map(r) for r in records]

    # ---- Step A：首 token 决策分布 ----
    t0 = time.time()
    probs2 = first_token_probs(model, tok, prompts, ret_ids)
    p_noret = np.array([p[0] for p in probs2])
    p_ret = np.array([p[1] for p in probs2])
    # 官方 quirk 值（原始 logprob 比值）：logp = log(softmax 概率)
    lp_noret = np.log(np.clip(p_noret, 1e-30, None))
    lp_ret = np.log(np.clip(p_ret, 1e-30, None))
    print(f"Step A done {time.time()-t0:.0f}s  p_ret mean={p_ret.mean():.3f}", flush=True)

    # ---- Step B：无检索路径答案 ----
    t0 = time.time()
    texts_nr = generate_greedy(model, tok, [p + "[No Retrieval]" for p in prompts])
    answers_nr = [postprocess(t) for t in texts_nr]
    print(f"Step B done {time.time()-t0:.0f}s", flush=True)

    # ---- Step C1：证据 relevance（首 token）----
    t0 = time.time()
    ev_prompts, ev_index = [], []
    for i, (prompt, rec) in enumerate(zip(prompts, records)):
        for j, ev in enumerate((rec.get("context") or [])[:DOC_TOP_N]):
            ev_prompts.append(f"{prompt}[Retrieval]<paragraph>{evidence_text(ev)}</paragraph>")
            ev_index.append((i, j))
    rel_probs_flat = first_token_probs(model, tok, ev_prompts, rel_ids)
    rel_scores = {(i, j): dict_scores[1] / max(dict_scores[0] + dict_scores[1], 1e-12)
                  for (i, j), dict_scores in zip(ev_index, rel_probs_flat)}
    print(f"Step C1 done {time.time()-t0:.0f}s  ({len(ev_prompts)} evidences)", flush=True)

    # ---- Step C2：逐题最优证据全文生成 ----
    t0 = time.time()
    best_doc = {}
    for (i, j) in ev_index:
        if i not in best_doc or rel_scores[(i, j)] > rel_scores[(i, best_doc[i])]:
            best_doc[i] = j
    best_prompts, best_ids = [], []
    for i in range(len(records)):
        j = best_doc[i]
        ev = records[i]["context"][j]
        best_prompts.append(f"{prompts[i]}[Retrieval]<paragraph>{evidence_text(ev)}</paragraph>")
        best_ids.append(i)
    texts_ret = generate_greedy(model, tok, best_prompts)
    answers_ret = {best_ids[k]: postprocess(t) for k, t in enumerate(texts_ret)}
    print(f"Step C2 done {time.time()-t0:.0f}s", flush=True)

    # ---- Post-hoc：各阈值组装并打分 ----
    def assemble(decide_fn, label):
        rows = []
        for i, rec in enumerate(records):
            retrieve = bool(decide_fn(i))
            pred = answers_ret[i] if retrieve else answers_nr[i]
            if pred[:1] in {"#", ":"}:
                pred = pred[1:]
            rows.append({"question_id": rec.get("question_id"), "question": rec.get("question"),
                         "ground_truth": rec.get("ground_truth"), "model_prediction": pred,
                         "do_retrieval": int(retrieve), "q_token_num": 0, "context_token_num": 0})
        score_records(rows)
        n = len(rows)
        rr = sum(r["do_retrieval"] for r in rows) / n * 100
        match = sum(r["match_score"] for r in rows) / n * 100
        em = sum(r["em_score"] for r in rows) / n * 100
        f1 = sum(r["f1_score"] for r in rows) / n * 100
        print(f"{label}: rho={rr:.1f}%  match={match:.1f}%  em={em:.1f}%  f1={f1:.1f}%", flush=True)
        return {"label": label, "retrieval_rate": round(rr, 1), "match": round(match, 1),
                "em": round(em, 1), "f1": round(f1, 1), "n": n}

    sweep = []
    for tau in TAUS:
        sweep.append(assemble(lambda i, t=tau: p_ret[i] / max(p_ret[i] + p_noret[i], 1e-12) > t,
                              f"fixed_prob_tau_{tau}"))
    # 官方 quirk 复现（原始 logprob 比值 > 0.5 ⟺ lp_ret < lp_noret）
    sweep.append(assemble(lambda i: lp_ret[i] / (lp_ret[i] + lp_noret[i]) > 0.5,
                          "official_quirk_tau_0.5"))
    # 参照：恒不检索 / 恒检索
    sweep.append(assemble(lambda i: False, "no_retrieval_ref"))
    sweep.append(assemble(lambda i: True, "always_retrieval_ref"))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({"model": MODEL, "n": len(records),
                                    "doc_top_n": DOC_TOP_N, "max_new_tokens": MAX_NEW,
                                    "seed": SEED, "sweep": sweep},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    with OUT_PRED.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(records):
            f.write(json.dumps({"question_id": rec.get("question_id"),
                                "question": rec.get("question"),
                                "ground_truth": rec.get("ground_truth"),
                                "p_retrieval": float(p_ret[i]),
                                "answer_nr": answers_nr[i], "answer_ret": answers_ret[i],
                                "best_doc": best_doc[i]},
                               ensure_ascii=False) + "\n")
    print("saved", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
