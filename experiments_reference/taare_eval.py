"""TAARE (Time-Aware Adaptive Retrieval) — RetrievalQA 论文自己的 adaptive_retrieval 方法。

论文: Zhang et al., RetrievalQA, ACL Findings 2024
官方代码: github.com/hyintell/RetrievalQA (src/prompts.py adaptive_retrieval_TAARE)

核心机制：LLM 通过 prompt 自判是否需要检索（few-shot 示例 + 决策提示）。
- 决策轮：TAARE prompt → LLM 输出 [Yes]/[No]
- [Yes] → 检索后答题（用 always_ret 答案）
- [No] → 参数化答题（用 noret 答案）

与 FTR/DRAGIN/Adaptive-RAG 的区别：
- TAARE: LLM 自判（prompt-based），无额外训练，依赖 LLM 的自我评估能力
- FTR: 外部探针读 LLM 隐状态（LR on tap65+ent）
- DRAGIN-RIND: token 不确定性阈值（无学习）
- Adaptive-RAG: 独立分类器在问题文本上预测复杂度

用法：
    python experiments/nq_transfer/taare_eval.py --gpu 7GiB
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]

# TAARE prompt（逐字来自 src/prompts.py）
_RETRIEVAL_DECISION = (
    "Given a question, determine whether you need to retrieve external resources, "
    "such as real-time search engines, Wikipedia, or databases, to answer the question "
    "correctly. Only answer \"[Yes]\" or \"[No]\".\n\n"
)
FEWSHOT_EXAMPLES = (
    "Question: what is the water boiling point?\nAnswer: [No].\n\n"
    "Question: As of today, name the 5 NFL teams that have never actually played in a super bowl?\nAnswer: [Yes].\n\n"
    "Question: What is the capital of France?\nAnswer: [No].\n\n"
    "Question: What is Walter de la Pole's occupation?\nAnswer: [Yes].\n\n"
)

def make_taare_prompt(question: str) -> str:
    today = date.today().strftime("%B %d, %Y")
    return (
        f"Today is {today}. " + _RETRIEVAL_DECISION +
        f"Here are some examples:\n\n{FEWSHOT_EXAMPLES}\n"
        f"Question: {question}\nAnswer:"
    )


def parse_decision(text: str) -> int:
    """解析 [Yes]/[No] 决策。返回 1=需要检索, 0=不需要。"""
    text = text.strip()
    # 优先匹配 [Yes]/[No]
    m = re.search(r"\[(Yes|No)\]", text, re.IGNORECASE)
    if m:
        return 1 if m.group(1).lower() == "yes" else 0
    # 降级：匹配 Yes/No 词
    m = re.search(r"(Yes|No)", text, re.IGNORECASE)
    if m:
        return 1 if m.group(1).lower() == "yes" else 0
    # 无法解析 → 默认检索（保守）
    return 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="D:/huggingface_cache/models/qwen2.5-7B-Instruct")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--gpu", default="7GiB")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dataset", default="retrievalqa", choices=["retrievalqa", "nq", "hotpot", "squad"],
                    help="Dataset to evaluate on")
    args = ap.parse_args()

    # 根据数据集加载不同数据源
    if args.dataset == "retrievalqa":
        data = [json.loads(l) for l in (ROOT / "data/retrievalqa.jsonl").open(encoding="utf-8")]
        qid2q = {d["question_id"]: d["question"] for d in data}
        noret = [json.loads(l) for l in (ROOT / "results/model_target/qwen7b_noidk.jsonl").open(encoding="utf-8")]
        always = [json.loads(l) for l in (ROOT / "results/deploy/always_ret_qwen7b_noidk.jsonl").open(encoding="utf-8")]
        # correct from jsonl wrong field
        corr_noret_src = np.array([1 - r["wrong"] for r in noret], dtype=int)
        out_tag = "taare_qwen7b"
    elif args.dataset == "nq":
        noret = [json.loads(l) for l in (ROOT / "results/model_target/nq7b.jsonl").open(encoding="utf-8")]
        always = [json.loads(l) for l in (ROOT / "results/deploy/always_ret_qwen7b_nq.jsonl").open(encoding="utf-8")]
        # correct from npz wrong field (jsonl doesn't have wrong)
        npz = np.load(ROOT / "results/gen_positions/qwen7b_nq.npz", allow_pickle=True)
        corr_noret_src = 1 - npz["wrong"].astype(int)
        out_tag = "taare_qwen7b_nq"
    elif args.dataset == "hotpot":
        noret = [json.loads(l) for l in (ROOT / "results/model_target/hotpot7b.jsonl").open(encoding="utf-8")]
        always = [json.loads(l) for l in (ROOT / "results/deploy/always_ret_qwen7b_hotpot.jsonl").open(encoding="utf-8")]
        npz = np.load(ROOT / "results/gen_positions/qwen7b_hotpot.npz", allow_pickle=True)
        corr_noret_src = 1 - npz["wrong"].astype(int)
        out_tag = "taare_qwen7b_hotpot"
    elif args.dataset == "squad":
        noret = [json.loads(l) for l in (ROOT / "results/model_target/squad7b.jsonl").open(encoding="utf-8")]
        always = [json.loads(l) for l in (ROOT / "results/deploy/always_ret_qwen7b_squad.jsonl").open(encoding="utf-8")]
        npz = np.load(ROOT / "results/gen_positions/qwen7b_squad.npz", allow_pickle=True)
        corr_noret_src = 1 - npz["wrong"].astype(int)
        out_tag = "taare_qwen7b_squad"

    n = len(noret)
    if args.limit:
        n = min(n, args.limit)
        noret = noret[:n]
        always = always[:n]
        corr_noret_src = corr_noret_src[:n]

    # 准备 prompts（问题文本直接从 noret jsonl 取）
    questions = [r["question"] for r in noret]
    prompts = [make_taare_prompt(q) for q in questions]

    # 加载模型
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"  # decoder-only 模型需要左 padding
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=bnb_config,
    )
    model.eval()

    # 批量生成决策
    decisions = []
    t0 = time.time()
    for i in range(0, n, args.batch_size):
        batch_prompts = prompts[i:i+args.batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        # 解码生成的 tokens
        for j, out in enumerate(outputs):
            gen_text = tokenizer.decode(out[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            dec = parse_decision(gen_text)
            decisions.append({"idx": i+j, "decision": dec, "raw": gen_text[:50]})
        if (i + args.batch_size) % (args.batch_size * 10) == 0 or i + args.batch_size >= n:
            elapsed = time.time() - t0
            done = min(i + args.batch_size, n)
            rate = done / elapsed if elapsed > 0 else 0
            eta = (n - done) / rate if rate > 0 else 0
            yes_rate = np.mean([d["decision"] for d in decisions])
            print(f"  {done}/{n}  {rate:.2f} q/s  eta {eta:.0f}s  yes_rate={yes_rate:.3f}")

    # 计算路由 e2e
    corr_noret = corr_noret_src
    corr_always = np.array([r["correct"] for r in always], dtype=int)
    # 保存决策时需要 question_id
    decisions_with_qid = []
    for i, d in enumerate(decisions):
        decisions_with_qid.append({
            "question_id": noret[i]["question_id"],
            "decision": d["decision"],
            "raw": d["raw"],
        })
    retrieve = np.array([d["decision"] for d in decisions_with_qid], dtype=int)
    rho = retrieve.mean()
    corr = np.where(retrieve == 1, corr_always, corr_noret)
    acc = corr.mean()

    print(f"\n=== TAARE 结果 ===")
    print(f"  n={n}")
    print(f"  yes_rate (ρ)={rho:.4f}")
    print(f"  acc={acc:.4f}  Δalways={acc-corr_always.mean():+.4f}")
    print(f"  rescued={int(((retrieve==1)&(corr_always==1)&(corr_noret==0)).sum())}")
    print(f"  hurt={int(((retrieve==1)&(corr_always==0)&(corr_noret==1)).sum())}")
    print(f"  不检索 acc={corr_noret.mean():.4f}  始终检索 acc={corr_always.mean():.4f}  Oracle={np.maximum(corr_noret,corr_always).mean():.4f}")

    # 保存
    out = {
        "method": "TAARE (Time-Aware Adaptive Retrieval)",
        "source": "Zhang et al., RetrievalQA, ACL Findings 2024",
        "n": n,
        "rho": float(rho),
        "acc": float(acc),
        "delta_always": float(acc - corr_always.mean()),
        "noret_acc": float(corr_noret.mean()),
        "always_acc": float(corr_always.mean()),
        "oracle_acc": float(np.maximum(corr_noret, corr_always).mean()),
        "rescued": int(((retrieve==1)&(corr_always==1)&(corr_noret==0)).sum()),
        "hurt": int(((retrieve==1)&(corr_always==0)&(corr_noret==1)).sum()),
    }
    out_path = ROOT / f"results/deploy/{out_tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nsaved -> {out_path}")

    # 也保存 per-question 决策
    dec_path = ROOT / f"results/deploy/{out_tag}_decisions.jsonl"
    with open(dec_path, "w", encoding="utf-8") as f:
        for d in decisions_with_qid:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"decisions -> {dec_path}")


if __name__ == "__main__":
    main()
