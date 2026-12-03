"""DRAGIN RIND 完整三信号复现（ℋ × a_max × s）。

忠实实现 DRAGIN (Su et al., ACL 2024, arXiv:2403.10081) 公式 1/3/4/5：
  ℋ_i      = -Σ_v p_i(v) log p_i(v)            # token 输出分布熵（公式1）
  a_max(i) = max_{j>i} A_{j,i}                  # 后续 token 对当前 token 的最大注意力，最后一层（公式3）
  s_i      = 0 if t_i ∈ 停用词集 else 1         # 语义二元过滤（公式4）
  S_RIND(i)= ℋ_i · a_max(i) · s_i              # 综合分（公式5）
  触发：max_i S_RIND(i) > θ → 检索              # 公式5后的触发规则

与 dragin_rind_eval.py（仅首 token 熵阈值）的区别：补全 a_max（前向注意力）+ s_i（停用词）。
a_max 需要"后续 token"，故必须生成多个 token 后回算；为此写 step-by-step 生成循环，
output_attentions 仅取最后一层，在线更新 a_max，避免全层全步 attention 爆显存。

用法：
  python experiments/nq_transfer/dragin_rind_full.py \\
      --model D:/huggingface_cache/models/qwen2.5-7B-Instruct \\
      --tag qwen7b_noidk --arm results/model_target/qwen7b_noidk \\
      --limit 200          # 先小样本验证
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # RetrievalQA/
sys.path.insert(0, str(ROOT))

# no-idk 版答题模板（与 gen_positions.py --no-idk 一致：删掉"不知道就说不知道"句）
NO_IDK_PROMPT = (
    'Please use your own knowledge to answer the questions. Only include the '
    'answer in your response and try to be concise.\n\nQuestion: {question}\nAnswer:'
)

# NLTK stopwords(wordlist('english')) 的常用子集 —— DRAGIN 论文用 NLTK 停用词表
STOPWORDS = frozenset("""
i me my myself we our ours ourselves you your yours yourself yourselves he him his himself
she her hers herself it its itself they them their theirs themselves what which who whom this
that these those am is are was were be been being have has had having do does did doing a an
the and but if or because as until while of at by for with about against between into through
during before after above below to from up down in out on off over under again further then
once here there when where why how all any both each few more most other some such no nor not
only own same so than too very s t can will just don should now d ll m re ve y ain aren wasn
""".split())


# --------------------------------------------------------------------------- #
# 模型加载（复用 gen_positions.load_model 逻辑）
# --------------------------------------------------------------------------- #
def load_model(model_path: str, precision: str, gpu: str = "12GiB", cpu: str = "16GiB"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs: dict = {"trust_remote_code": True, "device_map": "auto",
                    "max_memory": {0: gpu, "cpu": cpu},
                    "attn_implementation": "eager"}  # SDPA 不支持 output_attentions
    if precision == "bf16":
        kwargs["torch_dtype"] = torch.bfloat16
    else:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    return model, tok


# --------------------------------------------------------------------------- #
# 生成 + RIND 三信号采集（step-by-step, 在线 a_max）
# --------------------------------------------------------------------------- #
def generate_rind_signals(model, tok, prompts, batch_size=8,
                          max_new_tokens=64, max_prompt_tokens=512):
    import torch

    tok.padding_side = "left"
    n = len(prompts)
    eos_id = tok.eos_token_id

    nl_cache: dict[int, bool] = {}
    sw_cache: dict[int, bool] = {}

    def is_newline(tid: int) -> bool:
        hit = nl_cache.get(tid)
        if hit is None:
            hit = ("\n" in tok.decode([tid])) or (tid == eos_id)
            nl_cache[tid] = hit
        return hit

    def is_stopword(tid: int) -> bool:
        hit = sw_cache.get(tid)
        if hit is None:
            txt = tok.decode([tid]).strip().lower()
            hit = (txt in STOPWORDS) or (len(txt) == 0) or (not any(c.isalnum() for c in txt))
            sw_cache[tid] = hit
        return hit

    amax_all = np.zeros((n, max_new_tokens), dtype=np.float32)
    ent_all = np.zeros((n, max_new_tokens), dtype=np.float32)
    s_all = np.zeros((n, max_new_tokens), dtype=np.float32)
    tok_all = np.zeros((n, max_new_tokens), dtype=np.int32)
    n_gen = np.zeros(n, dtype=np.int32)
    first_lines: list[str] = []

    t0 = time.time()

    for i in range(0, n, batch_size):
        batch = prompts[i: i + batch_size]
        bs = len(batch)
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_prompt_tokens)
        input_ids = enc["input_ids"].to(model.device)
        attn_mask = enc["attention_mask"].to(model.device)
        plen = input_ids.shape[1]

        # ---- prefill（不开 attention，只要 logits + KV cache）----
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask,
                        use_cache=True, output_attentions=False)
        past = out.past_key_values
        logits = out.logits[:, -1, :]                      # [bs, vocab]
        probs = torch.softmax(logits.float(), dim=-1)
        ent0 = -(probs * (probs + 1e-12).log()).sum(dim=-1)  # [bs]
        next_tok = logits.argmax(dim=-1)                    # [bs] greedy

        amax_arr = np.zeros((bs, max_new_tokens), dtype=np.float32)
        ent_arr = np.zeros((bs, max_new_tokens), dtype=np.float32)
        s_arr = np.zeros((bs, max_new_tokens), dtype=np.float32)
        tok_arr = np.zeros((bs, max_new_tokens), dtype=np.int32)
        done = np.zeros(bs, dtype=bool)

        # 记录 token 0
        for b in range(bs):
            ent_arr[b, 0] = ent0[b].item()
            tid = next_tok[b].item()
            tok_arr[b, 0] = tid
            s_arr[b, 0] = 0.0 if is_stopword(tid) else 1.0
            if is_newline(tid):
                done[b] = True
                n_gen[i + b] = 1

        # ---- 逐 token 生成，捕获最后一层 attention，在线更新 a_max ----
        for step in range(1, max_new_tokens):
            if done.all():
                break
            cur_ids = next_tok.unsqueeze(-1)               # [bs, 1]
            # 完整 attention_mask：prefill mask + 已生成 token（step 个全 1）
            # 否则 left padding 的 pad 位不会被 mask，attention 错误集中到 pad 位
            cur_full_mask = torch.cat([
                attn_mask,
                torch.ones(bs, step, dtype=attn_mask.dtype, device=model.device)
            ], dim=1)                                       # [bs, plen + step]
            with torch.no_grad():
                out = model(input_ids=cur_ids, attention_mask=cur_full_mask,
                            past_key_values=past, use_cache=True, output_attentions=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            attn = out.attentions[-1]                       # [bs, n_heads, 1, cur_len]

            probs = torch.softmax(logits.float(), dim=-1)
            ent_step = -(probs * (probs + 1e-12).log()).sum(dim=-1)
            next_tok = logits.argmax(dim=-1)

            # a_max(i) = max_{j>i} A_{j,i}：token step 对生成 token 0..step-1 的注意力
            cur_len = plen + step
            attn_head_mean = attn.mean(dim=1)               # [bs, 1, cur_len]  head 平均
            gen_attn = attn_head_mean[:, 0, plen: plen + step].float().cpu().numpy()  # [bs, step]
            amax_arr[:, :step] = np.maximum(amax_arr[:, :step], gen_attn)

            for b in range(bs):
                if done[b]:
                    continue
                ent_arr[b, step] = ent_step[b].item()
                tid = next_tok[b].item()
                tok_arr[b, step] = tid
                s_arr[b, step] = 0.0 if is_stopword(tid) else 1.0
                if is_newline(tid):
                    done[b] = True
                    n_gen[i + b] = step + 1

            del out, attn, logits
            torch.cuda.empty_cache()

        for b in range(bs):
            if n_gen[i + b] == 0:
                n_gen[i + b] = max_new_tokens
            ids = tok_arr[b, :n_gen[i + b]].tolist()
            first_lines.append(tok.decode(ids, skip_special_tokens=True).strip())

        amax_all[i: i + bs] = amax_arr
        ent_all[i: i + bs] = ent_arr
        s_all[i: i + bs] = s_arr
        tok_all[i: i + bs] = tok_arr

        del past
        torch.cuda.empty_cache()

        dn = min(i + bs, n)
        rate = dn / max(time.time() - t0, 1e-6)
        print(f"  {dn}/{n}  {rate:.2f} q/s  eta {(n - dn) / max(rate, 1e-6) / 60:.1f}min",
              flush=True)

    return amax_all, ent_all, s_all, tok_all, n_gen, first_lines


# --------------------------------------------------------------------------- #
# 评估：扫描 θ，对比 RIND-完整 / RIND-仅熵 / FTR
# --------------------------------------------------------------------------- #
def evaluate(amax_all, ent_all, s_all, n_gen, noret, always,
             ftr_acc=0.4510, ftr_rho=0.4186):
    from scipy.stats import binomtest
    n = len(noret)
    corr_noret = np.array([1 - r["wrong"] for r in noret], dtype=int)
    corr_always = np.array([r["correct"] for r in always], dtype=int)

    # padding mask
    mask = np.zeros_like(ent_all, dtype=bool)
    for i in range(n):
        mask[i, :n_gen[i]] = True

    # 三种触发分数
    S_full = ent_all * amax_all * s_all            # RIND 完整（公式5）
    S_full[~mask] = -1.0
    score_full = S_full.max(axis=1)                # max_i S_RIND(i)

    ent_pad = ent_all.copy()
    ent_pad[~mask] = -1.0
    score_ent_max = ent_pad.max(axis=1)            # 仅熵：生成中最大熵

    score_ent0 = ent_all[:, 0]                     # 仅熵：首 token（现有 dragin_rind_eval）

    always_acc = corr_always.mean()
    noret_acc = corr_noret.mean()
    oracle_acc = np.maximum(corr_noret, corr_always).mean()

    def scan(score, label):
        qs = np.unique(score)
        if len(qs) > 200:
            qs = np.percentile(score, np.linspace(0.5, 99.5, 200))
        rows = []
        for tau in qs:
            retrieve = (score > tau).astype(int)
            rho = retrieve.mean()
            corr = np.where(retrieve == 1, corr_always, corr_noret)
            acc = corr.mean()
            rescued = int(((retrieve == 1) & (corr_always == 1) & (corr_noret == 0)).sum())
            hurt = int(((retrieve == 1) & (corr_always == 0) & (corr_noret == 1)).sum())
            rows.append({"tau": float(tau), "rho": float(rho), "acc": float(acc),
                         "rescued": rescued, "hurt": hurt})
        best = max(rows, key=lambda r: r["acc"])
        matched = min(rows, key=lambda r: abs(r["rho"] - ftr_rho))
        return {"label": label, "best": best, "matched_rho_ftr": matched, "curve": rows}

    res_full = scan(score_full, "RIND-完整(ℋ·a_max·s)")
    res_emax = scan(score_ent_max, "RIND-仅熵(max)")
    res_e0 = scan(score_ent0, "RIND-仅熵(首token)")

    # AUROC（对 wrong 标签）
    from sklearn.metrics import roc_auc_score
    wrong = np.array([r["wrong"] for r in noret], dtype=int)
    def auc(s):
        try:
            return float(roc_auc_score(wrong, s))
        except Exception:
            return float("nan")
    auc_full = auc(score_full)
    auc_emax = auc(score_ent_max)
    auc_e0 = auc(score_ent0)

    # 打印
    print("\n" + "=" * 90)
    print(f"  RetrievalQA  n={n}  noret_acc={noret_acc:.4f}  always_acc={always_acc:.4f}  oracle={oracle_acc:.4f}")
    print("=" * 90)
    print(f"  {'方法':<26} {'AUROC':>7} {'最优acc':>8} {'ρ@最优':>8} {'Δalways':>9}  |  {'ρ≈FTR acc':>10} {'Δalways':>9}")
    print("  " + "-" * 86)
    for r, a in [(res_full, auc_full), (res_emax, auc_emax), (res_e0, auc_e0)]:
        b = r["best"]; m = r["matched_rho_ftr"]
        print(f"  {r['label']:<26} {a:>7.4f} {b['acc']:>8.4f} {b['rho']:>8.3f} "
              f"{b['acc']-always_acc:>+9.4f}  |  {m['acc']:>10.4f} {m['acc']-always_acc:>+9.4f}")
    print(f"  {'FTR(tap65+ent LR)':<26} {'--':>7} {ftr_acc:>8.4f} {ftr_rho:>8.3f} "
          f"{ftr_acc-always_acc:>+9.4f}  |  {ftr_acc:>10.4f} {ftr_acc-always_acc:>+9.4f}")
    print(f"  {'始终检索':<26} {'--':>7} {always_acc:>8.4f} {1.0:>8.3f} {0.0:>+9.4f}")
    print(f"  {'不检索':<26} {'--':>7} {noret_acc:>8.4f} {0.0:>8.3f} {noret_acc-always_acc:>+9.4f}")

    # McNemar: RIND完整最优 vs always
    b = res_full["best"]
    retrieve = (score_full > b["tau"]).astype(int)
    corr_rind = np.where(retrieve == 1, corr_always, corr_noret)
    ab = int(((corr_rind == 1) & (corr_always == 0)).sum())
    ba = int(((corr_rind == 0) & (corr_always == 1)).sum())
    p = min(binomtest(min(ab, ba), ab + ba, 0.5).pvalue * 2, 1.0) if ab + ba > 0 else 1.0
    print(f"\n  McNemar RIND完整(最优) vs always: ab={ab} ba={ba} Δ={(ab-ba)/n*100:+.1f}pp p={p:.4f}")

    # a_max 信号统计
    valid = mask
    print(f"\n  --- 三信号统计（仅有效 token）---")
    print(f"  ℋ   mean={ent_all[valid].mean():.3f}  std={ent_all[valid].std():.3f}")
    print(f"  a_max mean={amax_all[valid].mean():.4f}  std={amax_all[valid].std():.4f}  "
          f"(>0占比={ (amax_all[valid]>0).mean():.1%})")
    print(f"  s   非停用词占比={s_all[valid].mean():.1%}")
    # a_max 与 ℋ 的相关性
    if valid.sum() > 10:
        a = amax_all[valid]; e = ent_all[valid]
        print(f"  a_max-ℋ Pearson r={np.corrcoef(a, e)[0,1]:.3f}")

    return {
        "n": n, "noret_acc": float(noret_acc), "always_acc": float(always_acc),
        "oracle_acc": float(oracle_acc),
        "auc": {"full": auc_full, "ent_max": auc_emax, "ent0": auc_e0},
        "rind_full": res_full, "rind_ent_max": res_emax, "rind_ent0": res_e0,
        "ftr": {"acc": ftr_acc, "rho": ftr_rho},
        "signal_stats": {
            "ent_mean": float(ent_all[valid].mean()),
            "amax_mean": float(amax_all[valid].mean()),
            "amax_nonzero_frac": float((amax_all[valid] > 0).mean()),
            "s_nonstop_frac": float(s_all[valid].mean()),
            "amax_ent_corr": float(np.corrcoef(amax_all[valid], ent_all[valid])[0, 1]),
        },
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="DRAGIN RIND 完整三信号复现")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="如 qwen7b_noidk")
    ap.add_argument("--arm", required=True, help="noret jsonl 前缀")
    ap.add_argument("--always", default="", help="always jsonl 路径（默认 results/deploy/always_ret_<tag>.jsonl）")
    ap.add_argument("--precision", default="nf4", choices=["bf16", "nf4"])
    ap.add_argument("--output-dir", default="results/gen_positions")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gpu", default="12GiB")
    ap.add_argument("--cpu", default="16GiB")
    ap.add_argument("--eval-only", action="store_true", help="跳过生成，只评估已有 npz")
    args = ap.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    npz_path = outdir / f"{args.tag}_rind_full.npz"

    records = [json.loads(l) for l in open(f"{args.arm}.jsonl", encoding="utf-8")]
    if args.limit:
        records = records[: args.limit]
    n = len(records)
    print(f"loaded {n} records from {args.arm}.jsonl")

    always_path = args.always or str(ROOT / "results" / "deploy" / f"always_ret_{args.tag}.jsonl")
    always = [json.loads(l) for l in open(always_path, encoding="utf-8")][:n]
    assert len(always) == n, f"always {len(always)} != noret {n}"
    assert [r["question_id"] for r in records] == [r["question_id"] for r in always], "id 不对齐"

    if not args.eval_only:
        prompts = [NO_IDK_PROMPT.format_map({"question": r["question"]}) for r in records]
        print(f"loading model {args.model} ({args.precision}) ...", flush=True)
        model, tok = load_model(args.model, args.precision, gpu=args.gpu, cpu=args.cpu)
        print(f"model loaded. generating RIND signals (bs={args.batch_size}, max_new={args.max_new_tokens}) ...",
              flush=True)
        amax_all, ent_all, s_all, tok_all, n_gen, lines = generate_rind_signals(
            model, tok, prompts, batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens)
        np.savez_compressed(npz_path,
                            amax=amax_all, ent=ent_all, s=s_all, tok=tok_all, n_gen=n_gen)
        print(f"saved -> {npz_path}")
        # 释放模型
        del model, tok
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    else:
        z = np.load(npz_path, allow_pickle=True)
        amax_all = z["amax"]; ent_all = z["ent"]; s_all = z["s"]; n_gen = z["n_gen"]
        print(f"loaded {npz_path}")

    # 评估
    res = evaluate(amax_all, ent_all, s_all, n_gen, records, always)

    out_json = ROOT / "results" / "deploy" / f"dragin_rind_full_{args.tag}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"\nsaved -> {out_json}")


if __name__ == "__main__":
    main()
