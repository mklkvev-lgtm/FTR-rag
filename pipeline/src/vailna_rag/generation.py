"""NF4 generation and checkpointed answering of reranked JSONL records."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import string
import time

from .client import LlamaClient


class NF4Generator:
    def __init__(self, model_path, chat_template=False, max_input_tokens=4096, *, supplement_knowledge=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError("NF4 generation requires a CUDA GPU in this configuration")
        self.torch = torch
        self.chat_template = chat_template
        self.max_input_tokens = max_input_tokens
        self.supplement_knowledge = supplement_knowledge
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, device_map={"": "cuda:0"},
            dtype=torch.bfloat16, attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        ).eval()

    def answer(self, question, contexts, max_tokens=64):
        if contexts:
            evidence = "\n\n".join(f"[{i}] {row.get('title', '')}\n{row['text']}"
                                     for i, row in enumerate(contexts, 1))
            instruction = "Please use the provided context to answer the question. Only include the answer in your response and try to be concise."
            if self.supplement_knowledge:
                instruction = (
                    "Use the provided context as your primary evidence. If the context is insufficient, "
                    "supplement it with your own knowledge. When the context clearly supports an answer, "
                    "prefer that evidence. Only include the answer in your response and try to be concise."
                )
            prompt = f"{instruction}\n\nContext: {evidence}\n\nQuestion: {question}\nAnswer:"
        else:
            prompt = "Please use your own knowledge to answer the questions. Only include the answer in your response and try to be concise.\n\nQuestion: " + question + "\nAnswer:"
        if self.chat_template:
            prompt = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                       tokenize=False, add_generation_prompt=True)
        # Truncate evidence from the left so the trailing question is preserved.
        self.tokenizer.truncation_side = "left"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                                max_length=self.max_input_tokens).to("cuda:0")
        full_length = len(self.tokenizer.encode(prompt, add_special_tokens=True))
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id, use_cache=True)
        prompt_length = inputs["input_ids"].shape[1]
        self.last_metadata = {"n_prompt_tok": prompt_length, "n_ans_tok": int(output.shape[1] - prompt_length),
                              "input_truncated": full_length > prompt_length,
                              "original_prompt_tokens": full_length}
        return self.tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip()


def normalized(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def correctness(prediction, answers, yes_no=False):
    prediction = normalized(prediction)
    for answer in answers:
        answer = normalized(str(answer))
        if not answer:
            continue
        if yes_no and answer in ("yes", "no"):
            if re.search(r"\b" + answer + r"\b", prediction):
                return 1
        elif answer in prediction:
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSONL question_id, question, contexts[{title,text}], optional answers[]")
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("nf4", "llama-cpp"), default="nf4")
    parser.add_argument("--mode", choices=("rag", "direct"), default="rag")
    parser.add_argument("--model", default=r"D:\python_project\modules\models\generation\transformers\Qwen2.5-7B-Instruct")
    parser.add_argument("--generation-url", default="http://127.0.0.1:8080")
    parser.add_argument("--p95", type=int, required=True, help="Per-document P95 character cap")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--chat-template", action="store_true")
    parser.add_argument("--supplement-knowledge", action="store_true",
                        help="Allow the NF4 RAG model to supplement insufficient evidence with its own knowledge")
    args = parser.parse_args()
    if args.supplement_knowledge and (args.backend != "nf4" or args.mode != "rag"):
        parser.error("--supplement-knowledge requires NF4 RAG generation")
    if min(args.p95, args.top_n, args.max_tokens, args.max_input_tokens) < 1:
        parser.error("Length and count arguments must be positive")
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    if not args.supplement_knowledge:
        config.pop("supplement_knowledge")
    config.pop("output")
    hasher = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(8388608), b""):
            hasher.update(block)
    config["input_sha256"] = hasher.hexdigest()
    fingerprint = json.dumps(config, sort_keys=True)
    db = sqlite3.connect(str(output) + ".sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS configuration (value TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS results (question_id TEXT PRIMARY KEY, value TEXT)")
    old = db.execute("SELECT value FROM configuration").fetchone()
    if old and old[0] != fingerprint:
        db.close()
        raise ValueError("Output checkpoint configuration differs; choose a new output")
    if not old:
        db.execute("INSERT INTO configuration VALUES (?)", (fingerprint,))
        db.commit()
    generator = None
    seen = set()
    try:
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                identity = str(row["question_id"])
                if identity in seen:
                    raise ValueError(f"Duplicate question_id {identity}")
                seen.add(identity)
                if db.execute("SELECT 1 FROM results WHERE question_id=?", (identity,)).fetchone():
                    continue
                contexts = row.get("contexts", [])[:args.top_n] if args.mode == "rag" else []
                if args.mode == "rag" and not contexts:
                    raise ValueError(f"Missing reranked contexts for {identity}")
                contexts = [dict(c, text=c["text"][:args.p95]) for c in contexts]
                if generator is None:
                    if args.backend == "nf4":
                        generator = NF4Generator(args.model, args.chat_template, args.max_input_tokens,
                                                 supplement_knowledge=args.supplement_knowledge)
                    else:
                        generator = LlamaClient(args.generation_url)
                start = time.time()
                prediction = generator.answer(row["question"], contexts, args.max_tokens)
                result = {"question_id": identity, "question": row["question"], "prediction": prediction,
                          "contexts": contexts, "backend": args.backend, "mode": args.mode,
                          "seconds": time.time() - start}
                if hasattr(generator, "last_metadata"):
                    result.update(generator.last_metadata)
                if "answers" in row:
                    result["answers"] = row["answers"]
                    result["correct"] = correctness(prediction, row["answers"], row.get("yes_no", False))
                db.execute("INSERT INTO results VALUES (?, ?)", (identity, json.dumps(result, ensure_ascii=False)))
                db.commit()
                print(f"completed={len(seen)} question_id={identity}", flush=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for (raw,) in db.execute("SELECT value FROM results ORDER BY rowid"):
                stream.write(raw + "\n")
        temporary.replace(output)
        summary = {"questions": len(seen), "configuration": config}
        scored = [json.loads(raw)["correct"] for (raw,) in db.execute("SELECT value FROM results") if "correct" in json.loads(raw)]
        if scored:
            summary["accuracy"] = sum(scored) / len(scored)
            summary["scored_questions"] = len(scored)
        Path(str(output) + ".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        db.close()


if __name__ == "__main__":
    main()
