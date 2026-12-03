"""Capture aligned Qwen direct answers and trace their retrieved evidence."""
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from vailna_rag.generation import NF4Generator, correctness

ROOT = Path(r"D:\python_project\python\vanilla_rag\vailna-rag\artification")
BASE = ROOT / "paper-qwen"
OUT = BASE / "aligned-qwen"
BATCH = 16
LAYER = 18
DATA = Path(__file__).resolve().parent / "source/mklkvev-lgtm-FTR-rag-2a874b6/data"


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def audit_contexts(inputs):
    stats = {}
    for domain, questions in inputs.items():
        if domain == "retrievalqa":
            source = rows(ROOT / "p95-recall/retrievalqa/official_contexts.jsonl")
            references = {q["question_id"]: q["contexts"][:5] for q in source}
            origin = "official RetrievalQA contexts, original order"
        else:
            source = rows(ROOT / f"p95-recall/{domain}/per_question.jsonl")
            references = {q["question_id"]: q["reranked_ids"][:5] for q in source}
            origin = "local FP16 reranked chunks; paper's original chunks unavailable"
        path = OUT / f"{domain}_contexts.jsonl"
        verified = 0
        extra = []
        with path.open("w", encoding="utf-8") as stream:
            for q in questions:
                qid = q["question_id"]
                contexts = q["contexts"][:5]
                assert len(contexts) == 5
                reference = references.get(qid)
                actual = contexts if domain == "retrievalqa" else [c["vector_id"] for c in contexts]
                if reference is None:
                    extra.append(qid)
                else:
                    assert reference == actual, qid
                    verified += 1
                stream.write(json.dumps(dict(question_id=qid,question=q["question"],contexts=contexts,
                    artifact_match=reference is not None, origin=origin),ensure_ascii=False)+"\n")
        if domain != "squad":
            assert not extra
        else:
            assert len(extra)==8
        stats[domain] = dict(questions=len(questions),verified=verified, supplementary_squad_ids=extra,origin=origin)
    save(OUT/"context_audit.json",stats)


def capture(generator, batch, config, *, retrieved=False, layer=LAYER):
    tok, model, torch = generator.tokenizer, generator.model, generator.torch
    if retrieved:
        instruction = "Please use the provided context to answer the question. Only include the answer in your response and try to be concise."
        evidence = ["\n\n".join(f"[{i}] {row.get('title', '')}\n{row['text']}"
                                for i, row in enumerate(q["contexts"][:5], 1)) for q in batch]
        prompts = [f"{instruction}\n\nContext: {text}\n\nQuestion: {q['question']}\nAnswer:"
                   for q, text in zip(batch, evidence, strict=True)]
    else:
        prompts = ["Please use your own knowledge to answer the questions. Only include the answer in your response and try to be concise.\n\nQuestion: " + q["question"] + "\nAnswer:" for q in batch]
    enc = tok(prompts,padding=True,truncation=True,max_length=config["max_input"],return_tensors="pt").to("cuda:0")
    hidden = []

    def tap(_, args):
        if len(hidden)<2:
            hidden.append(args[0][:,-1,:].detach().float().cpu().numpy())

    handle = model.model.layers[layer].register_forward_pre_hook(tap)
    try:
        with torch.inference_mode():
            out = model.generate(**enc,max_new_tokens=config["max_new"],do_sample=False,
                pad_token_id=tok.eos_token_id,use_cache=True,output_logits=True,return_dict_in_generate=True)
            first_logits = out.logits[0].float()
            lp = first_logits.log_softmax(dim=-1)
            entropy = -(lp.exp()*lp).sum(dim=-1).cpu().numpy()
            logits = first_logits.cpu().numpy().astype(np.float16)
            tokens = out.sequences[:,enc.input_ids.shape[1]:].cpu().numpy()
    finally:
        handle.remove()
    assert hidden and hidden[0].shape[0]==len(batch)
    stop = model.generation_config.eos_token_id
    stops = set(stop if isinstance(stop,list) else [stop])
    predictions, labels = [], []
    valid = np.array([t not in stops for t in tokens[:,0]]) & (len(hidden)==2)
    next_h = hidden[1] if len(hidden)==2 else np.full_like(hidden[0],np.nan)
    next_h[~valid] = np.nan
    for q, output in zip(batch,tokens,strict=True):
        end = next((i+1 for i,t in enumerate(output) if t in stops),len(output))
        prediction = tok.decode(output[:end],skip_special_tokens=True).strip()
        predictions.append(prediction)
        labels.append(correctness(prediction,q["answers"],q.get("yes_no",False)) if q["answers"] else -1)
    return dict(question_id=[q["question_id"] for q in batch],prediction=predictions,correct=labels,
                token_ids=tokens,first_logits=logits,entropy=entropy,prefill_l18=hidden[0].astype(np.float16),
                first_generated_l18=next_h.astype(np.float16),first_generated_l18_valid=valid)


def main():
    OUT.mkdir(exist_ok=True)
    raw = (BASE/"inputs.json").read_bytes()
    inputs = json.loads(raw)
    config = json.loads((BASE/"summary.json").read_bytes())["configuration"]
    provenance = dict(config, inputs_digest=hashlib.sha256(raw).hexdigest(),batch=BATCH,layer=LAYER,
        layer_convention="input to zero-based block 18, corresponding to hidden_states[18]",
        feature_source="same batched direct generation as prediction",logits_dtype="float16",
        entropy_dtype="float32",eos_first_generated_hidden="unavailable")
    path = OUT/"configuration.json"
    if path.exists() and json.loads(path.read_bytes())!=provenance:
        raise ValueError("Incompatible feature checkpoint")
    save(path,provenance)
    audit_contexts(inputs)
    generator = None
    summary = {}
    for domain, questions in inputs.items():
        directory = OUT/domain
        directory.mkdir(exist_ok=True)
        previous = {q["question_id"]:q for q in rows(BASE/f"{domain}_answers.jsonl") if q["mode"]=="direct"}
        assert len(previous)==len(questions)==len({q["question_id"] for q in questions})
        exact=valid=scored=right=0
        for start in range(0,len(questions),BATCH):
            batch = questions[start:start+BATCH]
            target = directory/f"{start:05d}.npz"
            if not target.exists():
                if generator is None:
                    generator=NF4Generator(config["model"],max_input_tokens=config["max_input"])
                    generator.tokenizer.padding_side="left"
                    generator.tokenizer.truncation_side="left"
                    generator.tokenizer.pad_token=generator.tokenizer.eos_token
                result=capture(generator,batch,config)
                tmp=target.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream,**result)
                tmp.replace(target)
            with np.load(target) as found:
                ids=found["question_id"]
                assert list(ids)==[q["question_id"] for q in batch]
                exact+=sum(p==previous[q]["prediction"] for q,p in zip(ids,found["prediction"],strict=True))
                valid+=int(found["first_generated_l18_valid"].sum())
                score=found["correct"]
                scored+=int((score>=0).sum())
                right+=int((score==1).sum())
            if start%160==0 or start+len(batch)==len(questions):
                print(domain,start+len(batch),len(questions),flush=True)
        summary[domain]=dict(questions=len(questions),previous_prediction_exact_match=exact,
            generated_l18_valid=valid,scored=scored,correct=right)
        save(OUT/"summary.json",summary)


if __name__=="__main__":
    main()
