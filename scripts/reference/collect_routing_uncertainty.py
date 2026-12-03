"""Collect direct-path token uncertainty and add fixed-budget comparisons."""
import json
import math
from pathlib import Path
import sqlite3
import sys

import numpy as np
from vailna_rag.generation import NF4Generator, correctness

root = Path(r"D:\python_project\python\vanilla_rag\vailna-rag\artification\paper-qwen")
repo = Path(__file__).resolve().parent / "source/mklkvev-lgtm-FTR-rag-2a874b6"
sys.path.insert(0, str(repo / "src"))
sys.path.append(str(repo.parent.parent / ".venv/Lib/site-packages"))
from run_twostage_table import alloc

inputs = json.loads((root / "inputs.json").read_bytes())
config = json.loads((root / "summary.json").read_bytes())["configuration"]
path = root / "routing_uncertainty.sqlite"
with sqlite3.connect(path) as db:
    db.execute("CREATE TABLE IF NOT EXISTS scores(domain TEXT,id TEXT,value TEXT,PRIMARY KEY(domain,id))")
    generator = None
    for domain, rows in inputs.items():
        pending = [q for q in rows if not db.execute("SELECT 1 FROM scores WHERE domain=? AND id=?", (domain,q["question_id"])).fetchone()]
        if pending and generator is None:
            generator = NF4Generator(config["model"], max_input_tokens=config["max_input"])
            generator.tokenizer.padding_side = "left"
            generator.tokenizer.truncation_side = "left"
            generator.tokenizer.pad_token = generator.tokenizer.eos_token
        for start in range(0,len(pending),16):
            batch = pending[start:start+16]
            tok, model, torch = generator.tokenizer, generator.model, generator.torch
            prompts = ["Please use your own knowledge to answer the questions. Only include the answer in your response and try to be concise.\n\nQuestion: " + q["question"] + "\nAnswer:" for q in batch]
            encoded = tok(prompts, padding=True, truncation=True, max_length=config["max_input"],return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                out = model.generate(**encoded, max_new_tokens=config["max_new"], do_sample=False,
                    pad_token_id=tok.eos_token_id,use_cache=True,output_logits=True,return_dict_in_generate=True)
                tokens = out.sequences[:,encoded.input_ids.shape[1]:].cpu().tolist()
                first = out.logits[0].float().topk(2,dim=-1).values
                margin = (first[:,0]-first[:,1]).cpu().tolist()
                ent = []
                for logits in out.logits:
                    lp = logits.float().log_softmax(dim=-1)
                    ent.append(-(lp.exp()*lp).sum(dim=-1))
                ent = torch.stack(ent,dim=1).cpu().numpy()
            eos = model.generation_config.eos_token_id
            stops = set(eos if isinstance(eos,list) else [eos])
            for i,q in enumerate(batch):
                length = next((j+1 for j,t in enumerate(tokens[i]) if t in stops),len(tokens[i]))
                prediction = tok.decode(tokens[i][:length],skip_special_tokens=True).strip()
                value = dict(prediction=prediction, margin=math.exp(-margin[i]),
                    mean_entropy=float(ent[i,:length].mean()), max_entropy=float(ent[i,:length].max()))
                db.execute("INSERT INTO scores VALUES (?,?,?)",(domain,q["question_id"],json.dumps(value)))
            db.commit()
            del out
            if start % 160 == 0 or start+len(batch)==len(pending):
                print(domain,start+len(batch),len(pending),flush=True)

    report_path = root / "routing_comparison.json"
    report = json.loads(report_path.read_bytes())
    margins = json.loads((repo / "data/paper_results/targ_margin_baseline.json").read_bytes())
    for domain, rows in inputs.items():
        summary=report[domain]
        archived=margins["source" if domain=="retrievalqa" else domain]["targ_margin"]
        summary["paper_margin"]=archived
        outcomes={(q["question_id"],q["mode"]):q for q in map(json.loads,(root/f"{domain}_answers.jsonl").open(encoding="utf8"))}
        ids=[q["question_id"] for q in rows if q["question_id"] not in summary["excluded"]]
        values={qid:json.loads(v) for qid,v in db.execute("SELECT id,value FROM scores WHERE domain=?",(domain,))}
        assert len(values)==len(rows)
        wrong=1-np.array([outcomes[q,"direct"]["correct"] for q in ids])
        rag=np.array([outcomes[q,"rag"]["correct"] for q in ids])
        summary["uncertainty_capture"]={"prediction_exact_matches":sum(values[q]["prediction"]==outcomes[q,"direct"]["prediction"] for q in ids),"scored":len(ids),
            "mode":"batch 16 direct generation, raw logits, through first EOS inclusive"}
        for name,key in [("TARG-style-margin","margin"),("MeanEnt","mean_entropy"),("MaxEnt","max_entropy")]:
            summary["current"][name]=alloc(np.array([values[q][key] for q in ids]),wrong,rag,summary["budget"])
        print(domain,{k:summary["current"][k]["acc"] for k in ("TARG-style-margin","MeanEnt","MaxEnt")},summary["uncertainty_capture"],flush=True)
    tmp=report_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2),encoding="utf8")
    tmp.replace(report_path)
