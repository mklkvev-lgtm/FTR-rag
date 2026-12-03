"""Generate Qwen TA-ARE decisions and compare each FTR ranking at equal cost."""
import json
from pathlib import Path
import runpy
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

root = Path(__file__).resolve().parent
ref = runpy.run_path(str(next((root/'source').glob('*/experiments_reference/taare_eval.py'))))
out = Path(r'D:/python_project/python/vanilla_rag/vailna-rag/artification/paper-qwen/aligned-qwen')
model_path = r'D:/python_project/modules/models/generation/transformers/Qwen2.5-7B-Instruct'
tok = AutoTokenizer.from_pretrained(model_path, padding_side='left')
model = AutoModelForCausalLM.from_pretrained(model_path, device_map={'':'cuda:0'}, dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)).eval()
for domain in ('triviaqa','hotpot','squad','nq'):
    z=np.load(out/f'{domain}_g2_retest.npz')
    ids=z['question_id'].tolist()
    with (out/f'{domain}_contexts.jsonl').open(encoding='utf8') as records:
        qs={q['question_id']:q['question'] for q in map(json.loads,records)}
    path=out/f'{domain}_taare_local_decisions.jsonl'
    saved={q['question_id']:q['decision'] for q in map(json.loads,path.read_text(encoding='utf8').splitlines())} if path.exists() else {}
    todo=[i for i in ids if i not in saved]
    with path.open('a',encoding='utf8') as stream:
        for start in range(0,len(todo),16):
            batch=todo[start:start+16]
            x=tok([ref['make_taare_prompt'](qs[i]) for i in batch],return_tensors='pt',padding=True,truncation=True,max_length=512).to(model.device)
            with torch.inference_mode():
                y=model.generate(**x,max_new_tokens=8,do_sample=False,pad_token_id=tok.pad_token_id)
            for i,s in zip(batch,tok.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True),strict=True):
                saved[i]=ref['parse_decision'](s)
                stream.write(json.dumps(dict(question_id=i,raw=s,decision=saved[i]))+'\n')
            stream.flush()
    assert len(ids)==len(set(ids))==len(saved)
    m=np.array([saved[i] for i in ids],bool)
    direct=1-z['wrong']; rag=z['rag']; chosen=np.where(m,rag,direct)
    report=dict(n=len(ids),retrieved=int(m.sum()),always=int(rag.sum()),direct=int(direct.sum()),taare=int(chosen.sum()))
    for key in ('ungated','fixed_g2'):
        mask=np.zeros(len(ids),bool);mask[np.argsort(-z[key],kind='stable')[:m.sum()]]=True
        chosen_ftr=np.where(mask,rag,direct)
        report[key]=dict(correct=int(chosen_ftr.sum()),wins=int(sum(chosen_ftr>chosen)),losses=int(sum(chosen_ftr<chosen)))
    (out/f'{domain}_taare_local_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(domain,report,flush=True)
