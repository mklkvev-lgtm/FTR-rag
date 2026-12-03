"""Replay the released Qwen TA-ARE decisions against aligned local answers."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from retest_local_g2 import OUT, ROOT, load_domain


def indexed(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    index = {row["question_id"]: row for row in rows}
    assert len(index) == len(rows)
    return index


if __name__ == "__main__":
    upstream = indexed(ROOT / "source/RetrievalQA/data/retrievalqa.jsonl")
    decisions = indexed(next((ROOT / "source").glob("*/data/baselines/taare_qwen7b_decisions.jsonl")))
    questions = indexed(OUT / "retrievalqa_contexts.jsonl")
    ids, _, _, wrong, rag = load_domain("retrievalqa")
    assert len(set(ids)) == len(ids) and set(ids) == decisions.keys() == questions.keys()
    assert all(decisions[q]["decision"] in (0, 1) for q in ids)
    retrieve = np.array([bool(decisions[q]["decision"]) for q in ids])
    direct = 1 - wrong
    chosen = np.where(retrieve, rag, direct)
    wins, losses = int(sum(chosen > rag)), int(sum(chosen < rag))
    common = upstream.keys() & decisions.keys()
    report = dict(domain="FTR RetrievalQA", n=len(ids), upstream_records=len(upstream),
                  upstream_ids_in_common=len(common),
                  matching_question_text=sum(upstream[q]["question"].strip()==questions[q]["question"].strip() for q in common),
                  direct_correct=int(sum(direct)), rag_correct=int(sum(rag)),
                  taare_correct=int(sum(chosen)), retrieved=int(sum(retrieve)),
                  savings_pct=100*(1-retrieve.mean()), accuracy_pct=100*chosen.mean(),
                  wins_vs_rag=wins, losses_vs_rag=losses, delta_pp=100*(wins-losses)/len(ids),
                  mcnemar_p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.)
    output = json.dumps(report, indent=2)
    (OUT / "taare_local_replay.json").write_text(output, encoding="utf-8")
    print(output)
