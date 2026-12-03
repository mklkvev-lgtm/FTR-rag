"""Evaluate the HotpotQA post-retrieval probe and held-out fallback decisions."""
import json

import numpy as np
from sklearn.model_selection import train_test_split

from retest_local_g2 import OUT, SEED, TAU, StratifiedKFold, load_domain, roc_auc_score, scorer
from summarize_new_experiments import paired


def fallback_cutoff(score, rag_wrong, direct_wrong):
    order = np.argsort(-score, kind="stable")
    gains = np.r_[0, np.cumsum((rag_wrong - direct_wrong)[order])]
    sorted_score = score[order]
    endpoints = np.r_[0, np.flatnonzero(np.diff(sorted_score)) + 1, len(score)]
    count = endpoints[np.argmax(gains[endpoints])]
    return float(sorted_score[count - 1]) if count else None


def main():
    ids, direct_hidden, direct_entropy, direct_wrong, _ = load_domain("hotpot")
    batches = []
    capture_sizes = set()
    for path in sorted((OUT / "hotpot_post_retrieval").glob("*.npz")):
        with np.load(path) as shard:
            capture_sizes.add(int(shard["batch_size"]) if "batch_size" in shard else (16 if "token_ids" in shard else 4))
            batches.append(tuple(shard[k] for k in ("question_id", "first_generated_l18", "entropy",
                                                     "correct", "first_generated_l18_valid")))
    post_ids, hidden, entropy, correct, valid = (np.concatenate(part) for part in zip(*batches, strict=True))
    assert np.array_equal(post_ids, ids) and np.isin(correct, [0, 1]).all()
    if not valid.all():
        raise ValueError("First generated token hidden state unavailable for some questions")
    rag_wrong = 1 - correct
    hidden = hidden.astype(np.float32)
    direct_scores, post_scores = np.zeros(len(ids)), np.zeros(len(ids))
    chosen = np.zeros(len(ids), dtype=bool)
    fallback_grid = {rate: np.zeros(len(ids), dtype=bool) for rate in (.05, .10, .20)}
    folds = []
    for number, (train, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED)
                                           .split(hidden, direct_wrong)):
        direct_scores[test] = scorer(direct_hidden, direct_entropy, direct_wrong, train, test)(TAU)[0]
        post_scores[test] = scorer(hidden, entropy, rag_wrong, train, test)(TAU)[0]
        fit, val = train_test_split(train, test_size=.25, random_state=SEED + number, stratify=rag_wrong[train])
        score = scorer(hidden, entropy, rag_wrong, fit, np.r_[val, test])(TAU)[0]
        cutoff = fallback_cutoff(score[:len(val)], rag_wrong[val], direct_wrong[val])
        if cutoff is not None:
            chosen[test] = score[len(val):] >= cutoff
        for rate, selected in fallback_grid.items():
            grid_cutoff = np.quantile(score[:len(val)], 1 - rate, method="higher")
            selected[test] = score[len(val):] >= grid_cutoff
        folds.append(dict(fold=number + 1, threshold=cutoff, n=len(test), fallback=int(chosen[test].sum())))
    fallback = np.where(chosen, 1 - direct_wrong, correct)
    report = dict(n=len(ids), capture_batch_sizes=sorted(capture_sizes), direct_auroc=roc_auc_score(direct_wrong, direct_scores),
                  post_retrieval_auroc=roc_auc_score(rag_wrong, post_scores),
                  paired_rag_accuracy=float(correct.mean()),
                  fallback_accuracy=float(fallback.mean()), fallback_rate=float(chosen.mean()),
                  fallback_delta_pp=100 * float((fallback - correct).mean()),
                  paired_accuracy_test=paired(~chosen, direct_wrong, correct),
                  forced_validation_fallback_grid={rate: paired(~selected, direct_wrong, correct)
                                                   for rate, selected in fallback_grid.items()},
                  folds=folds)
    (OUT / "hotpot_post_retrieval_control.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(OUT / "hotpot_post_retrieval_control.npz", question_id=ids, direct_score=direct_scores,
             post_score=post_scores, direct_correct=1-direct_wrong, rag_correct=correct, fallback=chosen)
    print(report)


if __name__ == "__main__":
    main()
