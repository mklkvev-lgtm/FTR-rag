"""Summarize local Qwen-to-Llama entropy transfer and Llama gate ablations."""
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

from retest_local_g2 import OUT, SEED, TAU, StratifiedKFold, fit_stage1, load_domain, roc_auc_score, scorer


def evaluate(domain, target):
    batches = []
    for path in sorted(target.glob("*.npz")):
        with np.load(path) as shard:
            keys = ("question_id", "first_generated_l20", "entropy", "correct", "first_generated_l20_valid")
            batches.append([shard[k] for k in keys])
    ids, hidden, entropy, correct, valid = [np.concatenate(parts) for parts in zip(*batches, strict=True)]
    qwen_ids, _, qwen_entropy, qwen_wrong, _ = load_domain(domain)
    assert np.array_equal(ids[correct >= 0], qwen_ids)
    keep = (correct >= 0) & valid
    hidden, entropy, wrong = hidden[keep].astype(np.float32), entropy[keep], 1 - correct[keep]
    qwen = LogisticRegression().fit(qwen_entropy[:, None], qwen_wrong)
    transferred = qwen.predict_proba(entropy[:, None])[:, 1]
    predictions = {key: np.zeros(len(wrong)) for key in ("hidden", "entropy", "ungated", "g2")}
    for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(hidden, wrong):
        scale, probe = fit_stage1(hidden[train], wrong[train])
        predictions["hidden"][test] = probe.predict_proba(scale.transform(hidden[test]))[:, 1]
        entropy_probe = LogisticRegression().fit(entropy[train, None], wrong[train])
        predictions["entropy"][test] = entropy_probe.predict_proba(entropy[test, None])[:, 1]
        predictions["g2"][test], predictions["ungated"][test] = scorer(hidden, entropy, wrong, train, test)(TAU)
    return dict(questions=len(ids), scored=len(wrong), generated_l20_unavailable=int((~valid).sum()),
                llama_direct_accuracy=float((1-wrong).mean()),
                llama_auroc={key: roc_auc_score(wrong, value) for key, value in predictions.items()},
                qwen_entropy_zero_shot_auroc=roc_auc_score(wrong, transferred))


def main():
    root = OUT / "llama_transfer"
    target_path = root / "evaluation.json"
    report = json.loads(target_path.read_bytes()) if target_path.exists() else {}
    requested = set(sys.argv[1:])
    for target in sorted(root.iterdir()):
        if target.is_dir() and (not requested or target.name in requested):
            report[target.name] = evaluate(target.name, target)
    temporary = target_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(target_path)
    print(report)


if __name__ == "__main__":
    main()
