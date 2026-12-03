"""Refit FTR on locally generated features and validate frozen routing thresholds."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source/mklkvev-lgtm-FTR-rag-2a874b6/src"))
from run_twostage_table import SEED, TAU, fit_g2, fit_stage1, g2_scores, max_skip_at_pp

OUT = Path(r"D:\python_project\python\vanilla_rag\vailna-rag\artification\paper-qwen\aligned-qwen")
WIDTHS = (0.3, 0.5, TAU, 1.0, 1.5)


def load_domain(domain):
    with (OUT / f"{domain}_paired_contexts.jsonl").open(encoding="utf-8") as stream:
        contexts = {r["question_id"]: r["original_rag"]["correct"] for r in map(json.loads, stream)}
    batches = []
    for path in sorted((OUT / domain).glob("*.npz")):
        with np.load(path) as batch:
            assert batch["first_generated_l18_valid"].all()
            batches.append(tuple(batch[k] for k in ("question_id", "first_generated_l18", "entropy", "correct")))
    ids, hidden, entropy, correct = (np.concatenate(parts) for parts in zip(*batches, strict=True))
    assert len(ids) == len(contexts) and set(ids) == set(contexts)
    keep = correct >= 0
    return ids[keep], hidden[keep].astype(np.float32), entropy[keep], 1 - correct[keep], np.array(
        [contexts[q] for q in ids[keep]], dtype=int)


def scorer(h, e, y, train, evaluation):
    scaler, probe = fit_stage1(h[train], y[train])
    p = probe.predict_proba(scaler.transform(h[train]))[:, 1]
    fitted = fit_g2(p, e[train], y[train])
    p_eval = probe.predict_proba(scaler.transform(h[evaluation]))[:, 1]

    def scores(width):
        return g2_scores(p_eval, e[evaluation], dict(fitted, tau=width))

    return scores


def threshold(scores, wrong, rag):
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.r_[0, np.flatnonzero(ordered[:-1] != ordered[1:]) + 1, len(scores)]
    gain = np.r_[0, np.cumsum((rag - (1 - wrong))[order])]
    feasible = (rag.sum() - (1 - wrong).sum() - gain[ends]) * 100 <= len(scores)
    k = ends[np.flatnonzero(feasible)[0]]
    return float(ordered[k - 1]) if k else None


def deployed(mask, wrong, rag):
    correct = int(np.where(mask, rag, 1 - wrong).sum())
    loss = 100 * (int(rag.sum()) - correct) / len(rag)
    return dict(n=len(rag), retrieved=int(mask.sum()), correct=correct,
                accuracy=correct / len(rag), saving=float((~mask).mean()),
                loss_pp=loss, meets_1pp=loss <= 1)


def evaluate(domain):
    ids, h, e, wrong, rag = load_domain(domain)
    variants = ("ungated", "fixed_g2", "tuned_g2")
    oof = {name: np.zeros(len(ids)) for name in variants}
    matched = {name: np.zeros(len(ids)) for name in ("ungated", "fixed_g2")}
    frozen = {name: np.zeros(len(ids), dtype=bool) for name in variants}
    folds = []
    for number, (train, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(h, wrong)):
        oof["fixed_g2"][test], oof["ungated"][test] = scorer(h, e, wrong, train, test)(TAU)
        fit, val = train_test_split(train, test_size=.25, random_state=SEED + number, stratify=wrong[train])
        score = scorer(h, e, wrong, fit, np.r_[val, test])
        candidates = {width: score(width)[0] for width in WIDTHS}
        # Pick width for discrimination, then choose the accuracy-constrained threshold on validation only.
        auc = {width: roc_auc_score(wrong[val], s[:len(val)]) for width, s in candidates.items()}
        width = max(WIDTHS, key=lambda w: (auc[w], -abs(w - TAU)))
        fixed, linear = score(TAU)
        scores = dict(ungated=linear, fixed_g2=fixed, tuned_g2=candidates[width])
        for name in matched:
            matched[name][test] = scores[name][len(val):]
        oof["tuned_g2"][test] = scores["tuned_g2"][len(val):]
        info = dict(fold=number + 1, fit=len(fit), validation=len(val), tau=width, validation_auc=auc)
        for name, values in scores.items():
            cutoff = threshold(values[:len(val)], wrong[val], rag[val])
            mask = values[len(val):] >= cutoff if cutoff is not None else np.zeros(len(test), dtype=bool)
            frozen[name][test] = mask
            info[name] = dict(threshold=cutoff, **deployed(mask, wrong[test], rag[test]))
        folds.append(info)
    report = dict(n=len(ids), direct_accuracy=float((1 - wrong).mean()), always_accuracy=float(rag.mean()),
        oof={name: dict(auroc=roc_auc_score(wrong, s), max_saving_at_1pp=max_skip_at_pp(s, wrong, rag))
             for name, s in oof.items()},
        matched_fit_oof={name: dict(auroc=roc_auc_score(wrong, s), max_saving_at_1pp=max_skip_at_pp(s, wrong, rag))
                         for name, s in dict(matched, tuned_g2=oof["tuned_g2"]).items()},
        frozen={name: deployed(mask, wrong, rag) for name, mask in frozen.items()}, folds=folds)
    np.savez(OUT / f"{domain}_g2_retest.npz", question_id=ids, wrong=wrong, rag=rag, **oof,
             **{f"matched_{name}": s for name, s in matched.items()},
             **{f"frozen_{name}": mask for name, mask in frozen.items()})
    return report


def main():
    report = dict(seed=SEED, tau_grid=WIDTHS, domains={})
    target = OUT / "local_g2_retest.json"
    for domain in ("retrievalqa", "nq", "squad", "hotpot", "triviaqa"):
        result = evaluate(domain)
        report["domains"][domain] = result
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(target)
        print(domain, result["oof"], result["frozen"], flush=True)


if __name__ == "__main__":
    main()
