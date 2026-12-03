"""Build manuscript results from local predictions and matched routing scores."""
import json

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from retest_local_g2 import (
    OUT, SEED, StratifiedKFold, deployed, fit_g2, fit_stage1, g2_scores,
    load_domain, max_skip_at_pp, roc_auc_score,
)
from ctrla_delong import delong_paired
from run_twostage_table import alloc, best_op_point


def read(path):
    with path.open(encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def baseline_features(domain, ids, wrong):
    margins, entropy = {}, {}
    for path in sorted((OUT / domain).glob("*.npz")):
        with np.load(path) as shard:
            top = np.partition(shard["first_logits"], -2, axis=1)[:, -2:].astype(np.float32)
            margins.update(zip(shard["question_id"], -np.ptp(top, axis=1), strict=True))
            entropy.update(zip(shard["question_id"], shard["entropy"], strict=True))
    questions = {x["question_id"]: x["question"] for x in read(OUT / f"{domain}_contexts.jsonl")}
    texts = np.array([questions[q] for q in ids])
    proxy = np.zeros(len(ids))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(texts, wrong):
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
        x = vectorizer.fit_transform(texts[train])
        model = LogisticRegression(class_weight="balanced").fit(x, wrong[train])
        proxy[test] = model.predict_proba(vectorizer.transform(texts[test]))[:, 1]
    return {"first_token_margin": np.array([margins[q] for q in ids]),
            "first_token_entropy": np.array([entropy[q] for q in ids]), "tfidf_question_proxy": proxy}


def paired(mask, wrong, rag):
    selected = np.where(mask, rag, 1 - wrong)
    wins = int(((selected == 1) & (rag == 0)).sum())
    losses = int(((selected == 0) & (rag == 1)).sum())
    n = len(rag)
    counts = np.random.default_rng(SEED).multinomial(n, [wins/n, losses/n, 1-(wins+losses)/n], size=10000)
    lower, upper = np.quantile((counts[:, 0] - counts[:, 1]) * 100/n, [.025, .975])
    return dict(**deployed(mask, wrong, rag), wins=wins, losses=losses, accuracy_delta_ci95_pp=[lower, upper],
                mcnemar_p=binomtest(wins, wins + losses, .5).pvalue if wins + losses else 1.0)


def budget_curve(scores, wrong, rag):
    rates = np.linspace(0, 1, 101)
    splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(scores, wrong))
    accuracy = []
    max_saving = []
    for _, test in splits:
        order = test[np.argsort(-scores[test], kind="stable")]
        gains = np.r_[0, np.cumsum((rag - (1 - wrong))[order])]
        k = np.rint(rates * len(test)).astype(int)
        accuracy.append(100 * ((1 - wrong[test]).sum() + gains[k] - rag[test].sum()) / len(test))
        max_saving.append(max_skip_at_pp(scores[test], wrong[test], rag[test]))
    return dict(retrieval_rates=rates.tolist(), mean_delta_pp=np.mean(accuracy, axis=0).tolist(),
                sd_delta_pp=np.std(accuracy, axis=0, ddof=1).tolist(), folds_max_saving=max_saving)


def main():
    target = OUT / "new_experiment_summary.json"
    fit_report = json.loads((OUT / "local_g2_retest.json").read_bytes())
    report = {"protocol": "Local Qwen NF4 features and same-run direct labels, matched top-5 RAG outputs",
              "domains": {}}
    _, source_h, source_e, source_wrong, _ = load_domain("retrievalqa")
    source_scaler, source_probe = fit_stage1(source_h, source_wrong)
    source_p = source_probe.predict_proba(source_scaler.transform(source_h))[:, 1]
    source_gate = fit_g2(source_p, source_e, source_wrong)
    for domain, fitted in fit_report["domains"].items():
        local_ids, hidden, entropy, direct_wrong, _ = load_domain(domain)
        with np.load(OUT / f"{domain}_g2_retest.npz") as data:
            ids, wrong, rag = (data[k] for k in ("question_id", "wrong", "rag"))
            assert np.array_equal(ids, local_ids) and np.array_equal(wrong, direct_wrong)
            baselines = baseline_features(domain, ids, wrong)
            scores = {**baselines, **{k: data[k] for k in ("ungated", "fixed_g2")}}
            frozen = {k: paired(data[f"frozen_{k}"], wrong, rag) for k in ("ungated", "fixed_g2", "tuned_g2")}
        hidden_only = np.zeros(len(ids))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(hidden, wrong):
            scaler, probe = fit_stage1(hidden[train], wrong[train])
            hidden_only[test] = probe.predict_proba(scaler.transform(hidden[test]))[:, 1]
        scores["hidden_only"] = hidden_only
        transfer = None
        if domain != "retrievalqa":
            target_p = source_probe.predict_proba(source_scaler.transform(hidden))[:, 1]
            gate, linear = g2_scores(target_p, entropy, source_gate)
            transfer = dict(ungated_auroc=roc_auc_score(wrong, linear), g2_auroc=roc_auc_score(wrong, gate))
        methods = {k: dict(auroc=roc_auc_score(wrong, s), max_saving_at_1pp=max_skip_at_pp(s, wrong, rag))
                   for k, s in scores.items()}
        contrasts = {}
        for name in ("ungated", "first_token_margin", "first_token_entropy", "tfidf_question_proxy"):
            delta, _, z, p = delong_paired(scores["fixed_g2"], scores[name], wrong)
            contrasts[name] = dict(g2_minus_baseline=delta, z=z, p=p)
        budget = int(wrong.sum())
        report["domains"][domain] = dict(n=len(ids), direct=fitted["direct_accuracy"],
            always=fitted["always_accuracy"], methods=methods, frozen=frozen,
            matched_fit_oof=fitted["matched_fit_oof"], zero_shot_from_retrievalqa=transfer,
            paired_delong_descriptive=contrasts,
            budget_curves={k: budget_curve(s, wrong, rag) for k, s in scores.items()},
            fixed_budget=dict(retrieval_count=budget, retrieval_rate=budget / len(ids),
                              metrics={k: alloc(s, wrong, rag, budget) for k, s in scores.items()}),
            retrospective_best_accuracy={k: best_op_point(s, wrong, rag) for k, s in scores.items()})
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(target)


if __name__ == "__main__":
    main()
