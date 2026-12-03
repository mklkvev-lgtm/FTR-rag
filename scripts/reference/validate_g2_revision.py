"""Paired OOF inference and labeled risk calibration for the revised manuscript."""
import json
import sqlite3

import numpy as np
from scipy.stats import beta
from sklearn.model_selection import train_test_split

from retest_local_g2 import OUT, SEED, TAU, StratifiedKFold, deployed, load_domain, scorer, roc_auc_score, max_skip_at_pp
from ctrla_delong import delong_paired


def bootstrap_auc(scores, wrong, draws):
    order = np.argsort(scores, kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    positives = np.add.reduceat(draws[:, order] * wrong[order], cuts, axis=1)
    negatives = np.add.reduceat(draws[:, order] * (1 - wrong[order]), cuts, axis=1)
    return (positives * (negatives.cumsum(1) - .5 * negatives)).sum(1) / (
        positives.sum(1) * negatives.sum(1))


def calibrate(h, e, wrong, rag):
    train, remainder = train_test_split(np.arange(len(wrong)), test_size=.5, random_state=SEED)
    calibration, test = train_test_split(remainder, test_size=.5, random_state=SEED + 1)
    scores = scorer(h, e, wrong, train, np.r_[train, calibration, test])(TAU)[1]
    fit, cal, evaluation = np.split(scores, [len(train), len(train) + len(calibration)])
    grid = np.quantile(fit, [.05, .10, .20, .30, .40, .50])
    rescue = (wrong[calibration] == 1) & (rag[calibration] == 1)
    candidates = []
    for cutoff in grid:
        skip = cal < cutoff
        events = int((skip & rescue).sum())
        upper = beta.ppf(1 - .05 / len(grid), events + 1, len(cal) - events) if events < len(cal) else 1.
        candidates.append(dict(cutoff=float(cutoff), events=events, upper=float(upper), saved=int(skip.sum())))
    feasible = [x for x in candidates if x["upper"] <= .01]
    chosen = max(feasible, key=lambda x: x["saved"]) if feasible else None
    retrieve = evaluation >= chosen["cutoff"] if chosen else np.ones(len(test), dtype=bool)
    return dict(train=len(train), calibration=len(cal), test=len(test), candidates=candidates,
                chosen=chosen, result=deployed(retrieve, wrong[test], rag[test]))


def main():
    report = {}
    with sqlite3.connect((OUT.parent / "routing_uncertainty.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        for domain in ("retrievalqa", "nq", "squad", "hotpot", "triviaqa"):
            ids, h, e, wrong, rag = load_domain(domain)
            with np.load(OUT / f"{domain}_g2_retest.npz") as data:
                assert np.array_equal(ids, data["question_id"])
                gated, ungated = data["fixed_g2"], data["ungated"]
            hidden = np.zeros(len(ids))
            for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(h, wrong):
                # Stage-1 risk shares the exact fold, inputs, and training options used by G2.
                from retest_local_g2 import fit_stage1
                scale, model = fit_stage1(h[train], wrong[train])
                hidden[test] = model.predict_proba(scale.transform(h[test]))[:, 1]
            contrasts = {k: dict(delong_p=float(delong_paired(gated, v, wrong)[-1]))
                         for k, v in (("ungated", ungated), ("hidden", hidden))}
            rng = np.random.default_rng(SEED)
            boots = {k: [] for k in contrasts}
            for _ in range(40):
                draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=100)
                g = bootstrap_auc(gated, wrong, draws)
                for k, v in (("ungated", ungated), ("hidden", hidden)):
                    boots[k].append(g - bootstrap_auc(v, wrong, draws))
            for k, v in (("ungated", ungated), ("hidden", hidden)):
                delta, variance, _, _ = delong_paired(gated, v, wrong)
                contrasts[k].update(delta_pp=100 * delta,
                    delong_ci_pp=[100 * (delta + s * 1.959964 * np.sqrt(variance)) for s in (-1, 1)],
                    bootstrap_ci_pp=(100 * np.quantile(np.concatenate(boots[k]), [.025, .975])).tolist())
            seq = {q: json.loads(v) for q, v in db.execute("SELECT id,value FROM scores WHERE domain=?", (domain,))}
            sequence = {}
            for name in ("mean_entropy", "max_entropy"):
                values = np.array([seq[q][name] for q in ids])
                sequence[name] = dict(auroc=roc_auc_score(wrong, values), max_saving_at_1pp=max_skip_at_pp(values, wrong, rag))
            report[domain] = dict(contrasts=contrasts, sequence_entropy=sequence, labeled_calibration=calibrate(h, e, wrong, rag))
            print(domain, contrasts, report[domain]["labeled_calibration"]["result"], flush=True)
    all_tests = sorted([v for d in report.values() for v in d["contrasts"].values()], key=lambda v: v["delong_p"])
    adjusted = 0.
    for i, test in enumerate(all_tests):
        adjusted = min(1., max(adjusted, (len(all_tests)-i)*test["delong_p"]))
        test["holm_p"] = adjusted
    (OUT / "g2_revision_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
