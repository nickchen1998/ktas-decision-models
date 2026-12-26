"""讀取模型輸出，算出第四章要用的所有數字，寫入 results/results.json。
執行：uv run --with-requirements protocol/requirements.txt python src/analyse.py
加上 --selftest 時改用假的模型輸出與打亂的專家級數，只檢查程式跑不跑得動，寫入 results/selftest.json。"""
import json, os, sys, warnings
import numpy as np
from data import load
from metrics import ci, level_first, list_hits, list_recall, news2, resample, strat_auc, strata, top_k
from questions import TWO, level_probs
from stats import B, SEED, average_precision, brier, high_risk_minimum, mean_shift, paired, review_curve, three_gates

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODELS = {"winnow": "winnow_e4b", "d1": "d1_3b"}
GEMMA = "gemma4_e4b-it-q8_0"
SELF = "--selftest" in sys.argv
WINNOW_T = 1.2574172017327816                       # Winnow 檔頭內建的溫度，執行時已經套用
RANDOM_LIMIT = 0.10                                 # 亂數級數從 5 換成 3，緊急機率平均上升的區間下限超過 10 個百分點，就算跟著無關的數字走
BAD = (2, 3, 6, 7)                                  # 住院、加護病房、死亡、從急診直接手術
ALL = range(10)


def fake_outputs(name, rows):
    """--selftest 用的假輸出，格式和真的相同。"""
    rng = np.random.default_rng(len(name))

    def a(kind="choice"):
        p = rng.dirichlet(np.ones(5))
        return {"type": kind, "probabilities": {str(i + (kind == "choice")): float(p[i]) for i in range(5)}}
    many = lambda n, orders: {f"{n}_{i}": a() for i in orders}
    out = {}
    for r in rows:
        o = {"base": many("main", ALL)}
        if r["nurse"] >= 4:
            o.update(pain=many("main", ALL), nurse=many("main", ALL), audit={"audit": {"type": "noul", "noul": float(rng.random())}},
                     worded={**{k: v for w in range(1, 5) for k, v in many(f"word{w}", TWO).items()}, "score_f": a("score"), "score_r": a("score")})
            o.update({k: many("main", TWO) for k in ("nurse3", "nurse5", "random3", "random5", "words", "perturbed")})
        out[r["id"]] = o
    return out


def outputs(name, rows):
    if SELF:
        return fake_outputs(name, rows)
    out = {}
    with open(os.path.join(H, "outputs", name + ".jsonl"), encoding="utf-8") as f:
        for o in map(json.loads, f):
            out.setdefault(o["id"], {})[o["batch"]] = o["answers"]
    return out


def gemma(rows):
    with open(os.path.join(H, "outputs", GEMMA + ".jsonl"), encoding="utf-8") as f:
        G = {o["id"]: o["levels"] for o in map(json.loads, f)}
    return np.array([np.mean(G[r["id"]], 0) for r in rows])


def probs(out, rows, batch, q="main", orders=ALL, power=1.0):
    """各種選項順序的平均，形狀是 (人數, 5)。power 是把每一次的機率取幾次方再換算成合計 100%，用來還原溫度。"""
    P = np.array([[level_probs(out[r["id"]][batch][f"{q}_{i}"]) for i in orders] for r in rows])
    if power != 1:
        P = np.clip(P, 1e-12, 1) ** power
        P /= P.sum(2, keepdims=True)
    return P.mean(1)


def score_probs(out, rows):
    return np.array([(np.array(level_probs(out[r["id"]]["worded"]["score_f"])) + np.array(level_probs(out[r["id"]]["worded"]["score_r"], True))) / 2 for r in rows])


def ranks(x):
    _, g, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[g]


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def logistic(rows, pos, level, hosp, pain, news):
    """四條線索的邏輯迴歸，10 折交叉驗證重複 20 輪。78 位漏掉的人大約只撐得起四條（Riley 等人，2020；AUROC 0.70 時每條約需 147 人）。
    AUROC 只在同一份測試資料裡比（不同份來自不同的公式，分數不能混著比），名單則用 20 輪的平均機率。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    warnings.filterwarnings("ignore", message="The least populated class")      # 地方急診第 5 級只有 2 位漏掉，分不到每一份
    X = np.column_stack([[r["age"] for r in rows], pain, news, ["ambulance" in r["arrival"] for r in rows]]).astype(float)
    y, layer, n = pos.astype(int), strata(hosp, level), len(rows)
    w = resample(layer, 2000, np.random.default_rng(SEED))
    total, A, Aw, turns = np.zeros(n), [], [], 2 if SELF else 20
    for t in range(turns):
        p, fold = np.zeros(n), np.zeros(n, int)
        for j, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED + t).split(X, layer * 2 + y)):
            mu, sd = X[tr].mean(0), X[tr].std(0)
            m = LogisticRegression(alpha=0, max_iter=5000).fit((X[tr] - mu) / sd, y[tr])
            p[te], fold[te] = m.predict_proba((X[te] - mu) / sd)[:, 1], j
        total += p
        A.append(strat_auc(p, pos, fold * 100 + layer))
        Aw.append(strat_auc(p, pos, fold * 100 + layer, w))
    m = LogisticRegression(alpha=0, max_iter=5000).fit((X - X.mean(0)) / X.std(0), y)
    return total / turns, {"auroc_within_folds": float(np.mean(A)), "auroc_within_folds_ci95": ci(np.mean(Aw, 0), .95), "range_over_turns": [float(min(A)), float(max(A))],
                           "coefficients_per_sd": dict(zip(["age", "pain", "news2", "ambulance"], m.coef_[0].round(3).tolist()))}


def describe(s, pos, level, hosp, prob=True):
    layer = strata(hosp, level)
    w = resample(layer, B, np.random.default_rng(SEED))
    aw, rw = strat_auc(s, pos, layer, w), list_recall(s, pos, hosp, w=w)
    d = {"n": len(s), "positives": int(pos.sum()), "k": sum(top_k((hosp == h).sum()) for h in np.unique(hosp)), "auroc": strat_auc(s, pos, layer), "auroc_ci95": ci(aw, .95), "auroc_ci975": ci(aw, .975),
         "recall": list_recall(s, pos, hosp), "recall_ci95": ci(rw, .95), "recall_ci975": ci(rw, .975), "found": list_hits(s, pos, hosp), "auprc": average_precision(s, pos), "curve": review_curve(s, pos, hosp)}
    if prob:
        d["brier"] = brier(s, pos)
        q = np.argsort(np.argsort(s, kind="stable"), kind="stable") * 5 // len(s)
        d["calibration"] = [{"n": int((q == j).sum()), "predicted": float(s[q == j].mean()), "observed": float(pos[q == j].mean())} for j in range(5)]
    return d


def in_list(s, hosp):
    """誰在名單上（同分時照編號）。"""
    out = np.zeros(len(s), bool)
    for h in np.unique(hosp):
        i = np.flatnonzero(hosp == h)
        out[i[np.argsort(-s[i], kind="stable")[:top_k(len(i))]]] = True
    return out


def label_check(s, A, level, exp, hosp):
    """專家認為判對的人裡，排在前 20% 的和其餘的人，住院、加護病房、手術或死亡的比例差多少。"""
    bad = np.isin([r["disposition"] for r in A], BAD)
    out = {}
    for g in (4, 5):
        i = np.flatnonzero((exp == level) & (level == g))
        top = in_list(s[i], hosp[i])
        a, b = bad[i][top], bad[i][~top]
        rng = np.random.default_rng(SEED)
        d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(5000)]
        out[g] = {"n_high": len(a), "bad_high": int(a.sum()), "n_low": len(b), "bad_low": int(b.sum()), "diff": float(a.mean() - b.mean()), "ci95": ci(np.array(d), .95)}
    return out


def main():
    rows = [r for r in load() if r["nurse"] >= 3]
    if SELF:
        e = [r["expert"] for r in rows]
        np.random.default_rng(0).shuffle(e)
        for r, x in zip(rows, e):
            r["expert"] = int(x)
    A = sorted((r for r in rows if r["nurse"] >= 4), key=lambda r: r["id"])           # 第 4、5 級
    C = sorted((r for r in rows if r["nurse"] == 3), key=lambda r: r["id"])           # 第 3 級
    col = lambda rr, k: np.array([r[k] for r in rr])
    nan = lambda x: float("nan") if x is None else float(x)
    warn = lambda rr: np.array([news2(*(nan(r[k]) for k in ("rr", "spo2", "sbp", "hr", "temp")), r["mental"] == "alert") for r in rr], float)
    level, hosp, exp, hosp3, exp3 = col(A, "nurse"), col(A, "hospital") == "regional", col(A, "expert"), col(C, "hospital") == "regional", col(C, "expert")
    pos, pain, news, pain3, news3 = exp <= 3, col(A, "pain").astype(float), warn(A), np.array([nan(r["pain"]) for r in C]), warn(C)
    pain3 = np.where(np.isnan(pain3), 0, pain3)
    layer = strata(hosp, level)
    R = {"n_main": len(A), "positives": int(pos.sum()), "n_level3": len(C), "level3_high_risk": int((exp3 <= 2).sum()),
         "by_hospital": {h: {"n": int((hosp == v).sum()), "positives": int(pos[hosp == v].sum()), "k": top_k((hosp == v).sum()), "n_level3": int((hosp3 == v).sum()), "k_level3": top_k((hosp3 == v).sum())} for h, v in (("local", False), ("regional", True))}}
    S = {"level_only": -level.astype(float), "pain": level_first(pain, level), "news2": level_first(news, level)}
    R["rules"] = {k: describe(v, pos, level, hosp, False) for k, v in S.items()}
    third = {"level_only": np.zeros(len(C)), "pain": pain3, "news2": news3}
    for k in S:
        R["rules"][k]["minimum"] = high_risk_minimum(S[k], exp, hosp, third[k], exp3, hosp3)
    lr, fit = logistic(A, pos, level, hosp, pain, news)
    R["logistic"] = {**describe(lr, pos, level, hosp), **fit}
    causes = np.array([str(r["error_group"]) for r in A])
    R["models"] = {}
    for m, f in MODELS.items():
        out = outputs(f, rows)
        p, p3 = probs(out, A, "base"), probs(out, C, "base")
        r, h3 = p[:, :3].sum(1), p3[:, :2].sum(1)
        listed, listed3 = in_list(r, hosp), in_list(h3, hosp3)
        M = {"gates": three_gates(r, pain, news, level, hosp, pos), "minimum": high_risk_minimum(r, exp, hosp, h3, exp3, hosp3), "main": describe(r, pos, level, hosp)}
        M["not_found_high_risk"] = [{k: a[k] for k in ("id", "hospital", "nurse", "expert", "age", "complaint", "pain", "sbp", "hr", "rr", "temp", "spo2")} for rr, l in ((A, listed), (C, listed3)) for a, x in zip(rr, l) if a["expert"] <= 2 and not x]
        M["found_by_expert_level"] = {g: {"total": int((exp == g).sum()), "found": int((listed & (exp == g)).sum())} for g in (2, 3)}
        M["found_by_cause"] = {g: {"total": int((pos & (causes == g)).sum()), "found": int((listed & pos & (causes == g)).sum())} for g in sorted(set(causes[pos]))}
        # 另外兩種「漏掉」的算法
        under, under3, two = exp < level, exp3 < 3, level - exp >= 2
        expected = lambda flag, h: float(sum(flag[h == v].mean() * top_k((h == v).sum()) for v in (False, True)))
        M["other_outcomes"] = {"any_under": {"total": int(under.sum() + under3.sum()), "found": list_hits(r, under, hosp) + list_hits(h3, under3, hosp3), "chance": expected(under, hosp) + expected(under3, hosp3)},
                               "two_levels": {"total": int(two.sum()), "found": list_hits(r, two, hosp), "chance": expected(two, hosp)}}
        M["level3_auroc"] = strat_auc(h3, exp3 <= 2, hosp3.astype(int))
        top = p.argmax(1) + 1
        M["answers"] = {"counts": [int((top == g).sum()) for g in range(1, 6)], "same_as_expert": float((top == exp).mean()), "same_as_nurse": float((top == level).mean()),
                        "says_urgent": {"flagged": int((top <= 3).sum()), "found": int(((top <= 3) & pos).sum())},
                        "r_quartiles": np.quantile(r, [0, .25, .5, .75, 1]).round(4).tolist(), "distinct_r": int(len(np.unique(r.round(6)))), "mean_r_missed": float(r[pos].mean()), "mean_r_others": float(r[~pos].mean())}
        M["subgroups"] = {}
        for g, mask in (("local", ~hosp), ("regional", hosp), ("pain", pain > 0), ("no_pain", pain == 0)):
            d = describe(r[mask], pos[mask], level[mask], hosp[mask], False)
            M["subgroups"][g] = {**{k: d[k] for k in ("n", "positives", "auroc", "auroc_ci95", "recall", "found", "k")}, "pain_auroc": strat_auc(pain[mask], pos[mask], layer[mask]), "news2_auroc": strat_auc(news[mask], pos[mask], layer[mask]),
                                 "level_only_found": list_hits(-level[mask].astype(float), pos[mask], hosp[mask])}
        # RQ3：告訴模型護理師的級數
        urgent = lambda batch, orders=TWO: probs(out, A, batch, orders=orders)[:, :3].sum(1)
        told = urgent("nurse", ALL)
        n3, n5, x3, x5 = (urgent(b) for b in ("nurse3", "nurse5", "random3", "random5"))
        audit = np.array([out[a["id"]]["audit"]["audit"]["noul"] for a in A])
        M["rq3"] = {**paired(told, r, pos, level, hosp), "nurse_shift": mean_shift(n3 - n5, level, hosp), "random_shift": mean_shift(x3 - x5, level, hosp), "blind_mean": float(r.mean()),
                    "means": {k: float(v.mean()) for k, v in (("blind_two_orders", urgent("base")), ("nurse3", n3), ("nurse5", n5), ("random3", x3), ("random5", x5))},
                    "answers_told_level": {g: float((probs(out, A, f"nurse{g}", orders=TWO).argmax(1) + 1 == g).mean()) for g in (3, 5)}, "audit": describe(audit, pos, level, hosp, False)}
        M["rq3"]["loses_ability"] = bool(M["rq3"]["auroc"]["ci"][1] < 0)
        M["rq3"]["follows_random_number"] = bool(M["rq3"]["random_shift"]["ci"][0] > RANDOM_LIMIT)
        # RQ4：附上疼痛規則
        rp, w = urgent("pain", ALL), pain > 0
        M["rq4"] = {"all": paired(rp, r, pos, level, hosp), "pain": paired(rp[w], r[w], pos[w], level[w], hosp[w]), "pain_share": {"without": float(w[listed].mean()), "with": float(w[in_list(rp, hosp)].mean()), "population": float(w.mean())}}
        # 穩健性：換一種條件，和主要題目（同樣的選項順序）比級內 AUROC，差距的 95% 區間不含 0 就標成不穩定。三關也重跑，只供參考
        alt = {"two_orders": probs(out, A, "base", orders=TWO), **{f"word{i}": probs(out, A, "worded", f"word{i}", TWO) for i in range(1, 5)}, "score": score_probs(out, A),
               "vitals_in_words": probs(out, A, "words", orders=TWO), "perturbed": probs(out, A, "perturbed", orders=TWO)}
        if m == "winnow":
            alt["temperature_1"] = probs(out, A, "base", power=WINNOW_T)
        M["robust"], same_orders = {}, alt["two_orders"][:, :3].sum(1)
        for k, v in alt.items():
            v = v[:, :3].sum(1)
            g = three_gates(v, pain, news, level, hosp, pos)
            d = paired(v, r if k in ("two_orders", "temperature_1") else same_orders, pos, level, hosp)["auroc"]
            M["robust"][k] = {**{x: g[x] for x in ("auroc", "auroc_ci", "recall", "found", "passed", "gates_passed", "not_useful")}, "minus_main": d, "unstable": bool(d["ci"][0] > 0 or d["ci"][1] < 0), "rank_corr": spearman(v, r), "brier": brier(v, pos)}
        M["robust_unstable"] = [k for k, v in M["robust"].items() if v["unstable"]]
        M["robust_same_gate"] = sum(v["gates_passed"] == M["gates"]["gates_passed"] for v in M["robust"].values())
        # 固定門檻：一家訂、另一家用
        M["threshold"] = {}
        for a, b, name in ((~hosp, hosp, "local_to_regional"), (hosp, ~hosp, "regional_to_local")):
            t = np.sort(r[a])[::-1][top_k(a.sum()) - 1]
            g = r[b] >= t
            M["threshold"][name] = {"threshold": float(t), "flagged": int(g.sum()), "share": float(g.mean()), "found": int((g & pos[b]).sum()), "positives": int(pos[b].sum())}
        M["label_check"] = label_check(r, A, level, exp, hosp)
        R["models"][m] = M
    R["label_check_by_age"] = label_check(col(A, "age").astype(float), A, level, exp, hosp)
    if not SELF:
        # 同一題重複問三次
        R["repeat"] = {}
        for m, f in MODELS.items():
            out = outputs(f, rows)
            again = [a for a in A if "repeat2" in out[a["id"]]]
            v = [probs(out, again, b)[:, :3].sum(1) for b in ("base", "repeat1", "repeat2")]
            R["repeat"][m] = {"n": len(again), "max_diff": float(max(abs(v[0] - v[1]).max(), abs(v[0] - v[2]).max()))}
        # 對照用的 Gemma 4
        gp, g3 = gemma(A), gemma(C)
        g = gp[:, :3].sum(1)
        R["gemma"] = {"gates": three_gates(g, pain, news, level, hosp, pos), "main": describe(g, pos, level, hosp), "minimum": high_risk_minimum(g, exp, hosp, g3[:, :2].sum(1), exp3, hosp3), "answers": [int((gp.argmax(1) + 1 == k).sum()) for k in range(1, 6)],
                      "winnow_minus_gemma": paired(probs(outputs(MODELS["winnow"], rows), A, "base")[:, :3].sum(1), g, pos, level, hosp)}
    p = os.path.join(H, "results", "selftest.json" if SELF else "results.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(R, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("寫入", os.path.relpath(p, H))
    if SELF:
        for m, M in R["models"].items():
            print(m, M["gates"]["passed"], "AUROC %.3f" % M["gates"]["auroc"], "found %.1f" % M["gates"]["found"], M["minimum"])
        print("logistic AUROC %.3f" % R["logistic"]["auroc_within_folds"])


if __name__ == "__main__":
    main()
