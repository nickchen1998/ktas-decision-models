"""主要分析：三關、高危急的最低要求，以及名單上的各種成績。輸入都是陣列，不讀檔，方便用模擬資料驗證。

比較一律在同一家急診、同一個護理師級數裡進行，名單也是兩家急診各排各的。
地方急診完全沒有血氧，等於在題目裡標明了醫院，混在一起比會把兩家醫院的差別算成模型的本事。"""
import numpy as np
from metrics import SHARE, ci, level_first, list_hits, list_recall, resample, strat_auc, strata, top_k

B = 10000          # 拔靴法次數
SEED = 20261224
MINIMUM = 12       # 高危急的最低要求：漏掉高危急的 34 人至少要找到幾位
USEFUL = 0.65      # 級內 AUROC 的信賴區間上限低於這個數字，就寫「達不到有用的程度」


def three_gates(r, pain, news, level, hosp, pos, times=B, seed=SEED, conf=0.975):
    """r：模型的緊急機率。pos：專家判第 1～3 級。對象是護理師判第 4、5 級的病患。"""
    r, level, hosp, pos = np.asarray(r, float), np.asarray(level), np.asarray(hosp), np.asarray(pos, bool)
    layer = strata(hosp, level)
    w = resample(layer, times, np.random.default_rng(seed))
    base = -level.astype(float)                                 # 級數排序：先第 4 級，同級隨機
    A, Aw = strat_auc(r, pos, layer), strat_auc(r, pos, layer, w)
    R, Rw = list_recall(r, pos, hosp), list_recall(r, pos, hosp, w=w)
    R0, R0w = list_recall(base, pos, hosp), list_recall(base, pos, hosp, w=w)
    P = int(pos.sum())
    out = {"n": len(r), "k": sum(top_k((hosp == h).sum()) for h in np.unique(hosp)), "positives": P,
           "auroc": A, "auroc_ci": ci(Aw, conf), "recall": R, "recall_ci": ci(Rw, conf), "found": R * P,
           "level_only_recall": R0, "level_only_found": R0 * P,
           "gate1": {"diff": A - .5, "ci": ci(Aw - .5, conf)}, "gate2": {"diff": R - R0, "ci": ci(Rw - R0w, conf)}}
    g3 = {}
    for name, s in (("pain", pain), ("news2", news)):
        a, aw = strat_auc(s, pos, layer), strat_auc(s, pos, layer, w)
        t = level_first(s, level)
        q, qw = list_recall(t, pos, hosp), list_recall(t, pos, hosp, w=w)
        g3[name] = {"auroc": a, "auroc_ci": ci(aw, conf), "diff": A - a, "ci": ci(Aw - aw, conf),
                    "recall": q, "found": q * P, "recall_diff": R - q, "recall_diff_ci": ci(Rw - qw, conf),
                    "own_gate2": {"diff": q - R0, "ci": ci(qw - R0w, conf)}}          # 規則自己有沒有贏過級數排序
    out["gate3"] = g3
    p1 = out["gate1"]["ci"][0] > 0
    p2 = p1 and out["gate2"]["ci"][0] > 0
    p3 = p2 and all(v["ci"][0] > 0 and R >= v["recall"] - 1e-12 for v in g3.values())
    out["not_useful"] = bool(out["auroc_ci"][1] < USEFUL)
    out["passed"] = [bool(p1), bool(p2), bool(p3)]
    out["gates_passed"] = int(p1) + int(p2) + int(p3)
    return out


def high_risk_minimum(r45, exp45, hosp45, h3, exp3, hosp3):
    """兩份名單合起來，找到幾位護理師判第 3～5 級、專家判第 1～2 級的病患。兩份名單的人數分開報告。"""
    f45, f3 = np.asarray(exp45) <= 2, np.asarray(exp3) <= 2
    a, b = list_hits(r45, f45, hosp45), list_hits(h3, f3, hosp3)
    chance = lambda f, hosp: float(sum(f[hosp == h].mean() * top_k((hosp == h).sum()) for h in np.unique(hosp)))
    return {"found_main": a, "total_main": int(f45.sum()), "found_level3": b, "total_level3": int(f3.sum()), "found": a + b, "total": int(f45.sum() + f3.sum()),
            "chance": chance(f45, np.asarray(hosp45)) + chance(f3, np.asarray(hosp3)), "minimum": MINIMUM, "passed": bool(a + b >= MINIMUM - 1e-9)}


def review_curve(s, pos, hosp, shares=np.arange(.10, .401, .05)):
    p, hosp, out = np.asarray(pos, bool), np.asarray(hosp), []
    for q in shares:
        k = sum(top_k((hosp == h).sum(), q) for h in np.unique(hosp))
        f = list_hits(s, p, hosp, q)
        out.append({"share": round(float(q), 2), "k": k, "found": f, "recall": f / p.sum(), "per_found": k / f if f else None})
    return out


def average_precision(s, pos):
    """同分的人視為一組，組內以平均精確率計。"""
    s, pos = np.asarray(s, float), np.asarray(pos, bool)
    _, g = np.unique(-s, return_inverse=True)
    n = np.bincount(g)
    h = np.bincount(g, weights=pos)
    cn, ch = np.cumsum(n), np.cumsum(h)
    return float(((ch / cn) * h).sum() / pos.sum())


def brier(p, pos):
    return float(np.mean((np.asarray(p) - np.asarray(pos, float)) ** 2))


def paired(a, b, pos, level, hosp, times=B, seed=SEED, conf=0.95):
    """同一批病患的兩種分數相比：級內 AUROC 和召回率各差多少，附信賴區間。"""
    layer = strata(hosp, level)
    w = resample(layer, times, np.random.default_rng(seed))
    out = {}
    for name, f in (("auroc", lambda s, w=None: strat_auc(s, pos, layer, w)), ("recall", lambda s, w=None: list_recall(s, pos, hosp, w=w))):
        x, y = f(a), f(b)
        out[name] = {"a": x, "b": y, "diff": x - y, "ci": ci(f(a, w) - f(b, w), conf)}
    return out


def mean_shift(d, level, hosp, times=B, seed=SEED, conf=0.95):
    """同一位病患兩種問法的差，取平均，附信賴區間。"""
    d = np.asarray(d, float)
    w = resample(strata(hosp, level), times, np.random.default_rng(seed))
    return {"mean": float(d.mean()), "ci": ci((w @ d) / len(d), conf), "share_up": float((d > 0).mean())}
