"""能力檢查：30 位虛構病患，每題用十種選項順序各問一次。
執行：uv run --with numpy python protocol/check30.py

full    完整的描述，選擇題（正式的主要題目）
score   完整的描述，評分題
short   同一批病患，主訴縮成一兩個詞、拿掉血氧，看資料變薄之後成績掉多少
Gemma 4 只考選擇題，它不列入過關標準"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "..", "src"))
import run_gemma
from metrics import strat_auc
from questions import MAIN, level_probs, many, score, state
from systemone import ask, versions
MODELS = ("winnow:e4b", "d1:3b")
cases = json.load(open(os.path.join(H, "cases30.json"), encoding="utf-8"))
thin = [{**c, "complaint": c["short"], "spo2": None} for c in cases]
y = np.array([c["ktas"] for c in cases])


def ranks(x):
    _, g, n = np.unique(np.round(x, 9), return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[g]


def marks(p):
    p = np.array(p)
    r, h, e, z = p[:, :3].sum(1), p[:, :2].sum(1), p @ np.arange(1, 6), np.zeros(len(y))
    return {"auroc_urgent": strat_auc(r, y <= 3, z), "auroc_high_risk": strat_auc(h, y <= 2, z), "exact": float((p.argmax(1) + 1 == y).mean()),
            "rank_corr": float(np.corrcoef(ranks(e), ranks(y))[0, 1]), "min_urgent": float(r[y <= 3].min()), "max_nonurgent": float(r[y > 3].max())}


def choice_probs(m, people):
    if m == run_gemma.MODEL:
        return [np.mean(run_gemma.levels(state(c))[0], 0).round(6).tolist() for c in people]
    out = []
    for c in people:
        a = ask(m, state(c), many("main", MAIN))
        out.append(np.mean([level_probs(v) for v in a.values()], 0).round(6).tolist())
    return out


def score_probs(m, people):
    out = []
    for c in people:
        a = ask(m, state(c), {"f": score(MAIN), "r": score(MAIN, True)})
        out.append(np.mean([level_probs(a["f"]), level_probs(a["r"], True)], 0).round(6).tolist())
    return out


P = {}
for m in (*MODELS, run_gemma.MODEL):
    P[f"{m} full"], P[f"{m} short"] = choice_probs(m, cases), choice_probs(m, thin)
    if m in MODELS:
        P[f"{m} score"] = score_probs(m, cases)
out = {"versions": versions([*MODELS, run_gemma.MODEL]), "main": MAIN, "result": {k: marks(p) for k, p in P.items()}, "probs": P}
json.dump(out, open(os.path.join(H, "check30_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, r in out["result"].items():
    print(k, {a: round(b, 3) for a, b in r.items()})
