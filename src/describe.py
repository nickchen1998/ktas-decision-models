"""描述性統計：第四章的資料概況、名單的組成，以及兩個模型的名單重疊多少。不做檢定。
執行：uv run --with-requirements protocol/requirements.txt python src/describe.py（要先有 outputs/，而且已經封存）"""
import json, os, sys
from collections import Counter
import numpy as np
from analyse import H, MODELS, in_list, outputs, probs
from data import load
from metrics import news2, top_k

if not os.path.exists(os.path.join(H, "protocol", "FROZEN.txt")):
    sys.exit("還沒封存")
everyone = load()
rows = sorted((r for r in everyone if r["nurse"] >= 4), key=lambda r: r["id"])
missed = np.array([r["expert"] <= 3 for r in rows])
level = np.array([r["nurse"] for r in rows])
hosp = np.array([r["hospital"] == "regional" for r in rows])
nan = lambda x: float("nan") if x is None else float(x)
pain = np.array([r["pain"] or 0 for r in rows], float)
news = np.array([news2(*(nan(r[k]) for k in ("rr", "spo2", "sbp", "hr", "temp")), r["mental"] == "alert") for r in rows], float)


def group(mask):
    R = [r for r, m in zip(rows, mask) if m]
    n = len(R)
    share = lambda f: float(sum(bool(f(r)) for r in R) / n)
    q = lambda v: [float(x) for x in np.quantile(v, [.5, .25, .75])]
    med = lambda k: q([r[k] for r in R if r[k] is not None])
    return {"n": n, "level4": sum(r["nurse"] == 4 for r in R), "level5": sum(r["nurse"] == 5 for r in R), "missed": sum(r["expert"] <= 3 for r in R), "expert2": sum(r["expert"] <= 2 for r in R),
            "age": med("age"), "female": share(lambda r: r["sex"] == "female"), "pain": share(lambda r: r["has_pain"]), "pain_score_if_pain": q([r["pain"] for r in R if r["has_pain"]]),
            "injury": share(lambda r: r["injury"] == "yes"), "ambulance": share(lambda r: "ambulance" in r["arrival"]), "not_alert": share(lambda r: r["mental"] != "alert"),
            "sbp": med("sbp"), "hr": med("hr"), "rr": med("rr"), "temp": med("temp"), "spo2_missing": share(lambda r: r["spo2"] is None), "news2_zero": float((news[mask] == 0).mean()), "news2_ge3": float((news[mask] >= 3).mean()),
            "complaints": Counter(r["complaint"].lower() for r in R).most_common(12)}


out = {"all": group(np.ones(len(rows), bool)), "local": group(~hosp), "regional": group(hosp), "missed": group(missed), "not_missed": group(~missed),
       "news2_counts": dict(sorted(Counter(int(x) for x in news).items())), "error_group_of_missed": dict(Counter(str(r["error_group"]) for r, m in zip(rows, missed) if m))}
S = {m: probs(outputs(f, rows), rows, "base")[:, :3].sum(1) for m, f in MODELS.items()}
L = {m: in_list(r, hosp) for m, r in S.items()}
a, b = L["winnow"], L["d1"]
out["lists"] = {"k": int(a.sum()), "both": int((a & b).sum()), "found_both": int((a & b & missed).sum()), "found_only_winnow": int((a & ~b & missed).sum()), "found_only_d1": int((b & ~a & missed).sum()), "found_neither": int((missed & ~a & ~b).sum())}
out["list_makeup"] = {m: {"level5": int((level[t] == 5).sum()), "pain": float((pain[t] > 0).mean()), "pain7": float((pain[t] >= 7).mean()), "news2_ge1": float((news[t] >= 1).mean()), "ambulance": float(np.mean([("ambulance" in rows[i]["arrival"]) for i in np.flatnonzero(t)])),
                          "age_median": float(np.median([rows[i]["age"] for i in np.flatnonzero(t)])), "complaints": Counter(rows[i]["complaint"].lower() for i in np.flatnonzero(t)).most_common(12)} for m, t in L.items()}
out["missed_never_found"] = [{"complaint": rows[i]["complaint"], "nurse": rows[i]["nurse"], "expert": rows[i]["expert"], "pain": rows[i]["pain"], "news2": int(news[i]), "cause": rows[i]["error_group"]} for i in np.flatnonzero(missed & ~a & ~b)]
# 現場的工作量：原論文的年就診量 × 名單占全部紀錄的比例
visits = {"local": 40000, "regional": 45000}
out["workload"] = {}
for h, v in visits.items():
    R = [r for r in everyone if r["hospital"] == h]
    k1, k2 = top_k(sum(r["nurse"] >= 4 for r in R)), top_k(sum(r["nurse"] == 3 for r in R))
    out["workload"][h] = {"visits_per_day": v / 365, "main_per_day": v / 365 * k1 / len(R), "level3_per_day": v / 365 * k2 / len(R), "both_per_8h_shift": v / 365 * (k1 + k2) / len(R) / 3}
json.dump(out, open(os.path.join(H, "results", "describe.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "missed_never_found"}, ensure_ascii=False, indent=1))
