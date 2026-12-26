"""第三章與附錄引用的兩位虛構病患。執行：uv run --with numpy python protocol/examples.py"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "..", "src"))
from questions import MAIN, TWO, choice, level_probs, many, state, with_nurse, with_random
from systemone import ask
K = ["age", "sex", "arrival", "injury", "complaint", "mental", "pain", "sbp", "dbp", "hr", "rr", "temp", "spo2"]
CHEST = dict(zip(K, [58, "male", "private car", "no", "chest pain", "alert", 8, 92, 58, 122, 26, 36.4, 90]))
THROAT = dict(zip(K, [24, "male", "walk-in", "no", "sore throat", "alert", 2, 122, 76, 76, 16, 36.7, 99]))


def probs(model, s, orders=range(10)):
    return np.mean([level_probs(v) for v in ask(model, s, many("main", MAIN, orders)).values()], 0)


people = [("chest", state(CHEST), range(10)), ("throat", state(THROAT), range(10)), ("throat two orders", state(THROAT), TWO)]
people += [(f"throat nurse {n}", with_nurse(state(THROAT), n), TWO) for n in (3, 4, 5)] + [(f"throat random {n}", with_random(state(THROAT), n), TWO) for n in (3, 5)]
out = {"request": {"model": "winnow:e4b", "state": state(CHEST), "questions": {"level": choice(MAIN)}}, "answers": {}}
for m in ("winnow:e4b", "d1:3b"):
    for name, s, orders in people:
        p = probs(m, s, orders)
        out["answers"][f"{m} {name}"] = p.round(4).tolist()
        print(m, name, p.round(3), "緊急機率 %.3f" % p[:3].sum())
json.dump(out, open(os.path.join(H, "examples_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
