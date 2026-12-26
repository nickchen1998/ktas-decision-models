"""第三章表 1：依真實資料的人數（只用醫院 × 護理師級數 × 專家級數的交叉表）造出假的病患與分數，看每一關過得了的機會。
模型與兩條規則的分數都是常態分配再加上位移，規則取整數（會同分），和模型的潛在相關是 rho。
漏掉高危急的人假設和其他漏掉的人一樣好認，第 3 級名單的排序能力假設和主要名單相同。
執行：uv run --with numpy python src/power_table.py"""
import json, os
from concurrent.futures import ProcessPoolExecutor
from math import comb
from statistics import NormalDist
import numpy as np
from metrics import top_k
Z = NormalDist()
ZC, S = 2.2414, 4000                                      # 97.5% 信賴區間；每種情境模擬 4,000 次
# (醫院, 級數): (人數, 漏掉緊急, 其中漏掉高危急)，已去掉重複的紀錄
MAIN = {(0, 4): (284, 28, 3), (0, 5): (60, 2, 0), (1, 4): (215, 41, 3), (1, 5): (27, 7, 1)}
THIRD = {0: (256, 10), 1: (189, 17)}                      # 第 3 級：人數、漏掉高危急


def shift(a):
    return 2 ** .5 * Z.inv_cdf(a)


hosp = np.concatenate([np.full(n, h) for (h, _), (n, _, _) in MAIN.items()])
level = np.concatenate([np.full(n, l) for (_, l), (n, _, _) in MAIN.items()])
pos = np.concatenate([np.arange(n) < p for n, p, _ in MAIN.values()])
high = np.concatenate([np.arange(n) < q for n, _, q in MAIN.values()])


def auc(x):
    num = 0.
    for h, l in MAIN:
        m = (hosp == h) & (level == l)
        a, b = x[:, m & pos], x[:, m & ~pos]
        num = num + ((a[:, :, None] > b[:, None, :]).sum((1, 2)) + .5 * (a[:, :, None] == b[:, None, :]).sum((1, 2))) / b.shape[1]
    return num / pos.sum()


def hits(g, s, flags):
    """兩家各取前 20%，同分先看第 4 級，再同分就隨機。"""
    s = s - 1e-3 * level + 1e-6 * g.random(s.shape)
    out = [0] * len(flags)
    for h in (0, 1):
        i = np.flatnonzero(hosp == h)
        top = i[np.argpartition(-s[:, i], top_k(len(i)), 1)[:, :top_k(len(i))]]
        out = [o + f[top].sum(1) for o, f in zip(out, flags)]
    return out


def run(job):
    A, rho, seed = job
    g = np.random.default_rng(seed)
    e = g.standard_normal((S, len(pos)))
    x = e + shift(A) * pos
    h, h2 = hits(g, x, [pos, high])
    base = sum(top_k((hosp == k).sum()) * MAIN[(k, 4)][1] / MAIN[(k, 4)][0] for k in (0, 1))      # 級數排序的期望值
    u, sd_h = auc(x), h.std()
    third = 0
    for n, q in THIRD.values():
        y = g.standard_normal((S, n)) + shift(A) * (np.arange(n) < q)
        third = third + (np.argpartition(-y, top_k(n), 1)[:, :top_k(n)] < q).sum(1)
    g1 = (u - .5) / u.std() > ZC
    g2 = g1 & ((h - base) / sd_h > ZC)
    low = h2 + third >= 12
    row = {"auroc": A, "rho": rho, "found": float(h.mean()), "recall": float(h.mean() / pos.sum()), "level_only": base, "gate1": float(g1.mean()), "gate12": float(g2.mean()),
           "minimum": float(low.mean()), "found_high": float((h2 + third).mean()), "not_useful": float((u + ZC * u.std() < .65).mean())}
    for a0 in (.55, .60, .65):
        ok, by_recall = np.ones(S, bool), np.ones(S, bool)
        for _ in range(2):
            q = np.round(2.2 * (rho * e + (1 - rho ** 2) ** .5 * g.standard_normal(e.shape) + shift(a0) * pos))
            w = u - auc(q)
            hq = hits(g, q, [pos])[0]
            ok &= (w / w.std() > ZC) & (h >= hq)
            by_recall &= (h - hq) / (h - hq).std() > ZC
        row[f"gate3_alone_{a0:.2f}"] = float(ok.mean())
        row[f"gate3_by_recall_{a0:.2f}"] = float(by_recall.mean())          # 對照：如果第三關改比召回率
        row[f"all_{a0:.2f}"] = float((g2 & ok).mean())
        row[f"all_and_minimum_{a0:.2f}"] = float((g2 & ok & low).mean())
    return row


def chance():
    """兩份名單都隨機挑，找到幾位漏掉高危急的精確分布（超幾何分布相加）。"""
    d = [1.]
    parts = [(sum(MAIN[(h, l)][0] for l in (4, 5)), sum(MAIN[(h, l)][2] for l in (4, 5))) for h in (0, 1)] + list(THIRD.values())
    for n, q in parts:
        k = top_k(n)
        p = [comb(q, x) * comb(n - q, k - x) / comb(n, k) for x in range(q + 1)]
        d = [sum(d[i] * p[j - i] for i in range(len(d)) if 0 <= j - i < len(p)) for j in range(len(d) + len(p) - 1)]
    return {"mean": sum(i * p for i, p in enumerate(d)), "at_least": {c: sum(d[c:]) for c in range(9, 16)}}


if __name__ == "__main__":
    jobs = [(A, .3, 100 + i) for i, A in enumerate((.50, .55, .60, .65, .70))] + [(.65, 0., 200), (.65, .6, 201)]
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(run, jobs))
    for r in rows:
        print({k: round(v, 3) for k, v in r.items()})
    c = chance()
    print("隨機挑", c)
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "protocol", "power_table.json")
    json.dump({"scenarios": rows, "high_risk_by_chance": c}, open(p, "w"), indent=1)
