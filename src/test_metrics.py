"""計分函式的檢查：和逐對比較、隨機打散的模擬結果對照。執行：uv run --with numpy python src/test_metrics.py"""
import numpy as np
from metrics import strat_auc, expected_hits, level_first, list_hits, list_recall, resample, strata, top_k, news2, ci

rng = np.random.default_rng(1)
n = 300
level = rng.choice([4, 5], n, p=[.8, .2])
hosp = rng.random(n) < .4
layer = strata(hosp, level)
pos = rng.random(n) < .15
score = np.round(rng.normal(size=n) + .5 * pos, 1)                      # 有同分

# 1. 級內 AUROC 和逐對比較相同：只跟同一家急診、同一級的人比
num = den = 0
for i in np.flatnonzero(pos):
    b = score[(~pos) & (level == level[i]) & (hosp == hosp[i])]
    num += ((score[i] > b).sum() + .5 * (score[i] == b).sum()) / len(b)
    den += 1
assert abs(strat_auc(score, pos, layer) - num / den) < 1e-12

# 2. 分數只認得醫院或級數時，級內 AUROC 一定是 0.5
assert abs(strat_auc(hosp.astype(float), pos, layer) - .5) < 1e-12
assert abs(strat_auc(-level.astype(float), pos, layer) - .5) < 1e-12

# 3. 同分的期望值和隨機打散兩萬次的平均相同；兩家急診各排各的
sims = []
for _ in range(20000):
    t = 0
    for h in (False, True):
        i = np.flatnonzero(hosp == h)
        o = i[np.lexsort((rng.random(len(i)), -score[i]))][:top_k(len(i))]
        t += pos[o].sum()
    sims.append(t)
assert abs(list_hits(score, pos, hosp) - np.mean(sims)) < .05

# 4. 重抽時，用次數加權和真的展開樣本相同
w = resample(layer, 5, rng)
A, R = strat_auc(score, pos, layer, w), list_recall(score, pos, hosp, w=w)
for t in range(5):
    idx = np.repeat(np.arange(n), w[t])
    assert len(idx) == n and all((hosp[idx] == h).sum() == (hosp == h).sum() for h in (False, True))
    assert abs(A[t] - strat_auc(score[idx], pos[idx], layer[idx])) < 1e-12
    assert abs(R[t] - list_recall(score[idx], pos[idx], hosp[idx])) < 1e-12

# 5. 先看第 4 級只影響同分的人
s2 = level_first(score, level)
assert all(s2[i] > s2[j] for i in range(n) for j in range(n) if score[i] > score[j])
assert abs(strat_auc(s2, pos, layer) - strat_auc(score, pos, layer)) < 1e-12

# 6. 去掉重複紀錄後的人數：只看級數，兩家各看 20%（69＋48 人），預期 6.80＋9.15＝15.96 位
sizes = {(0, 4): (284, 28), (0, 5): (60, 2), (1, 4): (215, 41), (1, 5): (27, 7)}
lv = np.concatenate([np.full(m, l) for (_, l), (m, _) in sizes.items()])
hs = np.concatenate([np.full(m, h) for (h, _), (m, _) in sizes.items()])
y = np.concatenate([np.arange(m) < p for m, p in sizes.values()])
assert len(y) == 586 and y.sum() == 78 and top_k(344) == 69 and top_k(242) == 48
assert abs(list_hits(-lv, y, hs) - (69 * 28 / 284 + 48 * 41 / 215)) < 1e-9

# 7. NEWS2：正常值 0 分、極端值、邊界值、缺漏
nan = float('nan')
assert news2(16, 98, 120, 70, 36.8, True) == 0
assert news2(30, 85, 80, 140, 34.5, False) == 18
assert [news2(r, 98, 120, 70, 36.8, True) for r in (8, 9, 11, 12, 20, 21, 24, 25)] == [3, 1, 1, 0, 0, 2, 2, 3]
assert [news2(16, s, 120, 70, 36.8, True) for s in (91, 92, 93, 94, 95, 96)] == [3, 2, 2, 1, 1, 0]
assert [news2(16, 98, s, 70, 36.8, True) for s in (90, 91, 100, 101, 110, 111, 219, 220)] == [3, 2, 2, 1, 1, 0, 0, 3]
assert [news2(16, 98, 120, h, 36.8, True) for h in (40, 41, 50, 51, 90, 91, 110, 111, 130, 131)] == [3, 1, 1, 0, 0, 1, 1, 2, 2, 3]
assert [news2(16, 98, 120, 70, t, True) for t in (35.0, 35.1, 36.0, 36.1, 38.0, 38.1, 39.0, 39.1)] == [3, 1, 1, 0, 0, 1, 1, 2]
assert news2(nan, nan, nan, nan, nan, True) == 0

# 8. 隨機分數的信賴區間應該包含 0.5
lo, hi = ci(strat_auc(rng.random(n), pos, layer, resample(layer, 2000, rng)))
assert lo < .5 < hi
print("全部通過")
