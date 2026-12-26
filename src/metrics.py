"""計分用的函式。全部以「分數越高越該先看」為準，同分時取隨機排序的期望值。

strat_auc    級內 AUROC：只在同一家急診、護理師給同一級的病患之間比較，再以各層漏掉的人數加權
list_hits    兩家急診各排各的名單、各看前 20% 時，預期找到幾人
resample     分層拔靴法的抽樣次數（每一列是一次重抽，每一欄是一位病患被抽中幾次）
"""
import numpy as np

SHARE = 0.20       # 每家急診只再看 20%


def _auc_parts(score, pos, w):
    """回傳各次重抽的 (勝出的加權對數, 正例權重, 負例權重)。w 的形狀是 (重抽次數, 人數)。"""
    a, b = score[pos], score[~pos]
    if len(a) == 0 or len(b) == 0:
        z = np.zeros(len(w))
        return z, z, z
    win = (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])
    wa, wb = w[:, pos].astype(float), w[:, ~pos].astype(float)
    return ((wa @ win) * wb).sum(1), wa.sum(1), wb.sum(1)


def strat_auc(score, pos, layer, w=None):
    """級內 AUROC。w 省略時只算原始樣本，回傳單一數字；給了 w 就回傳每次重抽的值。"""
    score, pos, layer = np.asarray(score, float), np.asarray(pos, bool), np.asarray(layer)
    one = w is None
    w = np.ones((1, len(score))) if one else w
    num = np.zeros(len(w))
    den = np.zeros(len(w))
    for g in np.unique(layer):
        m = layer == g
        win, na, nb = _auc_parts(score[m], pos[m], w[:, m])
        ok = (na > 0) & (nb > 0)
        num[ok] += win[ok] / nb[ok]          # = 該層 AUROC × 該層正例數
        den[ok] += na[ok]
    out = num / np.where(den > 0, den, np.nan)
    return float(out[0]) if one else out


def expected_hits(score, flag, k, w=None):
    """依分數由高到低看 k 人，預期會看到幾位 flag 為真的病患。"""
    score, flag = np.asarray(score, float), np.asarray(flag, bool)
    one = w is None
    w = np.ones((1, len(score))) if one else w
    _, g = np.unique(-score, return_inverse=True)      # 0 是分數最高的一組
    n = g.max() + 1
    size = np.zeros((len(w), n))
    hit = np.zeros((len(w), n))
    for j in range(n):
        m = g == j
        size[:, j] = w[:, m].sum(1)
        hit[:, j] = w[:, m & flag].sum(1)
    before = np.cumsum(size, 1) - size
    take = np.clip((k - before) / np.where(size > 0, size, 1), 0, 1)
    out = (hit * take).sum(1)
    return float(out[0]) if one else out


def strata(hosp, level):
    """同一家急診、同一個護理師級數算一層。"""
    return np.asarray(hosp).astype(int) * 10 + np.asarray(level).astype(int)


def top_k(n, share=SHARE):
    return int(round(n * share))


def list_hits(score, flag, hosp, share=SHARE, w=None):
    """兩家急診各自依分數由高到低排，各看前 share 的人，合計預期看到幾位 flag 為真的病患。"""
    score, flag, hosp = np.asarray(score, float), np.asarray(flag, bool), np.asarray(hosp)
    return sum(expected_hits(score[m], flag[m], top_k(m.sum(), share), None if w is None else w[:, m]) for m in (hosp == h for h in np.unique(hosp)))


def list_recall(score, pos, hosp, share=SHARE, w=None):
    pos = np.asarray(pos, bool)
    return list_hits(score, pos, hosp, share, w) / (pos.sum() if w is None else w[:, pos].sum(1))


def level_first(score, level):
    """同分時先看第 4 級：把級數當成極小的加分。score 可以是整數或小數。"""
    score = np.asarray(score, float)
    u = np.unique(score)
    gap = np.diff(u).min() if len(u) > 1 else 1.0
    return score - 1e-3 * gap * np.asarray(level, float)


def resample(layer, times, rng):
    """在每一層裡抽回同樣人數，回傳 (次數, 人數) 的抽中次數。"""
    layer = np.asarray(layer)
    w = np.zeros((times, len(layer)), np.int16)
    for g in np.unique(layer):
        i = np.flatnonzero(layer == g)
        w[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=times)
    return w


def ci(values, level=0.975):
    a = (1 - level) / 2
    lo, hi = np.nanquantile(values, [a, 1 - a])
    return float(lo), float(hi)


def news2(rr, spo2, sbp, hr, temp, alert):
    """國家早期預警分數第二版。缺漏（NaN）算 0 分；資料沒有氧氣使用欄位，一律當作沒有使用。"""
    def band(x, edges, pts):
        if x is None or np.isnan(x):
            return 0
        for e, p in zip(edges, pts):
            if x <= e:
                return p
        return pts[-1]
    return (band(rr, [8, 11, 20, 24], [3, 1, 0, 2, 3])
            + band(spo2, [91, 93, 95], [3, 2, 1, 0])
            + band(sbp, [90, 100, 110, 219], [3, 2, 1, 0, 3])
            + band(hr, [40, 50, 90, 110, 130], [3, 1, 0, 1, 2, 3])
            + band(round(temp, 1) if temp is not None and not np.isnan(temp) else temp, [35.0, 36.0, 38.0, 39.0], [3, 1, 0, 1, 2])
            + (0 if alert else 3))
