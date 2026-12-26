"""用模擬資料檢查三關的判定與高危急的最低要求。人數照真實資料，模型與規則的級內 AUROC 由程式設定。
執行：uv run --with numpy python src/test_stats.py [每種情境的次數，預設 40]"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from metrics import list_hits
from power_table import THIRD, high, hosp, level, pos, shift
from stats import average_precision, high_risk_minimum, mean_shift, paired, three_gates


def one(job):
    A, seed, times = job
    g = np.random.default_rng(seed)
    e = g.normal(size=len(pos))
    rule = lambda: np.round(2.2 * (.3 * e + .91 ** .5 * g.normal(size=len(pos)) + shift(.55) * pos))
    o = three_gates(e + shift(A) * pos, rule(), rule(), level, hosp, pos, times=times, seed=seed)
    return o["passed"], o["found"], o["not_useful"]


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    t, res = time.time(), {}
    with ProcessPoolExecutor(6) as ex:
        for A in (.50, .55, .60, .65, .70, .80):
            r = list(ex.map(one, [(A, int(A * 1e6) + i, 1000) for i in range(n)], chunksize=4))
            res[A] = np.mean([x[0] for x in r], 0), np.mean([x[1] for x in r]), np.mean([x[2] for x in r])
            print(f"級內 AUROC {A:.2f}：過第一關 {res[A][0][0]:.2f}、前兩關 {res[A][0][1]:.2f}、三關 {res[A][0][2]:.2f}，平均找到 {res[A][1]:.1f} 人，「達不到有用的程度」{res[A][2]:.2f}", flush=True)
    assert res[.50][0][0] <= .10 and res[.80][0][2] >= .95 and abs(res[.50][1] - 15.5) < 1.5

    rng = np.random.default_rng(3)
    exp = np.where(high, 2, np.where(pos, 3, 4))
    h3 = np.concatenate([np.full(m, h) for h, (m, _) in THIRD.items()])
    e3 = np.concatenate([np.where(np.arange(m) < q, 2, 3) for m, q in THIRD.values()])
    f = high_risk_minimum(rng.random(len(pos)), exp, hosp, rng.random(len(h3)), e3, h3)
    assert f["passed"] == (f["found"] >= 12) and (f["total_main"], f["total_level3"], f["total"]) == (7, 27, 34) and abs(f["chance"] - 6.805) < .01
    best = high_risk_minimum(high.astype(float), exp, hosp, (e3 == 2).astype(float), e3, h3)
    assert best["found"] == 34 and best["passed"]
    assert abs(average_precision(rng.random(20000), np.arange(20000) < 2000) - .1) < .01
    # 同一個分數自己和自己比，差距與區間都是 0；加上固定的位移也不改變排序
    r = rng.random(len(pos))
    p = paired(r + .1, r, pos, level, hosp, times=200)
    assert p["auroc"]["diff"] == 0 and p["auroc"]["ci"] == (0, 0) and p["recall"]["diff"] == 0
    s = mean_shift(np.full(len(pos), .3), level, hosp, times=200)
    assert abs(s["mean"] - .3) < 1e-12 and abs(s["ci"][0] - .3) < 1e-9 and s["share_up"] == 1
    assert abs(list_hits(pos.astype(float), pos, hosp) - 78) < 1e-9 or list_hits(pos.astype(float), pos, hosp) <= 78
    print("全部通過，%.0f 秒" % (time.time() - t))
