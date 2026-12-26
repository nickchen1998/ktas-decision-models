"""畫文章用的五張圖，存到 article/images/。數字直接讀 results/ 和 protocol/examples_result.json。
執行：uv run --with matplotlib python article/figures.py"""
import glob
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda *p: json.load(open(os.path.join(HERE, "..", *p), encoding="utf-8"))
R, POST, EXAMPLES = load("results", "results.json"), load("results", "posthoc.json"), load("protocol", "examples_result.json")

BLUE, ORANGE, GRAY, PALE = "#257de0", "#f47230", "#9aa3ad", "#dfe3e8"
INK, SOFT = "#191919", "#5a6169"

for path in glob.glob("/System/Library/AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc"):
    fm.fontManager.addfont(path)
have = {f.name for f in fm.fontManager.ttflist}
plt.rcParams.update({
    "font.family": next(n for n in ("PingFang TC", "Noto Sans TC", "Noto Sans CJK TC", "Microsoft JhengHei", "Heiti TC") if n in have),
    "font.size": 28, "text.color": INK, "axes.edgecolor": PALE, "axes.labelcolor": SOFT,
    "xtick.color": SOFT, "ytick.color": INK, "axes.unicode_minus": False,
})


def canvas(title, sub=None):
    """1600×900 的畫布，左上角放標題。"""
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
    fig.text(.05, .915, title, fontsize=42, fontweight="semibold", va="center")
    if sub:
        fig.text(.05, .84, sub, fontsize=29, color=SOFT, va="center")
    return fig


def save(fig, name):
    fig.savefig(os.path.join(HERE, "images", name), facecolor="white")
    plt.close(fig)
    print(name)


def bare(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def dots(ax, colors, columns, size):
    """一點代表一位病患，由上往下、由左往右排。"""
    n = len(colors)
    ax.scatter([i % columns for i in range(n)], [-(i // columns) for i in range(n)], c=colors, s=size, linewidths=0)
    ax.set_xlim(-.7, columns - .3)
    ax.set_ylim(-((n - 1) // columns) - .7, .7)
    ax.axis("off")


def legend(fig, y, items, size=26):
    """一排圖例，items 是（橫向位置, 顏色, 文字, 是否空心）。"""
    for x, color, text, hollow in items:
        fig.add_artist(plt.Line2D([x + .008], [y], marker="o", ms=20, mfc="white" if hollow else color, mec=color, mew=4))
        fig.text(x + .024, y, text, fontsize=size, color=SOFT, va="center")


def cover():
    n, missed = R["n_main"], R["positives"]
    k = R["models"]["winnow"]["gates"]["k"]
    colors = [BLUE] * missed + [PALE] * (n - missed)
    random.Random(78).shuffle(colors)
    fig = canvas(f"{n} 位被判為不緊急的病患，專家認為 {missed} 位其實緊急", f"只能再看 {k} 位，該先看誰？")
    dots(fig.add_axes((.05, .1, .9, .67)), colors, 42, 330)
    fig.text(.05, .05, "一點代表一位病患，位置是隨機排的。", fontsize=25, color=SOFT, va="center")
    legend(fig, .05, [(.745, BLUE, "專家認為其實緊急", False)], 25)
    save(fig, "01-cover.png")


def probabilities():
    fig = canvas("決策模型給的是每一級的機率", "Winnow 對兩位虛構病患的回答，前三級加起來就是「緊急機率」")
    for left, key, name in ((.06, "winnow:e4b chest", "58 歲，胸痛，血壓偏低"), (.55, "winnow:e4b throat", "24 歲，喉嚨痛")):
        p = EXAMPLES["answers"][key]
        ax = fig.add_axes((left, .1, .4, .53))
        ax.bar(range(5), p, width=.62, color=[BLUE] * 3 + [GRAY] * 2)
        for i, v in enumerate(p):
            ax.text(i, v + .02, f"{v:.0%}", ha="center", va="bottom")
        ax.set_xticks(range(5), [f"第 {i} 級" for i in range(1, 6)], fontsize=25)
        ax.set_yticks([])
        ax.set_ylim(0, .9)
        bare(ax)
        ax.axhline(0, color=GRAY, lw=1.5)
        fig.text(left, .74, name, fontsize=31, va="center")
        fig.text(left, .675, f"緊急機率 {sum(p[:3]):.0%}", fontsize=31, fontweight="semibold", va="center")
    save(fig, "02-probabilities.png")


def found():
    g, rules = R["models"], R["rules"]
    k, n, missed = g["winnow"]["gates"]["k"], R["n_main"], R["positives"]
    rows = [("疼痛分數", rules["pain"]["found"], GRAY), ("Gemma 4（微調前）", R["gemma"]["main"]["found"], GRAY), ("Winnow", g["winnow"]["gates"]["found"], BLUE),
            ("NEWS2", rules["news2"]["found"], GRAY), ("照護理師的級數", rules["level_only"]["found"], GRAY), ("d1", g["d1"]["gates"]["found"], BLUE)]
    rows.sort(key=lambda r: r[1])
    fig = canvas(f"看 {k} 位，各找到幾位？", f"總共要找 {missed} 位。藍色是兩個決策模型，有小數的是平均值")
    ax = fig.add_axes((.3, .13, .65, .62))
    ax.barh(range(len(rows)), [r[1] for r in rows], height=.56, color=[r[2] for r in rows])
    for i, (_, v, _) in enumerate(rows):
        ax.text(v + .4, i, f"{v:.0f}" if v == int(v) else f"{v:.1f}", va="center", fontsize=31)      # 同分的人隨機排，平均值才有小數
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xticks([])
    chance = k / n * missed
    ax.axvline(chance, color=INK, lw=2, ls=(0, (4, 3)))
    ax.text(chance, -.95, f"隨便挑，平均 {chance:.1f} 位", ha="center", va="center", fontsize=25, color=SOFT)
    ax.set_xlim(0, 35)
    ax.set_ylim(-.6, len(rows) - .4)
    bare(ax)
    ax.tick_params(axis="y", pad=16)
    save(fig, "03-found.png")


def slots():
    fig = canvas("名額大半給了外傷病患")
    k = R["models"]["winnow"]["gates"]["k"]
    t0 = POST["models"]["winnow"]["tracks"]
    fig.text(.05, .84, f"{R['n_main']} 位裡有 {t0['all_injury']} 位外傷，其中只有 {t0['missed_injury']} 位被漏掉", fontsize=29, color=SOFT, va="center")
    for left, m, name in ((.06, "winnow", "Winnow"), (.55, "d1", "d1")):
        t = POST["models"][m]["tracks"]
        hit = t["found_injury"] + t["found_not_injury"]
        other = t["list_injury"] - t["found_injury"]
        colors = [ORANGE] * other + [BLUE] * hit + [PALE] * (k - other - hit)
        dots(fig.add_axes((left, .2, .39, .48)), colors, 13, 760)
        fig.text(left, .745, f"{name} 的 {k} 個名額，外傷占 {t['list_injury']} 個", fontsize=31, va="center")
        assert hit == R["models"][m]["gates"]["found"] and t["found_injury"] == 3
    legend(fig, .1, [(.05, ORANGE, "外傷，專家也認為不緊急", False), (.36, BLUE, "專家認為緊急，含 3 位外傷", False), (.69, PALE, "其他，專家也認為不緊急", False)], 25)
    save(fig, "04-slots.png")


def copying():
    fig = canvas("題目裡寫的級數一換，緊急機率跳多少？", "586 位病患的平均。同一位病患，只把題目裡的級數從 5 改成 3")
    ax = fig.add_axes((.37, .19, .57, .56))
    rows = [(m, n, a) for m, n in (("winnow", "Winnow"), ("d1", "d1")) for a in ("nurse", "random")]
    label = {"nurse": "寫明護理師判的", "random": "寫明亂數抽的"}
    for i, (m, n, a) in enumerate(rows):
        y = -i - (i > 1) * .5
        means = R["models"][m]["rq3"]["means"]
        lo, hi = means[a + "5"], means[a + "3"]
        ax.plot([lo, hi], [y, y], color=PALE, lw=12, solid_capstyle="round", zorder=1)
        ax.scatter([lo], [y], s=520, color="white", edgecolors=BLUE, linewidths=4, zorder=2)
        ax.scatter([hi], [y], s=520, color=BLUE, zorder=2)
        ax.text(lo - .03, y, f"{lo:.0%}", ha="right", va="center")
        ax.text(hi + .03, y, f"{hi:.0%}", ha="left", va="center", fontweight="semibold")
        fig.text(.35, ax.get_position().y0 + ax.get_position().height * (y + 4.1) / 4.7, label[a], ha="right", va="center")
        if a == "nurse":
            fig.text(.05, ax.get_position().y0 + ax.get_position().height * (y - .5 + 4.1) / 4.7, n, fontsize=33, fontweight="semibold", va="center")
    ax.set_xlim(-.08, 1.08)
    ax.set_ylim(-4.1, .6)
    ax.set_yticks([])
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=PALE, lw=1.2)
    ax.set_axisbelow(True)
    bare(ax)
    legend(fig, .065, [(.37, BLUE, "寫第 5 級", True), (.53, BLUE, "寫第 3 級", False)], 27)
    save(fig, "05-copying.png")


if __name__ == "__main__":
    for draw in (cover, probabilities, found, slots, copying):
        draw()
