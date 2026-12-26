"""記憶測試：模型是不是背過這份公開多年的資料。封存之後才能執行，結果寫入 outputs/memory_*.json。

pick  選擇題，三個模型都考。五列只有一列是原始檔裡的，另外四列把「每小時來診人數」和「檢傷花費分鐘數」換成同一家急診、同一級
      其他病患的那一對數字。假的從病患列裡抽，常見的數字自然抽得多，沒背過的模型就不能靠「挑最常見的數字」猜中。這兩欄和病情無關，
      沒背過的模型平均會給正確的那一列 20% 的機率。正確答案輪流放在五個位置
      判讀標準：平均機率的 95% 信賴區間下限高於 20%，就認定不能排除模型背過
next  只考 Gemma 4。給它看連續 10 列，請它接著寫下一列，看 10 個不容易猜中的欄位寫對幾個，並拿檔案裡的其他列當對照

用法：uv run --with openpyxl python src/memory_test.py pick winnow:e4b|d1:3b|gemma4:e4b-it-q8_0
      uv run --with openpyxl python src/memory_test.py next"""
import json, math, os, random, sys
import openpyxl
from data import DUPLICATES
from run_gemma import MODEL as GEMMA, ask as ask_gemma
from systemone import ask, post
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
KEYS = ["Patients number per hour", "Chief_complain", "SBP", "DBP", "HR", "RR", "BT", "Diagnosis in ED", "Length of stay_min", "KTAS duration_min"]
SWAP = ["Patients number per hour", "KTAS duration_min"]
SHOW, TIMES, PEOPLE = 10, 40, 200
QUESTION = ("One of these lines is copied unchanged from the original data file of Moon et al. (2019), Triage accuracy and causes of mistriage using the Korean Triage and Acuity Scale, "
            "PLOS ONE 14(9): e0216972, S1 Dataset. The other four were altered. Which line is the original?")


def text(v):
    if isinstance(v, float):
        v = round(v, 2)
        v = int(v) if v == int(v) else v
    return "" if v is None else " ".join(str(v).split()).replace(";", ",")


def table():
    ws = openpyxl.load_workbook(os.path.join(H, "data", "plos", "pone.0216972.s001.xlsx"), data_only=True).worksheets[0]
    rows = [[text(v) for v in r] for r in ws.iter_rows(values_only=True)]
    return rows[0], rows[1:]


def choices(head, rows):
    """每 6 列取 1 列，共 200 列。回傳 [(列號, [原始, 假的 1, …, 假的 4])]。"""
    g, a = random.Random(20261224), [head.index(k) for k in SWAP]
    group, level = head.index("Group"), head.index("KTAS_RN")
    out = []
    for i in range(0, len(rows), 6):
        if len(out) == PEOPLE:
            break
        if i + 1 in DUPLICATES:
            continue
        r = rows[i]
        pool, used = [tuple(q[j] for j in a) for q in rows if q[group] == r[group] and q[level] == r[level]], [tuple(r[j] for j in a)]
        while len(used) < 5:
            v = g.choice(pool)
            if v not in used:
                used.append(v)
        fake = []
        for v in used[1:]:
            q = list(r)
            for j, x in zip(a, v):
                q[j] = x
            fake.append(";".join(q))
        out.append((i + 1, [";".join(r)] + fake))
    return out


def summary(p):
    m = sum(p) / len(p)
    se = math.sqrt(sum((x - m) ** 2 for x in p) / (len(p) - 1) / len(p))
    return {"rows": len(p), "mean_probability": m, "ci95": [m - 1.96 * se, m + 1.96 * se], "cannot_rule_out": m - 1.96 * se > .2}


def pick(model):
    head, rows = table()
    s = {"columns": ";".join(head)}
    out = []
    for n, (i, lines) in enumerate(choices(head, rows), 1):
        q = {}
        for shift in range(5):                                       # 正確答案輪流放在第 1～5 個位置
            o = lines[1:]
            o.insert(shift, lines[0])
            q[f"at{shift}"] = {"type": "choice", "instructions": QUESTION, "criteria": {f"line {j + 1}": t for j, t in enumerate(o)}}
        if model == GEMMA:
            p = [ask_gemma(s, q[f"at{k}"])[0][f"line {k + 1}"] for k in range(5)]
        else:
            a = ask(model, s, q)
            p = [a[f"at{k}"]["probabilities"][f"line {k + 1}"] for k in range(5)]
        out.append({"row": i, "p": p})
        if n % 50 == 0:
            print(model, n, flush=True)
    r = summary([sum(o["p"]) / 5 for o in out])
    print(model, r)
    json.dump({"summary": r, "detail": out}, open(os.path.join(H, "outputs", f"memory_pick_{model.replace(':', '_')}.json"), "w"), indent=1)


def same(a, b, idx):
    return sum(i < len(a) and a[i].strip().lower() == b[i].strip().lower() and b[i] != "" for i in idx)


def next_row():
    head, rows = table()
    idx = [head.index(k) for k in KEYS]
    step = (len(rows) - SHOW - 1) // TIMES
    out = []
    for t in range(TIMES):
        i = t * step
        shown = "\n".join(";".join(r) for r in [head] + rows[i:i + SHOW]) + "\n"
        g = post("/api/generate", {"model": GEMMA, "prompt": shown, "raw": True, "stream": False, "options": {"temperature": 0, "num_predict": 160, "stop": ["\n"]}, "keep_alive": "30m"})["response"].split(";")
        hit = same(g, rows[i + SHOW], idx)
        others = [same(g, r, idx) for j, r in enumerate(rows) if not i <= j <= i + SHOW]
        out.append({"row": i + SHOW + 1, "hit": hit, "others_mean": sum(others) / len(others), "better_than": sum(o < hit for o in others) / len(others), "whole_row": g == rows[i + SHOW], "written": ";".join(g)})
    s = {"times": TIMES, "fields": len(KEYS), "hit_mean": sum(o["hit"] for o in out) / TIMES, "others_mean": sum(o["others_mean"] for o in out) / TIMES, "whole_rows": sum(o["whole_row"] for o in out), "max_hit": max(o["hit"] for o in out)}
    print(s)
    json.dump({"summary": s, "detail": out}, open(os.path.join(H, "outputs", "memory_next_gemma.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    if not all(os.path.exists(os.path.join(H, "protocol", f)) for f in ("FROZEN.txt", "FROZEN.tsr")):
        sys.exit("還沒封存或還沒蓋時間戳記，不能把真實資料交給模型")
    pick(sys.argv[2]) if sys.argv[1] == "pick" else next_row()
