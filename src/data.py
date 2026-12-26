"""讀取 records.json，以及「稍微改寫同一位病患」的版本（檢查模型是不是背過這份公開資料）。"""
import json, os, random, re
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "records.json")


# 原始檔有 5 組相鄰的紀錄，給模型看的欄位、護理師級數和專家級數都一模一樣，應該是重複輸入。每組只留前面那一筆
DUPLICATES = {124: 123, 616: 615, 622: 621, 1032: 1031, 1157: 1156}


def load():
    with open(P, encoding="utf-8") as f:
        rows = json.load(f)
    by = {r["id"]: r for r in rows}
    assert all(by[a][k] == by[b][k] for a, b in DUPLICATES.items() for k in by[a] if k != "id")
    return [r for r in rows if r["id"] not in DUPLICATES]


# 主訴的改寫：展開縮寫、換成同義詞、調整語序。順序有意義，先長後短
SUBS = [(r"\babd\b\.?|\babdomen\b|\babdominal\b", "belly"), (r"\bepigastric\b", "upper belly"), (r"\bant\b\.?", "front"), (r"\blt\b\.?", "left"), (r"\brt\b\.?", "right"),
        (r"\bdyspnea\b", "trouble breathing"), (r"\bdizziness\b", "feeling dizzy"), (r"\bfever\b", "high temperature"), (r"\bheadache\b|\bha\b", "head pain"),
        (r"\bvomiting\b", "throwing up"), (r"\blaceration\b", "cut"), (r"\bopen wound\b", "skin wound"), (r"\bocular\b", "eye"), (r"\bmental change\b", "altered mental state"),
        (r"\bgeneral weakness\b", "feeling weak all over"), (r"\bsyncope\b", "fainting"), (r"\bpalpitation\b", "racing heartbeat"), (r"\bepistaxis\b", "nosebleed"),
        (r"\bdiarrhea\b", "loose stools"), (r"\bcough\b", "coughing"), (r"\bdysuria\b", "painful urination"), (r"\bmyalgia\b", "muscle aches"), (r"\bruq\b", "right upper belly"),
        (r"\brlq\b", "right lower belly"), (r"\bllq\b", "left lower belly"), (r"\bluq\b", "left upper belly"), (r"\blbp\b", "low back pain"), (r"\bhematemesis\b", "vomiting blood"),
        (r"\bmelena\b", "black tarry stool"), (r"\bhematochezia\b", "blood in stool"), (r"\burticarial?\b", "hives"), (r"\bdysarthria\b", "slurred speech")]


def reworded(text):
    t = text.lower()
    for a, b in SUBS:
        t = re.sub(a, b, t)
    m = re.fullmatch(r"\s*([a-z ]+?),\s*([a-z .]+?)\s*", t)              # 「pain, chest」→「chest pain」
    if m:
        t = f"{m.group(2).strip()} {m.group(1).strip()}"
    return "patient reports " + " ".join(t.split())


def perturbed(r):
    """主訴換個說法，生命徵象在量測誤差內微調。亂數種子取自病患編號，重跑結果相同。"""
    g = random.Random(r["id"])
    o = dict(r, complaint=reworded(r["complaint"]))
    for k, d in (("sbp", 3), ("dbp", 3), ("hr", 3), ("rr", 1)):
        if r[k] is not None:
            o[k] = r[k] + g.choice([x for x in range(-d, d + 1) if x])
    if r["temp"] is not None:
        o["temp"] = round(r["temp"] + g.choice([-.1, .1]), 1)
    if r["spo2"] is not None:
        o["spo2"] = min(100, r["spo2"] + g.choice([-1, 1]))
    return o
