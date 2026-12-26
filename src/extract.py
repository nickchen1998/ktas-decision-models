"""把論文的 S1 附錄（xlsx）轉成 data/records.json。欄位代碼依 S2 附錄的編碼表。
執行：uv run --with openpyxl python -I src/extract.py"""
import json, os, openpyxl
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
ws = openpyxl.load_workbook(os.path.join(D, "plos", "pone.0216972.s001.xlsx"), data_only=True).worksheets[0]
it = ws.iter_rows(values_only=True)
H = [h.strip() for h in next(it)]


def num(x):
    """數字以外的內容（空白、#NULL!、측불＝無法測量）一律當成缺漏。"""
    try:
        v = float(str(x).strip())
        return int(v) if v == int(v) else v
    except ValueError:
        return None


ARRIVAL = {1: "walk-in", 2: "public ambulance (119)", 3: "private car", 4: "private ambulance", 5: "police or other public vehicle", 6: "wheelchair", 7: "other"}
MENTAL = {"1": "alert", "2": "responds to voice", "3": "responds to pain", "4": "unresponsive"}
VITALS = {"sbp": "SBP", "dbp": "DBP", "hr": "HR", "rr": "RR", "temp": "BT", "spo2": "Saturation"}
out = []
for i, row in enumerate(it, 1):
    r = dict(zip(H, row))
    o = {"id": i, "hospital": {1: "local", 2: "regional"}[r["Group"]], "age": int(r["Age"]), "sex": {1: "female", 2: "male"}[r["Sex"]],
         "arrival": ARRIVAL[r["Arrival mode"]], "injury": {1: "no", 2: "yes"}[r["Injury"]], "complaint": " ".join(r["Chief_complain"].split()),
         "mental": MENTAL[r["Mental"].strip()], "has_pain": r["Pain"].strip() == "1"}
    nrs = num(r["NRS_pain"])
    o["pain"] = 0 if not o["has_pain"] else nrs                     # 有痛但沒有分數的，pain 為缺漏
    for k, c in VITALS.items():
        o[k] = num(r[c])
    o["unmeasurable"] = [k for k, c in VITALS.items() if str(r[c]).strip() == "측불"]
    # 以下欄位不會交給模型
    o.update(nurse=r["KTAS_RN"], expert=r["KTAS_expert"], disposition=int(r["Disposition"]), error_group=r["Error_group"], mistriage=r["mistriage"])
    out.append(o)
T2 = [[15, 3, 0, 0, 0], [11, 183, 16, 4, 0], [0, 27, 400, 20, 0], [0, 6, 63, 420, 12], [0, 1, 8, 15, 63]]
assert [[sum(o["nurse"] == n and o["expert"] == e for o in out) for e in range(1, 6)] for n in range(1, 6)] == T2, "交叉表和論文 Table 2 不符"
assert all((o["mistriage"] == 2) == (o["expert"] < o["nurse"]) and (o["mistriage"] == 1) == (o["expert"] > o["nurse"]) for o in out)
json.dump(out, open(os.path.join(D, "records.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(len(out), "筆，交叉表與論文 Table 2 相同")
