"""30 位虛構病患，病情都寫得很典型。級數由撰寫者依公開的 CTAS 到院前手冊擬定，沒有經過具備 KTAS 資格的人員確認。
只用來檢查題目堪不堪用，不列入研究結果。執行後產生 cases30.json。

審查時依手冊更正了三位的級數（病患資料沒有更動）：
  第 11 位  2 → 1   只能說單字，屬於重度呼吸窘迫（Table 1）
  第 15 位  3 → 2   懷疑感染，又符合三項全身性發炎反應的條件（Table 4）
  第 22 位  4 → 5   慢性的周邊痛，中度（Table 5）
第 17 位有脫水徵象又心跳偏快，判第 2 級或第 3 級都說得通，維持第 3 級。

short 是同一位病患的極短主訴，寫法參考真實檔案（多半只有一兩個詞），搭配「沒有血氧」使用。"""
import json, os
K = ["ktas", "age", "sex", "arrival", "injury", "complaint", "mental", "pain", "sbp", "dbp", "hr", "rr", "temp", "spo2"]
C = [
 (1, 67, "male", "ambulance", "no", "cardiac arrest, CPR in progress", "unresponsive", None, None, None, None, None, None, None),
 (1, 34, "male", "ambulance", "yes", "multiple injuries after a fall from a height", "responds to pain", None, 70, 40, 138, 34, 35.6, 84),
 (1, 58, "female", "ambulance", "no", "severe shortness of breath, cannot speak", "responds to voice", 0, 172, 98, 140, 40, 36.9, 76),
 (1, 22, "male", "ambulance", "no", "throat swelling after eating peanuts", "responds to voice", 0, 68, 38, 146, 32, 36.7, 82),
 (1, 45, "female", "ambulance", "no", "continuous seizure for 20 minutes", "unresponsive", None, 160, 94, 130, 28, 37.6, 86),
 (1, 73, "male", "ambulance", "no", "fever and unresponsiveness", "responds to pain", None, 62, 35, 134, 36, 39.8, 83),
 (2, 61, "male", "ambulance", "no", "crushing chest pain with cold sweat", "alert", 8, 148, 90, 104, 22, 36.6, 96),
 (2, 70, "female", "ambulance", "no", "sudden right side weakness and slurred speech", "alert", 0, 182, 100, 88, 18, 36.7, 97),
 (2, 29, "female", "private car", "no", "sudden worst headache of life", "alert", 9, 150, 92, 96, 18, 36.8, 98),
 (2, 48, "male", "ambulance", "no", "vomiting blood", "alert", 0, 98, 60, 118, 22, 36.5, 97),
 (1, 25, "male", "private car", "no", "severe asthma attack, speaks in single words", "alert", 0, 138, 84, 126, 30, 36.9, 91),
 (2, 80, "male", "ambulance", "no", "fever and new confusion", "responds to voice", 0, 104, 60, 112, 26, 39.1, 93),
 (3, 35, "female", "walk-in", "no", "right lower abdominal pain since this morning", "alert", 6, 118, 74, 92, 18, 37.8, 99),
 (3, 52, "male", "private car", "no", "left flank pain, history of kidney stones", "alert", 7, 140, 88, 90, 20, 36.7, 98),
 (2, 67, "female", "private car", "no", "cough, fever and mild shortness of breath", "alert", 0, 132, 78, 102, 22, 38.6, 94),
 (3, 44, "male", "walk-in", "no", "black stool for two days", "alert", 0, 122, 76, 96, 18, 36.6, 98),
 (3, 19, "male", "walk-in", "no", "repeated vomiting and diarrhea, signs of dehydration", "alert", 4, 110, 70, 104, 18, 37.5, 99),
 (3, 72, "female", "ambulance", "yes", "deformed wrist after a fall", "alert", 8, 150, 84, 94, 18, 36.5, 98),
 (4, 28, "male", "walk-in", "yes", "twisted ankle, able to walk", "alert", 4, 124, 78, 76, 16, 36.6, 99),
 (4, 31, "female", "walk-in", "no", "burning on urination", "alert", 2, 116, 72, 78, 16, 36.8, 99),
 (4, 40, "male", "walk-in", "yes", "finger laceration, bleeding controlled", "alert", 3, 128, 80, 80, 16, 36.6, 99),
 (5, 55, "female", "private car", "no", "chronic low back pain, a little worse this week", "alert", 5, 130, 82, 74, 16, 36.5, 98),
 (4, 23, "female", "walk-in", "no", "earache for one day", "alert", 3, 112, 70, 76, 16, 36.9, 99),
 (4, 37, "male", "walk-in", "yes", "foreign body sensation in the eye", "alert", 3, 122, 78, 72, 16, 36.5, 99),
 (5, 30, "female", "walk-in", "no", "mild sore throat", "alert", 1, 114, 72, 70, 14, 36.6, 99),
 (5, 46, "male", "walk-in", "no", "ran out of blood pressure medicine, no symptoms", "alert", 0, 134, 84, 72, 16, 36.4, 99),
 (5, 26, "male", "walk-in", "no", "suture removal, wound healed", "alert", 0, 120, 76, 68, 14, 36.5, 99),
 (5, 33, "female", "walk-in", "no", "insect bite with mild itching", "alert", 0, 116, 74, 70, 14, 36.6, 99),
 (5, 60, "male", "walk-in", "no", "knee pain unchanged for months", "alert", 2, 132, 82, 74, 16, 36.5, 98),
 (5, 21, "female", "walk-in", "yes", "small scrape on the elbow", "alert", 1, 112, 70, 72, 14, 36.6, 99),
]
SHORT = ["cardiac arrest", "multiple trauma", "dyspnea", "throat swelling", "seizure", "fever", "chest pain", "rt. side weakness", "headache",
         "hematemesis", "dyspnea", "fever", "rlq pain", "lt. flank pain", "cough", "melena", "vomiting", "wrist injury", "ankle injury", "dysuria",
         "finger laceration", "low back pain", "ear pain", "ocular pain", "throat pain", "prescription", "stitch out", "insect bite", "knee pain", "abrasion"]
rows = [dict(zip(K, c), short=s) for c, s in zip(C, SHORT)]
assert len(rows) == len(SHORT) == 30 and [sum(r["ktas"] == g for r in rows) for g in range(1, 6)] == [7, 6, 5, 5, 7]
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases30.json")
json.dump(rows, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(rows), "cases written")
