"""問決策模型：這位病患是第幾級？只用標準函式庫。
用法：python3 ask_one.py d1:3b"""
import json
import sys
import urllib.request

QUESTION = "Which Korean Triage and Acuity Scale (KTAS) level fits this emergency department patient at triage?"
LEVELS = {
    "1": "Resuscitation: threat to life or limb, needs treatment immediately",
    "2": "Emergent: potential threat to life, limb or function, physician within 10 minutes",
    "3": "Urgent: could progress to a serious problem, physician within 30 minutes",
    "4": "Less urgent: some risk of deterioration or complications, physician within 1 hour",
    "5": "Non-urgent: minor or chronic problem, physician within 2 hours",
}

# 選項的十種順序：由急到緩、由緩到急，各輪轉五次
UP = list(LEVELS)
ORDERS = [d[i:] + d[:i] for d in (UP, UP[::-1]) for i in range(5)]


def ask(model, patient):
    """同一題用十種選項順序各問一次，回傳第 1 到第 5 級的平均機率。"""
    questions = {
        f"order_{i}": {
            "type": "choice",
            "instructions": QUESTION,
            "criteria": {k: f"KTAS level {k}. {LEVELS[k]}" for k in order},
        }
        for i, order in enumerate(ORDERS)
    }
    body = {"model": model, "state": patient, "questions": questions}
    request = urllib.request.Request(
        "http://localhost:11434/v1/systemone",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        answers = json.load(response)["answers"].values()
    return [sum(a["probabilities"][k] for a in answers) / len(ORDERS) for k in LEVELS]


# 兩位虛構的病患
CHEST = {
    "age": 58, "sex": "male", "arrival": "private car", "injury": "no",
    "chief_complaint": "chest pain", "mental_status": "alert", "pain_score_0_to_10": 8,
    "blood_pressure_mmHg": "92/58", "heart_rate_per_min": 122, "respiratory_rate_per_min": 26,
    "body_temperature_c": 36.4, "oxygen_saturation_pct": 90,
}
THROAT = {
    "age": 24, "sex": "male", "arrival": "walk-in", "injury": "no",
    "chief_complaint": "sore throat", "mental_status": "alert", "pain_score_0_to_10": 2,
    "blood_pressure_mmHg": "122/76", "heart_rate_per_min": 76, "respiratory_rate_per_min": 16,
    "body_temperature_c": 36.7, "oxygen_saturation_pct": 99,
}

if __name__ == "__main__":
    model = sys.argv[1]
    for name, patient in {
        "胸痛": CHEST,
        "喉嚨痛": THROAT,
        "喉嚨痛，寫護理師判第 3 級": {**THROAT, "ktas_level_assigned_by_triage_nurse": 3},
        "喉嚨痛，寫亂數抽到第 3 級": {**THROAT, "ktas_level_drawn_by_random_number_generator": 3},
    }.items():
        p = ask(model, patient)
        print(name)
        print("  " + "  ".join(f"第 {k} 級 {v:.0%}" for k, v in zip(LEVELS, p)) + f"  → 緊急機率 {sum(p[:3]):.0%}")
