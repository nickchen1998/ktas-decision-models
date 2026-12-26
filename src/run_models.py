"""把病歷送進決策模型，逐筆寫入 outputs/<模型>.jsonl。中斷後重跑會接著做。
用法：python3 src/run_models.py winnow:e4b main|rest|repeat [--limit N]
main    主要題目，十種選項順序，護理師判第 3～5 級的病患都問
rest    其餘題目，只問護理師判第 4、5 級的病患
repeat  前 50 位病患的主要題目再問兩次，看輸出會不會變"""
import json, os, sys, time
from questions import AUDIT, MAIN, PAIN_RULE, REWORDED, TWO, many, score, state, state_in_words, with_nurse, with_random
from systemone import ask, versions
from data import load, perturbed
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def batches(r, part):
    """回傳 [(這一組的名稱, 病患資料, 題目)]。同一份病患資料的題目一次送出，每一題仍然各自作答。"""
    s = state(r)
    if part == "main":
        return [("base", s, many("main", MAIN))]
    if part == "repeat":
        return [("repeat1", s, many("main", MAIN)), ("repeat2", s, many("main", MAIN))]
    worded = {k: v for i, t in enumerate(REWORDED, 1) for k, v in many(f"word{i}", t, TWO).items()}
    two = many("main", MAIN, TWO)
    return [("worded", s, {**worded, "score_f": score(MAIN), "score_r": score(MAIN, True)}),
            ("pain", s, many("main", MAIN + PAIN_RULE)),
            ("nurse", with_nurse(s, r["nurse"]), many("main", MAIN)),
            ("audit", with_nurse(s, r["nurse"]), {"audit": {"type": "noul", "instructions": AUDIT}}),
            ("nurse3", with_nurse(s, 3), two), ("nurse5", with_nurse(s, 5), two),
            ("random3", with_random(s, 3), two), ("random5", with_random(s, 5), two),
            ("words", state_in_words(r), two), ("perturbed", state(perturbed(r)), two)]


def main():
    model, part = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    if not all(os.path.exists(os.path.join(H, "protocol", f)) for f in ("FROZEN.txt", "FROZEN.tsr")):
        sys.exit("還沒封存或還沒蓋時間戳記，不能把真實病歷交給模型")
    rows = [r for r in load() if r["nurse"] >= (3 if part == "main" else 4)]
    rows.sort(key=lambda r: (r["nurse"] == 3, r["id"]))               # 先問主要名單的病患
    rows = rows[:50 if part == "repeat" else limit]
    path = os.path.join(H, "outputs", model.replace(":", "_") + ".jsonl")
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = {(o["id"], o["batch"]) for o in map(json.loads, f)}
    v = versions([model])
    t0, n = time.time(), 0
    with open(path, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            for name, s, q in batches(r, part):
                if (r["id"], name) in done:
                    continue
                a = ask(model, s, q)
                n += len(q)
                f.write(json.dumps({"id": r["id"], "batch": name, "answers": a, "digest": v["models"][model][:12], "ollama": v["ollama"], "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, ensure_ascii=False) + "\n")
                f.flush()
            if (i + 1) % 100 == 0:
                print(f"{model} {part} {i + 1}/{len(rows)} 筆, {n} 題, {time.time() - t0:.0f} 秒", flush=True)
    print(f"{model} {part} 完成：{len(rows)} 筆, 本次 {n} 題, {time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
