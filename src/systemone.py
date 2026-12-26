"""呼叫本機 Ollama 的 /v1/systemone。只用標準函式庫。"""
import json, time, urllib.request
URL = "http://localhost:11434"


def post(path, body, timeout=300, tries=3):
    data = json.dumps(body, ensure_ascii=False).encode()
    for t in range(tries):
        try:
            r = urllib.request.Request(URL + path, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=timeout) as f:
                return json.load(f)
        except Exception as e:                                   # noqa: BLE001 逾時或連線中斷就再試一次
            if t == tries - 1:
                raise
            print("retry:", repr(e)[:120], flush=True)
            time.sleep(3)


def ask(model, state, questions):
    return post("/v1/systemone", {"model": model, "state": state, "questions": questions, "keep_alive": "30m"})["answers"]


def get(path):
    with urllib.request.urlopen(URL + path, timeout=30) as f:
        return json.load(f)


def versions(names):
    tags = {m["name"]: m["digest"] for m in get("/api/tags")["models"]}
    return {"ollama": get("/api/version")["version"], "models": {n: tags.get(n) for n in names}}
