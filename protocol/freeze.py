"""封存：記下題目、程式、第三章全文、公開資料與模型的雜湊值，再請第三方蓋上時間戳記。
用法：python3 protocol/freeze.py          第一次執行，寫入 protocol/FROZEN.txt（已經封存過就不會覆蓋）
      python3 protocol/freeze.py stamp    把 FROZEN.txt 的雜湊值送給 DigiCert 的時間戳記服務（RFC 3161），回覆存成 FROZEN.tsr。只送雜湊值，不送內容
      python3 protocol/freeze.py check    核對檔案有沒有事後更動，並驗證時間戳記"""
import hashlib, os, subprocess, sys, time, urllib.request
H = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(H, "src"))
OUT = os.path.join(H, "protocol", "FROZEN.txt")
TSQ, TSR = OUT[:-3] + "tsq", OUT[:-3] + "tsr"
TSA = "http://timestamp.digicert.com"
ROOTS = "/etc/ssl/cert.pem"                       # 系統內建的根憑證，用來確認戳記是 DigiCert 簽的
MODELS = ["winnow:e4b", "d1:3b", "gemma4:e4b-it-q8_0"]
# Ollama 模型庫清單檔的雜湊值就是識別碼，還沒下載完也查得到
REGISTRY = {"gemma4:e4b-it-q8_0": "3721c8128dc2e6cabed512039c22f63629c0ad6786b0fc852a9e4da47a6953f3"}


def files():
    for d in ("src", "protocol", "data"):
        for root, dirs, names in os.walk(os.path.join(H, d)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for n in sorted(names):
                p = os.path.join(root, n)
                if not n.startswith((".", "FROZEN.")):
                    yield os.path.relpath(p, H)


def sha(p):
    return hashlib.sha256(open(os.path.join(H, p), "rb").read()).hexdigest()


def openssl(*a):
    return subprocess.run(["openssl", "ts", *a], capture_output=True, text=True)


def stamp():
    if os.path.exists(TSR):
        sys.exit("已經有時間戳記，不會覆蓋")
    openssl("-query", "-data", OUT, "-sha256", "-cert", "-out", TSQ).check_returncode()
    q = urllib.request.Request(TSA, open(TSQ, "rb").read(), {"Content-Type": "application/timestamp-query"})
    open(TSR, "wb").write(urllib.request.urlopen(q, timeout=60).read())
    verify()


def verify():
    r = openssl("-verify", "-data", OUT, "-in", TSR, "-CAfile", ROOTS)
    t = [l.strip() for l in openssl("-reply", "-in", TSR, "-text").stdout.splitlines() if "Time stamp" in l]
    print("時間戳記", "有效" if r.returncode == 0 else "無效：" + r.stderr[-300:], *t)
    return r.returncode


if __name__ == "__main__":
    if "stamp" in sys.argv:
        sys.exit(stamp())
    if "check" in sys.argv:
        old = dict(reversed(l.split("  ", 1)) for l in open(OUT, encoding="utf-8").read().splitlines() if len(l.split("  ", 1)[0]) == 64 and not l.startswith("#"))
        now = {p: sha(p) for p in files()}
        diff = [p for p in sorted(set(old) | set(now)) if old.get(p) != now.get(p)]
        print("全部相同，共", len(old), "個檔案" if not diff else "個檔案，以下有出入：", *diff, sep="\n" if diff else " ")
        sys.exit(bool(diff) or bool(os.path.exists(TSR) and verify()))
    if os.path.exists(OUT):
        sys.exit("已經封存過，不會覆蓋：" + OUT)
    used = [f for f in os.listdir(os.path.join(H, "outputs")) if not f.startswith(".")]
    if used:
        sys.exit("outputs 裡已經有模型輸出，封存失去意義：" + ", ".join(used))
    if not os.path.exists(os.path.join(H, "protocol", "chapter3.md")):
        sys.exit("還沒放進第三章全文 protocol/chapter3.md")
    from systemone import versions
    v = versions(MODELS)
    for n, d in REGISTRY.items():
        assert v["models"][n] in (None, d), (n, v["models"][n])
        v["models"][n] = d
    assert all(v["models"].values()), v
    L = ["# 封存紀錄", "# 時間 " + time.strftime("%Y-%m-%d %H:%M:%S %z"), "# Ollama " + v["ollama"]] + [f"# 模型 {n}  {d}" for n, d in v["models"].items()] + ["# 以下是每個檔案的 SHA-256"]
    L += [f"{sha(p)}  {p}" for p in files()]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:7]), "\n共", len(L) - 7, "個檔案")
