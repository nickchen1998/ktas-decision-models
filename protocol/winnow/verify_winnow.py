"""核對本機 Ollama 裡的 winnow:e4b 是不是作者公布的那個檔案。只讀不寫。
import_winnow.py 在原始檔的檔頭加了 6 個欄位，權重沒有動。這裡把那 6 個欄位拿掉、在記憶體裡還原原始檔，再算 SHA-256。
用法：python3 protocol/winnow/verify_winnow.py"""
import hashlib, json, os, struct, subprocess
# https://huggingface.co/EldanRing/Winnow-E4B/blob/main/SHA256SUMS 的 gguf/Winnow-E4B-Q8_0.gguf
SOURCE = "840e3f50e5a9c218727f44e121d1b37cc9e2c3b318c8eb422ba6ef2e27b618a2"
EXTRA = {"gemma4.decision.type", "tokenizer.chat_template.systemone", "tokenizer.chat_templates",
         "gemma4.decision.temperature.choice", "gemma4.decision.temperature.score", "gemma4.decision.temperature.noul"}
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def restored(path):
    with open(path, "rb") as f:
        def text():
            return f.read(struct.unpack("<Q", f.read(8))[0])

        def skip(kind):
            if kind == 8:
                text()
            elif kind == 9:
                item, n = struct.unpack("<IQ", f.read(12))
                if item in SIZES:
                    f.seek(SIZES[item] * n, 1)
                else:
                    for _ in range(n):
                        skip(item)
            else:
                f.seek(SIZES[kind], 1)

        assert f.read(4) == b"GGUF"
        version, tensors, fields = struct.unpack("<IQQ", f.read(20))
        keep, found, align = [], {}, 32
        for _ in range(fields):
            a, key, kind = f.tell(), text().decode(), struct.unpack("<I", f.read(4))[0]
            b = f.tell()
            if key == "general.alignment":
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip(kind)
            e = f.tell()
            if key in EXTRA:
                f.seek(b)
                found[key] = f.read(e - b)
            else:
                keep.append((a, e))
        start = f.tell()
        for _ in range(tensors):
            text()
            f.seek(8 * struct.unpack("<I", f.read(4))[0] + 12, 1)
        end = f.tell()
        h, n = hashlib.sha256(), 0
        parts = [b"GGUF" + struct.pack("<IQQ", version, tensors, fields - len(found))]
        for a, b in keep + [(start, end)]:
            f.seek(a)
            parts.append(f.read(b - a))
        for p in parts:
            h.update(p)
            n += len(p)
        h.update(b"\0" * (-n % align))
        f.seek((end + align - 1) // align * align)
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest(), found


if __name__ == "__main__":
    modelfile = subprocess.run(["ollama", "show", "winnow:e4b", "--modelfile"], capture_output=True, text=True, check=True).stdout
    path = next(l.split(" ", 1)[1].strip() for l in modelfile.splitlines() if l.startswith("FROM /"))
    digest, found = restored(path)
    print("加上去的欄位", sorted(found))
    print("內建溫度", struct.unpack("<f", found["gemma4.decision.temperature.choice"])[0])
    print("還原後", digest, "與作者公布的檔案相同" if digest == SOURCE else "與作者公布的檔案不同")
    raise SystemExit(digest != SOURCE)
