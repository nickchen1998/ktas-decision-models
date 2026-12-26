# 《決策模型能不能當急診檢傷的「第二雙眼睛」？》實驗程式碼

這裡收錄論文的實驗程式、公開資料、模型的逐筆回答和計算結果。

急診護理師把 586 位病患判為不緊急，專家重看病歷後，認為其中 78 位其實緊急。這個實驗請兩個能在自己電腦上執行的決策模型 Winnow-E4B 和 d1-3B 讀同一批病歷，看它們能不能把這 78 位找出來。兩個模型都沒有通過事先訂好的三關檢定。

所有模型都在本機的 [Ollama](https://ollama.com/) 執行，病歷不會離開這台電腦。

## 資料夾

| 位置 | 內容 |
| --- | --- |
| `data/plos/` | Moon 等人（2019）公開的兩個附錄，© 2019 Moon et al.，CC BY 4.0，[原始頁面](https://doi.org/10.1371/journal.pone.0216972) |
| `data/records.json` | 由附錄 S1 轉出的 1,267 筆紀錄，其中 5 組重複輸入，`src/data.py` 讀取時各留一筆，剩 1,262 筆 |
| `protocol/` | 封存前的東西：論文第三章全文（節次是封存時的寫法，3.5 節就是論文的第三章第五節）、30 位虛構病患、示範例子、檢定力模擬、Winnow 的匯入程式，以及封存紀錄 `FROZEN.txt` 和時間戳記 `FROZEN.tsr` |
| `src/` | 題目、呼叫模型、計分與統計 |
| `outputs/` | 每個模型對每位病患的原始回答 |
| `results/` | 論文第四章引用的數字。`results.json` 和 `describe.json` 由封存的程式算出，`posthoc.json` 是看過結果以後才算的 |
| `posthoc/` | 事後分析，不在封存的計畫裡。第四章第九節全部，以及其他各節標明「事後」的數字，都由這裡算出 |
| `article/` | 寫給一般讀者的文章 `ithelp.md`、五張圖和畫圖程式，以及示範怎麼問決策模型的 `ask_one.py` |

## 重跑

需要 [uv](https://docs.astral.sh/uv/) 和 Ollama 0.40.25，並先備妥三個模型。`d1:3b`、`gemma4:e4b-it-q8_0` 可以直接用 `ollama pull` 取得，`winnow:e4b` 不在 Ollama 的模型庫，要用 `protocol/winnow/import_winnow.py` 匯入。

以下指令都在專案根目錄執行，套件版本固定在 `protocol/requirements.txt`。

```bash
python3 protocol/freeze.py check          # 核對題目、程式和資料有沒有改過，並驗證時間戳記

python3 src/run_models.py d1:3b main      # 中斷後重跑會接著做
python3 src/run_models.py winnow:e4b main
python3 src/run_gemma.py main
python3 src/run_models.py d1:3b rest
python3 src/run_models.py winnow:e4b rest
python3 src/run_models.py d1:3b repeat
python3 src/run_models.py winnow:e4b repeat

uv run --with-requirements protocol/requirements.txt python src/memory_test.py pick winnow:e4b
uv run --with-requirements protocol/requirements.txt python src/memory_test.py pick d1:3b
uv run --with-requirements protocol/requirements.txt python src/memory_test.py pick gemma4:e4b-it-q8_0
uv run --with-requirements protocol/requirements.txt python src/memory_test.py next

uv run --with-requirements protocol/requirements.txt python src/analyse.py
uv run --with-requirements protocol/requirements.txt python src/describe.py
uv run --with-requirements protocol/requirements.txt python posthoc/posthoc.py   # 事後分析，約 90 秒
```

macOS 內建的 LibreSSL 不會自己找出中繼憑證，`freeze.py check` 會因此顯示「時間戳記 無效」。可以先 `brew install openssl`，或改用下面三行驗證，出現 `Verification: OK` 就是有效。Linux 請把 `/etc/ssl/cert.pem` 換成 `/etc/ssl/certs/ca-certificates.crt`。

```bash
openssl ts -reply -in protocol/FROZEN.tsr -token_out -out /tmp/frozen.der
openssl pkcs7 -inform DER -in /tmp/frozen.der -print_certs -out /tmp/frozen.pem
openssl ts -verify -data protocol/FROZEN.txt -in protocol/FROZEN.tsr -CAfile /etc/ssl/cert.pem -untrusted /tmp/frozen.pem
```

`outputs/` 已經放了當時的回答，只想核對數字的話，跳過前面的模型，從 `analyse.py` 開始跑就好。要重新問一次模型，得先把 `outputs/` 清空，不然程式會認為已經做完。

只檢查計分和統計程式（用造出來的假資料，不碰病歷）：

```bash
uv run --with-requirements protocol/requirements.txt python src/test_metrics.py
uv run --with-requirements protocol/requirements.txt python src/test_stats.py
```

## 使用前請注意

- 這是研究用的程式，不能拿來判斷真實病患有多急。
- `src/`、`protocol/` 和 `data/` 在模型讀到真實病歷以前就封存了，動到任何一個檔案，`freeze.py check` 都會列出來。想試別的做法，請另外開資料夾。
- 封存的計畫照學位論文的格式寫，所以提到口試。這是筆者個人的研究，不是學位論文。
- `protocol/cases30.json` 的 30 位病患是虛構的，級數依公開的 CTAS 手冊擬定，沒有經過具備 KTAS 資格的人確認。
- 這裡沒有放模型權重，請自行下載並遵守各模型的授權。

## 授權

| 項目 | 授權 | 說明 |
| --- | --- | --- |
| 病患資料（`data/`） | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Moon, S.-H., Shim, J. L., Park, K.-S., & Park, C.-S. (2019). Triage accuracy and causes of mistriage using the Korean Triage and Acuity Scale. *PLOS ONE, 14*(9), e0216972. https://doi.org/10.1371/journal.pone.0216972 。`records.json` 只留要用的欄位，並把代碼換成文字 |
| 模型 [Winnow-E4B](https://huggingface.co/EldanRing/Winnow-E4B) | Apache License 2.0 | `import_winnow.py` 的提問模板取自 [winnow-inference](https://github.com/EldanRing/winnow-inference)（MIT，授權全文在 `licenses/winnow-inference.txt`） |
| 模型 [d1-3B](https://huggingface.co/LiquidAI/d1-3B) | LFM Open License v1.0 | 年營收（含關係企業）達 1,000 萬美元的機構不能商用 |
| 模型 [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) | Apache License 2.0 | 對照用 |
