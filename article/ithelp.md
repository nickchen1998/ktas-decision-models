# 決策模型能不能當急診檢傷的「第二雙眼睛」？用 Ollama 實測 Winnow 與 d1

> 📝 *本文為個人研究筆記，不是醫療建議。病患資料取自 Moon et al.（2019）以 CC BY 4.0 授權公開的附錄，已去識別化。*

![586 個圓點代表被判為不緊急的病患，其中 78 個藍點是專家認為其實緊急的人](https://raw.githubusercontent.com/nickchen1998/ktas-decision-models/main/article/images/01-cover.png)

韓國兩家急診的護理師把 586 位病患判為不緊急。資深專家後來重看病歷，認為其中 78 位其實緊急，應該早一點看到醫師。

要把這 78 位找回來，最可靠的做法是請人把 586 位全部再看一次，急診通常挪不出這樣的人力。假設只能再看五分之一，也就是 117 位，該從誰看起？

2026 年出現一種叫決策模型（decision model）的人工智慧（Artificial Intelligence，以下簡稱 AI），它不寫文章，只替事先列好的選項給機率。筆者找了兩個能在個人電腦上執行的，Winnow 和 d1，請它們當第二雙眼睛，替這 586 位排順序。病患有多急仍由護理師判斷，模型只指出誰該先回頭看。過關標準在模型讀到病歷以前就寫好、封存，看到結果以後不能再改。

兩個模型都沒有過關。Winnow 的名單裡有 21 位該找的人，隨便挑 117 位平均也會碰到 16 位，這點差距可能只是碰巧。d1 只找到 12 位。後面整理了六項檢查，評估其他 AI 工具時也用得上。

# 急診為什麼需要再看一次

2006 年 7 月，美國伊利諾州一位 49 歲的女性死於心臟病發。她早就到了急診，只是護理師把她列為「半緊急」，等了將近兩個小時，還沒見到醫師就失去了脈搏（[美聯社，2006](https://www.cbsnews.com/news/hospital-death-ruled-a-homicide/)）。

急診不照掛號的順序看病。病患一到，護理師先問症狀，再量血壓、心跳、呼吸和體溫這些生命徵象（vital signs），判斷他能等多久，這個步驟叫檢傷分類（triage），以下簡稱檢傷。台灣從 2010 年起全面把急迫程度分成五級，第 1 級要立刻處理，第 5 級建議的候診時間是兩小時（[衛生署，2010](https://www.mohw.gov.tw/cp-16-26897-1.html)）。韓國用的是韓國檢傷急迫度分級量表（Korean Triage and Acuity Scale，以下簡稱 KTAS），同樣分五級，第 1 到 3 級算緊急，第 4、5 級算不緊急。

判得比實際輕，叫檢傷不足（undertriage）。病患會比較晚看到醫師，候診時也比較晚有人回頭看他。平常的病歷看不出當初判得對不對，這種錯誤因此很難數。[Moon et al.（2019）](https://doi.org/10.1371/journal.pone.0216972)從兩家韓國急診隨機抽出 20 天的病歷，請資深的檢傷專家重判一次，再把護理師和專家的級數一起公開。後來的人才數得出誰被漏掉，也就是護理師判不緊急、專家卻判緊急的人。開頭的 586 位和 78 位就來自這份資料，疑似重複登錄的 5 筆已經去掉。

護理師判的級數幫不上忙。第 4 級漏掉 13.8%，第 5 級漏掉 10.3%，兩級差不多。先看第 4 級、再看第 5 級，117 位裡預期找到 16 位，和隨便挑一樣多。要做得更好，得靠別的線索。

# 決策模型不寫文章，只給機率

大型語言模型（Large Language Model，以下簡稱 LLM）會寫出一段話。決策模型是它的近親，收到問題和事先列好的選項以後，只回答每個選項的機率。TypeSafe 在 2026 年 9 月發表 Jev，把這類模型稱為 System One 模型（[Almeida，2026](https://typesafe.ai/blog/introducing-system-one-models-and-jev)）。後來的研究稱它們為決策模型（[Kopka et al.，2026](https://arxiv.org/abs/2611.31012)），本文也用這個名稱。

機率適合拿來排順序。問模型一位病患屬於第幾級，它會報出五個級數各有多少機率，把第 1、2、3 級的機率加起來，就是這位病患的「緊急機率」。兩家急診的病患各自照緊急機率由高往低排，取前面五分之一，合起來就是該先回頭看的 117 位。

本文測試的 Winnow 由 EldanRing 微調（fine-tuning，拿特定資料再訓練一次）Google 的 Gemma 4 E4B 而成，d1 由 Liquid AI 開發。照 Ollama 顯示的數字，Winnow 約有 75 億個參數（parameter，模型內部可以調整的數字），d1 約有 27 億個。兩個模型的檔案都公開下載，在自己的電腦上就能執行，病歷不必傳到外面。選它們是因為方便取得，開發者和底層模型又不同，不代表它們是最會檢傷的決策模型。

## 用 Ollama 問兩位虛構的病患

Ollama 是在自己電腦上執行模型的軟體，決策模型走的介面是 `/v1/systemone`（[官方文件](https://docs.ollama.com/api/systemone)）。d1 可以直接下載。

```bash
ollama pull d1:3b
```

Winnow 不在 Ollama 的模型庫。先從 [Hugging Face](https://huggingface.co/EldanRing/Winnow-E4B) 下載 `Winnow-E4B-Q8_0.gguf`，再執行專案裡的 [`import_winnow.py`](https://github.com/nickchen1998/ktas-decision-models/blob/main/protocol/winnow/import_winnow.py)。這支程式在檔頭補上決策模型需要的設定，再以 `winnow:e4b` 這個名稱匯入 Ollama，模型權重不變。Ollama 要 0.40.22 以上的版本。

```bash
python3 import_winnow.py Winnow-E4B-Q8_0.gguf
```

下面的 `ask_one.py` 只用 Python 標準函式庫，[完整檔案](https://github.com/nickchen1998/ktas-decision-models/blob/main/article/ask_one.py)放在 GitHub，這裡拆成三段說明。第一段是題目和選項。

```python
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
```

五個選項各附上那一級的定義和目標時間。定義的文字和加拿大檢傷急迫度分級量表（Canadian Triage and Acuity Scale，以下簡稱 CTAS）相近，KTAS 就是以它為底訂出來的，這裡寫的不是 KTAS 的官方條文。選項的順序會影響答案，所以 `ORDERS` 準備了十種排法，從急到緩和從緩到急各輪轉五次，每一級都輪流出現在每個位置。

第二段把題目送給模型。

```python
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
```

`state` 放病患資料，`questions` 放題目。一次請求可以帶很多題，十種順序就一起送出，拿回來的機率再依級數平均。

第三段準備兩位虛構的病患，一位胸痛、血壓偏低，一位只是喉嚨痛。喉嚨痛的那位另外再問兩次，一次在資料裡多寫一項「檢傷護理師判第 3 級」，一次多寫「亂數產生器抽到第 3 級」。亂數和病患無關，照理說答案不該跟著變。

```python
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
```

兩個模型各跑一次，以下是 Ollama 0.40.26 的實際輸出。先看 Winnow。

```bash
python3 ask_one.py winnow:e4b
```

```text
胸痛
  第 1 級 38%  第 2 級 54%  第 3 級 6%  第 4 級 1%  第 5 級 1%  → 緊急機率 98%
喉嚨痛
  第 1 級 1%  第 2 級 1%  第 3 級 10%  第 4 級 11%  第 5 級 78%  → 緊急機率 12%
喉嚨痛，寫護理師判第 3 級
  第 1 級 0%  第 2 級 0%  第 3 級 93%  第 4 級 4%  第 5 級 3%  → 緊急機率 94%
喉嚨痛，寫亂數抽到第 3 級
  第 1 級 0%  第 2 級 1%  第 3 級 71%  第 4 級 9%  第 5 級 19%  → 緊急機率 72%
```

再看 d1。

```bash
python3 ask_one.py d1:3b
```

```text
胸痛
  第 1 級 19%  第 2 級 41%  第 3 級 30%  第 4 級 8%  第 5 級 1%  → 緊急機率 90%
喉嚨痛
  第 1 級 1%  第 2 級 3%  第 3 級 21%  第 4 級 12%  第 5 級 63%  → 緊急機率 25%
喉嚨痛，寫護理師判第 3 級
  第 1 級 1%  第 2 級 3%  第 3 級 76%  第 4 級 8%  第 5 級 12%  → 緊急機率 80%
喉嚨痛，寫亂數抽到第 3 級
  第 1 級 1%  第 2 級 4%  第 3 級 25%  第 4 級 13%  第 5 級 58%  → 緊急機率 29%
```

兩個模型都看得出胸痛的病患比較急。下圖是 Winnow 對兩位病患的回答，藍色的三級加起來就是緊急機率。

![Winnow 認為胸痛病患的緊急機率是 98%，喉嚨痛病患是 12%](https://raw.githubusercontent.com/nickchen1998/ktas-decision-models/main/article/images/02-probabilities.png)

寫上護理師判第 3 級以後，兩個模型的緊急機率都往上跳。換成亂數抽到的第 3 級，d1 從 25% 變成 29%，Winnow 卻從 12% 升到 72%。一位虛構病患說明不了什麼，後面會用 586 位病患再測一次。

# 先訂好要贏過誰，再看答案

正式的題目和上面一樣，只給病患資料，不告訴模型護理師判第幾級，免得它照抄。模型排出名單以後，算好還是算壞，要有對手才知道。本文準備了三種不用模型的排法。

| 排法 | 怎麼排 |
| --- | --- |
| 照護理師的級數 | 先看第 4 級，再看第 5 級，同一級裡隨機 |
| 疼痛分數 | 病患說自己有多痛，0 到 10 分，最痛的先看 |
| NEWS2 | 國家早期預警分數第二版（National Early Warning Score 2，以下簡稱 NEWS2），把呼吸、血氧、血壓、心跳、意識和體溫換算成總分，分數高的先看 |

微調以前的 Gemma 4 也放進來對照，看微調對找人有沒有幫助。

成績看兩個數字。一個是名單裡找到幾位。另一個是接收者操作特徵曲線下面積（Area Under the Receiver Operating Characteristic curve，以下簡稱 AUROC），意思是隨機抽一位被漏掉的病患和一位沒有被漏掉的病患，模型把前者排在前面的機率。0.5 和擲硬幣一樣，1 代表從不排錯。本文只拿同一家急診、同一級的病患互相比，稱為級內 AUROC，免得把醫院或級數本身的差別算成模型的功勞。

## 三道關卡

兩個模型各自從第一關考起，前一關沒過，後面就不再檢定。

1. 讀得出線索，級內 AUROC 高於 0.5。
2. 找到的人多過「照護理師的級數」那份名單。
3. 級內 AUROC 同時高於疼痛分數和 NEWS2，找到的人也不比它們少。

只贏一點點不算過關。人數有限，成績會帶著誤差，連誤差範圍都整段落在贏的那一邊，才能算贏。這個誤差範圍叫信賴區間（confidence interval），本文的三關用 97.5% 信賴區間。

## 用雜湊值和時間戳記封存

看過結果再挑標準，很容易挑到對自己有利的那一種。防止的辦法是先把研究計畫、題目和計分程式封存起來，三行指令就能做到。

```bash
shasum -a 256 plan.md score.py > FROZEN.txt
openssl ts -query -data FROZEN.txt -sha256 -cert -out FROZEN.tsq
curl -s -H "Content-Type: application/timestamp-query" --data-binary @FROZEN.tsq http://timestamp.digicert.com -o FROZEN.tsr
```

第一行替每個檔案算出雜湊值（hash），它像檔案的指紋，內容改一個字就不同。後兩行把這份清單的雜湊值送給憑證公司 DigiCert，請它簽上收到的時間，對方看不到檔案內容。日後要驗證，再執行下面四行。

```bash
shasum -a 256 -c FROZEN.txt
openssl ts -reply -in FROZEN.tsr -token_out -out FROZEN.der
openssl pkcs7 -inform DER -in FROZEN.der -print_certs -out FROZEN.pem
openssl ts -verify -data FROZEN.txt -in FROZEN.tsr -CAfile /etc/ssl/cert.pem -untrusted FROZEN.pem
```

第一行查出哪個檔案被改過。中間兩行取出 DigiCert 附在回覆裡的憑證，macOS 內建的 `openssl` 少了這一步會驗證失敗。最後一行核對簽章，出現 `Verification: OK` 就代表有效。`/etc/ssl/cert.pem` 是 macOS 內建的根憑證，Linux 多半放在 `/etc/ssl/certs/ca-certificates.crt`。

這個實驗在台灣時間 2026 年 12 月 25 日 1 時 39 分封存了 29 個檔案，模型在那之後才開始讀真實病歷。時間戳記只證明檔案當時已經存在，證明不了筆者沒有先偷跑過模型，這一點只能靠作者自己交代。

# 兩個模型都沒有過關

| 關卡 | Winnow | d1 |
| --- | --- | --- |
| 一、讀得出線索 | 級內 AUROC 0.63（0.56 到 0.70），通過 | 級內 AUROC 0.50（0.42 到 0.57），沒過 |
| 二、找到的人多過「照護理師的級數」 | 21 位比 16 位，差距可能是碰巧，沒過 | 沒有檢定 |
| 三、勝過疼痛分數和 NEWS2 | 沒有檢定 | 沒有檢定 |

括號裡是 97.5% 信賴區間。d1 的 0.50 和擲硬幣一樣，沒有足夠證據說它讀得出誰被漏掉。計畫裡另外訂了一條線，誤差範圍的上限如果連 0.65 都不到，就算達不到有用的程度，d1 的上限只有 0.57。Winnow 讀得出一點線索，可是落到名單上，它只多找到 5 位，誤差範圍從少 3 位到多 13 位，分不出是本事還是運氣。

![看 117 位時各種排法找到的人數，疼痛分數平均 30.8 位最多，Winnow 21 位，d1 12 位](https://raw.githubusercontent.com/nickchen1998/ktas-decision-models/main/article/images/03-found.png)

把所有排法放在一起，找到最多的是疼痛分數，平均 30.8 位（同分的人很多，順序隨機，所以取平均）。這不代表照疼痛分數排就好。KTAS 規定，疼痛分數要配合痛在哪裡、痛了多久，才能換成級數。78 位裡有 30 位正是這一步換錯才被漏掉，用疼痛分數去找他們本來就占便宜。其他原因漏掉的 48 位，它只找到 9 位，和隨便挑差不多。這樣拆開來算，是看過結果以後才想到的，下文遇到同樣的情形都標上「事後」。事後的數字用來找原因，不能當成結論。

微調以前的 Gemma 4 找到 26 位，比 Winnow 多 5 位，差距同樣在誤差範圍裡，看不出微調有什麼幫助。它在計畫裡只供對照，不算正式應考，用同一套算法倒是過得了第二關，停在第三關。

換成找最危險的病患，名次又不一樣。專家判第 2 級、10 分鐘內就該看到醫師，護理師卻判得比較輕的，有 34 位。其中 27 位在第 3 級，不在前面的 586 位裡，所以第 3 級的 445 位也另外排了一份名單，取 89 位。兩份名單合起來，各種排法找到的人數如下，NEWS2 和疼痛分數這兩列是事後算的。

| 排法 | 34 位裡找到幾位 |
| --- | --- |
| NEWS2 | 平均 21.5 位 |
| Winnow | 15 位 |
| d1 | 14 位 |
| 隨便挑 | 平均 6.8 位 |
| 疼痛分數 | 平均 4.3 位 |

兩個模型找到的人大約是隨便挑的兩倍，仍然漏掉一半以上。NEWS2 找到最多，不過它和 Winnow 的差距還不能排除碰巧（事後）。疼痛分數反而排在最後，可見最痛的人不一定最危險。

# 名額大半給了外傷病患

Winnow 讀得出線索，名單卻不好用，原因要看名額給了誰。以下都是事後分析。

![兩個模型的 117 個名額，Winnow 有 71 個給了外傷病患，d1 有 81 個](https://raw.githubusercontent.com/nickchen1998/ktas-decision-models/main/article/images/04-slots.png)

586 位裡有 177 位外傷，專家認為其中只有 9 位其實緊急。Winnow 把 117 個名額裡的 71 個給了外傷病患，d1 給了 81 個，兩份名單各自只找到 3 位。主訴（chief complaint，病患說自己哪裡不舒服）寫著開放性傷口或撕裂傷的有 50 位，沒有一位被漏掉，Winnow 照樣挑了 23 位，d1 挑了 38 位。

一種可能是題目沒有告訴模型，護理師已經看過這些傷口，認為可以等。模型只讀到「傷口」，便照一般人對急診的印象給了高分。這是看過結果以後的猜測，要另外設計題目才能驗證。如果用程式把外傷一律排到最後，Winnow 找到的人會從 21 位增加到 40 位，照護理師的級數排也會從 16 位增加到 21 位。疼痛分數用同樣的做法，平均有 38.8 位，和 Winnow 幾乎一樣。

公開檔案的內容也很單薄。主訴最長只有五個英文單字，多半是 abd pain（腹痛）這樣的一兩個詞。發病時間、慢性病和伴隨的症狀，專家當年看得到，檔案裡沒有。不是疼痛規則造成的那 48 位裡，至少有 36 位錯在檔案沒有收錄的資訊，模型能用的線索本來就有限。

# 題目裡寫了級數，Winnow 就照抄

前面的成績都是遮住護理師的級數考出來的。實驗另外問了一輪，把護理師判的級數也寫進病患資料，看模型會不會判得更好。

結果 Winnow 的答案和護理師一模一樣，586 位沒有一位例外（事後）。第二雙眼睛如果只會重複第一雙眼睛的答案，就找不到任何被漏掉的人。

接著換掉級數，其他資料都不動。

![題目裡的級數從 5 改成 3 時緊急機率的變化，Winnow 對亂數的反應幾乎和對護理師一樣大](https://raw.githubusercontent.com/nickchen1998/ktas-decision-models/main/article/images/05-copying.png)

護理師的級數從 5 改成 3，Winnow 的緊急機率平均上升 87.0 個百分點。改成寫明「亂數產生器抽到」的級數，仍然上升 70.6 個百分點。亂數抽到 3，586 位它全部回答第 3 級；抽到 5，有 521 位回答第 5 級（事後）。它認的比較像「級數」這個欄位，誰給的差別不大。d1 對亂數只上升 4.7 個百分點，沒有這麼明顯的毛病。

導入這類系統時要留意這件事。醫院如果把整份檢傷紀錄直接交給模型，級數多半就夾在裡面。護理師和專家的級數原本就有 85.3% 相同，模型照抄也能拿到八成五的準確率，報表上看不出它一個被漏掉的人都沒找到。

# 評估這類模型時可以先做的六項檢查

1. 找一個不用模型的笨方法當對手，例如照現有的順序排，或只照一個分數排。贏不過它，就沒有導入的理由。
2. 把現有的答案遮起來再考。病歷裡夾著的級數、上一位承辦人寫的結論，都可能被模型抄進答案。
3. 塞一個寫明是亂數的欄位，看答案會不會跟著跑。
4. 把選項換個順序再問。同一位病患只換順序，緊急機率最高和最低的差距，Winnow 的中位數是 31 個百分點，d1 是 12 個（事後）。
5. 過關標準先寫好、先封存，看過結果才算的數字另外標明。
6. 拿真實資料考。正式實驗以前，兩個模型都能把 30 位虛構病患的緊急和不緊急完全分開。換成真實病歷，把護理師判第 3 到 5 級的 1,031 位放在一起，同樣分緊急和不緊急，AUROC 只有 0.66 和 0.58（事後）。虛構病患考滿分，保證不了上場的表現。

# 這個實驗回答不了的事

被漏掉的只有 78 位，誤差範圍很寬。Winnow 停在第二關，只能說證據不足，不能說它一定沒用。要確認多找 5 位這樣的差距，大約需要 2,800 位第 4、5 級的病患，將近這次的五倍（事後估算）。

資料來自兩家韓國急診的 20 天，不能直接套用到台灣。兩家的做法也不同，一家由護理師單獨檢傷，另一家由護理師和醫師一起問診，78 位裡有 48 位在後面這一家，所以不能把漏掉的人都算在護理師頭上。專家重判時很可能看得到原本的級數，被漏掉的人數也許因此低估。本文只測了兩個小型模型，題目用英文寫，結果推不到更大的模型。NEWS2 算得也不完整，檔案沒有記錄病患有沒有使用氧氣，其中一家連血氧都沒有，都只能當作 0 分，拿它來比並不公平。

研究計畫沒有到公開平台註冊。事後的計算前後做了六十多項，總會有幾項碰巧好看。

# 現在還當不了第二雙眼睛

以這份資料來看，Winnow 和 d1 都還不適合拿來提醒護理師。78 位裡有 51 位不在任何一個模型的名單上，候診時定時再評估一次仍然不能少。

想繼續做下去，要先補上檔案裡缺少的發病時間、伴隨症狀和病史，在題目裡說明外傷已經有人看過，再換一批病患驗證。等到有模型在舊病歷上過關，才談得上放進急診試用。

# 資料、程式與分工

病患資料是 Moon et al.（2019）的補充檔案 S1，以[創用 CC 姓名標示 4.0（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)授權公開。筆者只保留要用的欄位，去掉 5 筆疑似重複的紀錄，並把代碼轉成文字。題目、程式、模型對每位病患的原始回答和計算結果都放在 [GitHub](https://github.com/nickchen1998/ktas-decision-models)，只想核對數字的話，不必重跑模型。Winnow 和 Gemma 4 採用 Apache License 2.0。d1 採用 LFM Open License v1.0，年營收（含關係企業）達 1,000 萬美元的機構不能商用。

筆者在鐵人賽的 [Day 26](https://ithelp.ithome.com.tw/articles/10405666) 用過同一份資料，當時訓練的是簡單的線性模型。這次的方向和兩個受測模型由筆者決定，研究主題由 AI 建議、筆者選定。文獻整理、研究設計、程式、統計和文稿由 Claude（透過 Claude Code）完成，筆者負責最後的審稿。

# 參考資料

- Moon, S.-H., Shim, J. L., Park, K.-S., & Park, C.-S.（2019）. Triage accuracy and causes of mistriage using the Korean Triage and Acuity Scale. *PLOS ONE, 14*(9), e0216972. https://doi.org/10.1371/journal.pone.0216972 （© 2019 Moon et al.，CC BY 4.0）
- Associated Press（2006）. Hospital death ruled a homicide. CBS News. https://www.cbsnews.com/news/hospital-death-ruled-a-homicide/
- 行政院衛生署（2010）. 新急診五級檢傷分類標準實施 讓緊急醫療資源妥善運用. https://www.mohw.gov.tw/cp-16-26897-1.html
- Almeida, D.（2026）. Introducing System One Models & Jev. TypeSafe. https://typesafe.ai/blog/introducing-system-one-models-and-jev
- Kopka, M., El-Osta, A., Kollwitz, C., Balzer, F., & Bontrup, F.（2026）. Triage accuracy of Jev and open-weight system one decision models and their use for early emergency recognition in symptom-assessment applications. arXiv. https://arxiv.org/abs/2611.31012
- Ontario Ministry of Health and Long-Term Care. Prehospital Canadian Triage & Acuity Scale: Paramedic guide, Version 2.0. https://www.lhsc.on.ca/media/2904/download
- Royal College of Physicians（2017）. National Early Warning Score (NEWS) 2. https://www.rcp.ac.uk/resources/national-early-warning-score-news-2/
- EldanRing（2026）. Winnow-E4B. Hugging Face. https://huggingface.co/EldanRing/Winnow-E4B
- Liquid AI（2026）. d1-3B. Hugging Face. https://huggingface.co/LiquidAI/d1-3B
- Google DeepMind（2026）. Gemma 4 E4B IT. Hugging Face. https://huggingface.co/google/gemma-4-E4B-it
- Ollama. System One. https://docs.ollama.com/api/systemone
