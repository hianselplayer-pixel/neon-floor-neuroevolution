# ⚡ Neon Floor Neuroevolution (`Don't Trust The Floor: NEON EDITION`)

[![GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-00f5ff?style=for-the-badge)](https://hianselplayer-pixel.github.io/neon-floor-neuroevolution/)
[![Release](https://img.shields.io/badge/Release-v0.1-ff2bd6?style=for-the-badge)](https://github.com/hianselplayer-pixel/neon-floor-neuroevolution/releases/tag/v0.1)
[![Python](https://img.shields.io/badge/Python-3.12%20(uv)-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://docs.astral.sh/uv/)

> **當高欺騙性（Level-Devil 風格）平台跳躍遊戲遇上神經演化演算法（Neuroevolution）與霓虹身法！**  
> 本專案將經典惡搞平台遊戲《Don't Trust The Floor》全面改造為 **Cyber-Neon 霓虹風格**，新增 **3 項高機動身法玩法** 與 **8 個關卡**，並使用 `uv` 建置 Python `.venv` 環境，實作 **RNN-NE（遞迴神經演化）** 與 **MLP-NE（前饋神經演化）** 訓練 AI 挑戰全關卡，最終將實驗數據彙整為完整學術小論文 PDF，並支援於網頁端一鍵切換 **🤖 AI 接管模式**！

---

## 🎮 線上遊玩 / 展示頁面

👉 **GitHub Pages Live Demo:** https://hianselplayer-pixel.github.io/neon-floor-neuroevolution/

點擊右上角 **`🤖 AI 接管: OFF/ON`** 即可即時觀看訓練完成的 Neuroevolution AI（`ai_weights.json`）在瀏覽器中自動閃避陷阱與施展霓虹身法！

---

## ✨ 霓虹身法與 3 個全新有趣玩法

1. **⚡ 霓虹瞬步衝刺（Neon Dash）** — 按下 `Shift` / `K`（或觸控 `⚡ Dash`）觸發短暫無重力高速水平衝刺，伴隨粉紫霓虹殘影與冷卻進度條，可飛躍超寬深淵（Level 6）。
2. **🌀 二段跳與蹬牆跳（Double Jump & Wall-Jump）** — 空中再次跳躍會釋放霓虹衝擊波環；貼近高牆時可慢速滑行並蹬牆反躍，攀登垂直霓虹高塔（Level 7）。
3. **⇅ 重力反轉領域（Gravity Flip Pads）** — 碰觸紫紅霓虹傳送門立即反轉重力方向，在天花板上倒立奔跑與跳躍（Level 8）。

### 操作方式
- **移動**：`A / D` 或 `← / →`
- **跳躍 / 二段跳 / 蹬牆跳**：`W` / `Space` / `↑`
- **霓虹衝刺**：`Shift` / `K`
- **重新開始本關**：`R`

---

## 🧠 Neuroevolution AI 訓練與論文

本專案包含與前端 HTML5 Canvas 完全同步物理參數的 Python 模擬器（`game_env.py`），並透過基因演算法演化神經網路權重（`neuroevolution.py`）：
- **輸入層（15 維）**：座標、速度、目標相對距離、落地/二段跳/衝刺冷卻/貼牆/重力方向、前方地板與牆壁感測、尖刺距離、關卡環境訊號。
- **架構對照實驗**：
  - **RNN-NE**：Elman 遞迴隱藏層（`15 → 16 → 4`，580 參數），具備短期記憶以應對「中途按鍵反轉」與「壓頂逆向傳送」。
  - **MLP-NE**：前饋神經網路（`15 → 16 → 4`，324 參數）。
- **演化算子**：菁英保留（Elitism）、錦標賽選擇（Tournament Selection）、均勻交配（Uniform Crossover）、自適應高斯變異（Adaptive Gaussian Mutation）。

📄 **完整研究論文 PDF**：[neuroevolution_paper.pdf](./neuroevolution_paper.pdf)（包含摘要 Abstract、介紹 Introduction、方法與資料 Method/Data、結果 Result、討論 Discussion 與訓練圖表）。

---

## 🚀 本機開發與訓練（使用 `uv`）

```bash
# 1. 建立 .venv 虛擬環境並安裝依賴
uv venv .venv --python 3.12
uv pip install numpy matplotlib reportlab

# 2. 執行 Neuroevolution 訓練（產出 ai_weights.json、training_results.json 與圖表）
.venv/Scripts/python.exe neuroevolution.py

# 3. 產生小論文 PDF
.venv/Scripts/python.exe generate_paper.py

# 4. 本機啟動靜態伺服器試玩網頁（含 AI 接管）
.venv/Scripts/python.exe -m http.server 8000
```

---

## 📁 專案結構

- `index.html` — 霓虹風格《Don't Trust The Floor》遊戲主體與 AI 接管推論引擎
- `game_env.py` — 8 關卡精確物理模擬器與 15 維感測器
- `neuroevolution.py` — RNN-NE / MLP-NE 訓練腳本與實驗圖表生成
- `generate_paper.py` — 自動讀取實驗數據並排版輸出 `neuroevolution_paper.pdf`
- `ai_weights.json` — 訓練完成之最佳 RNN-NE 基因權重
- `neuroevolution_paper.pdf` — 完整小論文 PDF 檔案

## 📄 License
MIT
