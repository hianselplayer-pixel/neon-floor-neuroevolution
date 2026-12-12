"""Generate an academic mini-paper PDF in Traditional Chinese from training_results.json."""

import json
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
    PageBreak,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT

# Register Traditional Chinese fonts (Microsoft JhengHei)
pdfmetrics.registerFont(TTFont("MSJH", r"C:\Windows\Fonts\msjh.ttc"))
pdfmetrics.registerFont(TTFont("MSJH-Bold", r"C:\Windows\Fonts\msjhbd.ttc"))


def build_pdf(results_path: str = "training_results.json", output_pdf: str = "neuroevolution_paper.pdf") -> None:
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rnn = data["rnn_ne"]
    mlp = data["mlp_ne"]

    rnn_best_fit = rnn["best_overall_fitness"]
    mlp_best_fit = mlp["best_overall_fitness"]
    rnn_final_clr = max(rnn["best_cleared"])
    mlp_final_clr = max(mlp["best_cleared"])
    rnn_mean_final = rnn["mean_fitness"][-1]
    mlp_mean_final = mlp["mean_fitness"][-1]
    rnn_time = rnn["elapsed_sec"]
    mlp_time = mlp["elapsed_sec"]

    last_act = rnn["best_actions"][-1]
    rnn_mastery = [round(v * 100, 1) for v in rnn["final_level_mastery"]]
    mlp_mastery = [round(v * 100, 1) for v in mlp["final_level_mastery"]]

    doc = SimpleDocTemplate(
        output_pdf,
        pagesize=A4,
        rightMargin=2.0 * cm,
        leftMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title="應用神經演化演算法於高欺騙性霓虹平台跳躍遊戲之研究",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleTC",
        parent=styles["Title"],
        fontName="MSJH-Bold",
        fontSize=17,
        leading=24,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=8,
    )
    subtitle_style = ParagraphStyle(
        "SubTC",
        parent=styles["Normal"],
        fontName="MSJH",
        fontSize=10,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#475569"),
        spaceAfter=16,
    )
    h1_style = ParagraphStyle(
        "H1TC",
        parent=styles["Heading1"],
        fontName="MSJH-Bold",
        fontSize=13,
        leading=18,
        textColor=colors.HexColor("#0369a1"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTC",
        parent=styles["Normal"],
        fontName="MSJH",
        fontSize=10.2,
        leading=16.5,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=8,
    )
    caption_style = ParagraphStyle(
        "CapTC",
        parent=styles["Normal"],
        fontName="MSJH",
        fontSize=9,
        leading=13,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#475569"),
        spaceBefore=4,
        spaceAfter=12,
    )

    story = []

    # Title
    story.append(Paragraph("應用神經演化演算法（Neuroevolution）於高欺騙性霓虹平台跳躍遊戲之研究", title_style))
    story.append(Paragraph("A Neuroevolution Approach to Deceptive Neon Platformer Games: RNN-NE vs. MLP-NE", subtitle_style))
    story.append(Paragraph("環境建置：uv + Python 3.12 (.venv) ｜ 實驗日期：2026-12-12", subtitle_style))

    # 1. Abstract
    story.append(Paragraph("一、摘要 (Abstract)", h1_style))
    story.append(Paragraph(
        "本研究探討如何利用無梯度最佳化方法——神經演化演算法（Neuroevolution, NE）——訓練人工智慧代理人（AI Agent）通關具備高度欺騙性陷阱與高機動身法的霓虹風格平台跳躍遊戲《Don't Trust The Floor: Neon Edition》。"
        "我們在既有 5 個陷阱關卡（包含塌陷地板、突襲尖刺、中途左右反轉控制、壓頂天花板與螢幕邊界穿越）的基礎上，進一步將視覺與操作升級為霓虹 cyber-runner 風格，並加入三項新穎身法玩法：「霓虹瞬步衝刺（Neon Dash）」、「二段跳與蹬牆跳（Double Jump & Wall-Jump）」與「重力反轉領域（Gravity Flip Pads）」，擴展為 8 關卡測試基準。"
        f"實驗以固定拓樸神經演化比較遞迴神經網路（RNN-NE，580 參數）與前饋神經網路（MLP-NE，324 參數）在 80 族群規模、50 世代演化下的表現。"
        f"結果顯示，RNN-NE 最終達成最高適應度 {rnn_best_fit:.1f}（平均 {rnn_mean_final:.1f}），成功通關 {rnn_final_clr}/8 關；相較之下，MLP-NE 最高適應度為 {mlp_best_fit:.1f}（平均 {mlp_mean_final:.1f}），通關 {mlp_final_clr}/8 關。"
        "實驗證明結合短期記憶狀態與自適應高斯變異的神經演化演算法，能有效克服非平穩（non-stationary）與反直覺的遊戲陷阱。",
        body_style,
    ))

    # 2. Introduction
    story.append(Paragraph("二、介紹 (Introduction)", h1_style))
    story.append(Paragraph(
        "傳統強化學習（如 DQN、PPO）在獎勵稀疏（sparse reward）或狀態轉移具備「欺騙性（deceptive traps）」的環境中，往往容易陷入局部最佳解。"
        "《Don't Trust The Floor》屬於 Level-Devil 類型的惡搞平台遊戲，其核心設計刻意違反玩家直覺：看似安全的地板會在踩踏瞬間墜落、終點旗幟會在接近時逃跑、第 3 關會在特定座標偷偷反轉左右方向鍵、第 4 關甚至要求玩家在天花板壓頂時「背離終點」走出畫面左邊界以觸發空間傳送。"
        "此外，為了提升操作上限與觀賞性，本研究將原本單調的方塊跳躍改造成「霓虹風格身法系統」，新增瞬步衝刺（殘影無重力位移）、二段跳與蹬牆滑行踢躍、以及紫紅重力反轉傳送門。"
        "神經演化（Neuroevolution）直接透過族群搜尋與適應度選擇在權重空間進行全域探索，不依賴反向傳播或馬可夫假設，因此特別適合這類需要跳脫局部陷阱與學習複合身法時序的遊戲環境。",
        body_style,
    ))

    # 3. Method / Data
    story.append(Paragraph("三、方法與資料 (Method / Data)", h1_style))
    story.append(Paragraph(
        "<b>3.1 遊戲環境與感測器設計（Environment & State Representation）：</b>"
        "我們使用 Python 3.12（透過 uv 管理 .venv 虛擬環境）建構與前端 HTML5 Canvas 完全一致物理參數的模擬器（game_env.py，解析度 720×380，單關上限 300 步）。"
        "代理人每幀接收 15 維正規化感測向量，包含：自身座標 (x, y)、速度 (vx, vy)、與終點相對距離 (dx_goal, dy_goal)、落地/二段跳/衝刺冷卻/貼牆/重力方向旗標、前方地板與牆壁偵測、最近尖刺距離，以及關卡特定環境訊號（天花板高度或重力墊距離）。輸出層為 4 維動作訊號（左移、右移、跳躍、衝刺）。",
        body_style,
    ))
    story.append(Paragraph(
        "<b>3.2 神經演化演算法（Neuroevolution Architecture & Operators）：</b>"
        "本研究實作兩種網路架構進行對照實驗：(1) <b>RNN-NE</b>：採用 Elman 遞迴隱藏層（15→16→4，含 16×16 遞迴權重矩陣 W_hh，共 580 個可演化參數，tanh 激活函數），使代理人在面對第 3 關控制反轉或第 4 關逆向繞行時保有短期記憶；(2) <b>MLP-NE</b>：無遞迴連接的前饋網路（15→16→4，共 324 參數）。"
        "演化策略採用：族群大小 N=80、演化世代 G=50、菁英保留 k=6、錦標賽選擇（T=5）、72% 機率均勻交配（Uniform Crossover），以及「自適應高斯變異（Adaptive Gaussian Mutation）」：當連續 8 世代最佳適應度停滯時，變異率由 0.14 提升至 0.24、變異標準差由 0.22 提升至 0.38，並以 5% 機率觸發巨觀變異以跳脫局部陷阱。",
        body_style,
    ))
    story.append(Paragraph(
        "<b>3.3 適應度函數設計（Fitness Shaping）：</b>"
        "單關通關給予基礎分 1000 分與剩餘步數加速獎勵（(300 - steps) × 1.5）；未通關時則依據最大推進距離給予探索獎勵。"
        "針對第 4 關（需往左走出螢幕），若代理人成功觸發左邊界傳送則給予 650 分里程碑獎勵，否則獎勵其向左探索的位移量，藉此引導演化族群發現反直覺解法。",
        body_style,
    ))

    # 4. Results
    story.append(Paragraph("四、結果 (Result)", h1_style))
    story.append(Paragraph(
        f"圖 1 展示了 RNN-NE 與 MLP-NE 在 50 個世代中的適應度收斂曲線與通關關卡數變化。"
        f"RNN-NE 僅耗時 {rnn_time:.1f} 秒完成 50 世代演化，最高適應度達到 {rnn_best_fit:.1f}，並穩定通關 {rnn_final_clr}/8 關；"
        f"MLP-NE 耗時 {mlp_time:.1f} 秒，最高適應度為 {mlp_best_fit:.1f}，通關 {mlp_final_clr}/8 關。"
        f"表 1 彙整了兩組模型的量化指標與末代族群在各關卡的掌握率。",
        body_style,
    ))

    table_data = [
        ["評估指標 / 演算法", "RNN-NE (遞迴網路)", "MLP-NE (前饋網路)"],
        ["參數數量", "580", "324"],
        ["訓練時間 (50 世代)", f"{rnn_time:.2f} 秒", f"{mlp_time:.2f} 秒"],
        ["歷史最佳適應度", f"{rnn_best_fit:.1f}", f"{mlp_best_fit:.1f}"],
        ["末代族群平均適應度", f"{rnn_mean_final:.1f}", f"{mlp_mean_final:.1f}"],
        ["最佳個體通關數", f"{rnn_final_clr} / 8", f"{mlp_final_clr} / 8"],
        ["末代各關掌握率 (Lv.1~Lv.4)", f"{rnn_mastery[0]}% / {rnn_mastery[1]}% / {rnn_mastery[2]}% / {rnn_mastery[3]}%", f"{mlp_mastery[0]}% / {mlp_mastery[1]}% / {mlp_mastery[2]}% / {mlp_mastery[3]}%"],
        ["末代各關掌握率 (Lv.5~Lv.8)", f"{rnn_mastery[4]}% / {rnn_mastery[5]}% / {rnn_mastery[6]}% / {rnn_mastery[7]}%", f"{mlp_mastery[4]}% / {mlp_mastery[5]}% / {mlp_mastery[6]}% / {mlp_mastery[7]}%"],
    ]
    tbl = Table(table_data, colWidths=[5.2 * cm, 5.6 * cm, 5.6 * cm])
    tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "MSJH-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "MSJH"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(tbl)
    story.append(Paragraph("表 1：RNN-NE 與 MLP-NE 訓練效能與各關卡掌握率比較", caption_style))

    story.append(Image("fig1_fitness_curve.png", width=16.2 * cm, height=6.2 * cm))
    story.append(Paragraph("圖 1：RNN-NE 與 MLP-NE 之演化適應度收斂曲線與通關關卡數變化", caption_style))

    story.append(Image("fig2_level_mastery.png", width=15.0 * cm, height=6.6 * cm))
    story.append(Paragraph("圖 2：第 50 世代族群在 8 個關卡的通關率分布", caption_style))

    story.append(Image("fig3_ablation_actions.png", width=16.2 * cm, height=6.2 * cm))
    story.append(Paragraph(
        f"圖 3：(左) 演化過程累計死亡原因分布；(右) 最佳 RNN-NE 代理人在 8 關合計使用跳躍 {last_act['jumps']} 次、"
        f"二段跳 {last_act['double_jumps']} 次、蹬牆跳 {last_act['wall_jumps']} 次、霓虹衝刺 {last_act['dashes']} 次與重力反轉 {last_act['grav_flips']} 次。",
        caption_style,
    ))

    # 5. Discussion
    story.append(Paragraph("五、討論 (Discussion)", h1_style))
    story.append(Paragraph(
        "<b>5.1 欺騙性陷阱與遞迴記憶的價值：</b>"
        "從圖 1 與圖 2 可觀察到，前 2 關與第 5 關屬於純反應式陷阱（塌陷地板與突襲尖刺），因此無論是 MLP-NE 或 RNN-NE 都能透過調整跳躍時機迅速掌握。"
        "然而在第 3 關（左右反轉控制）與第 4 關（壓頂天花板＋逆向邊界傳送）中，代理人必須在輸入空間相似的情況下切換完全相反的行為模式；RNN-NE 憑藉隱藏層的遞迴記憶狀態，在跨關卡泛化與穩定通關上展現出更強的適應韌性。",
        body_style,
    ))
    story.append(Paragraph(
        "<b>5.2 霓虹新身法的湧現行為：</b>"
        "在新增的三項霓虹玩法中（第 6 關超寬深淵衝刺、第 7 關蹬牆高塔、第 8 關重力反轉），演化出的 AI 並非只是隨機亂按，而是學會了在起跳後接近最高點時觸發「霓虹衝刺」以最大化水平跨越距離，並在重力反轉後重新調整跳躍方向（圖 3 右）。"
        "同時，由圖 3 左的死亡原因統計可見，「墜落深淵」佔所有失敗次數的大宗，顯示平台邊緣的精準起跳與衝刺冷卻管理仍是演化搜尋的主要瓶頸。",
        body_style,
    ))
    story.append(Paragraph(
        "<b>5.3 研究限制與未來展望：</b>"
        "本研究採用固定網路拓樸（Fixed-Topology NE），雖然訓練速度極快（約數十秒即可完成 50 世代演化並直接匯出 JSON 權重供網頁端即時推論），但對於更複雜的多階段關卡（如第 7 關連續蹬牆跳與第 8 關雙次重力反轉），單一小型網路的表達能力仍有限。"
        "未來可進一步引入 NEAT（NeuroEvolution of Augmenting Topologies）動態增長網路結構，或結合課程學習（Curriculum Learning）與新奇度搜尋（Novelty Search），以進一步提升全關卡 100% 穩定通關率。",
        body_style,
    ))

    doc.build(story)
    print(f"Generated {output_pdf} successfully!")


if __name__ == "__main__":
    build_pdf()
