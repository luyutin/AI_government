"""
detail_report.py — 評分理由明細（output_detail.csv）

【需求來源】2026-09-14 客戶要求：報表要呈現「AI 對每一題評出這個分數時，
            該評分是如何產生的」，以提升可解釋性
【功能】把 output_report.csv 的每一列，在各指標的狀態欄右側再補「理由」「證據」兩欄
【輸入】與 export_combined_report() 完全相同的四樣東西：原始資料表、逐題分數、
        逐格狀態、逐格明細（由 EvaluationOrchestrator.reasons() 取得）
【輸出】output_detail.csv，UTF-8-BOM，與其餘三份 CSV 一致

【約束】本模組【只負責措辭】。分數一格都不重算——數字全部來自傳進來的 metrics，
        與 output_report.csv 是同一份來源。在此另算一次的話，同一個數字會有
        兩套實作，兩邊漂移時報表看不出來（體例同 summary_report.py）
【約束】本模組與 summary_report.py【互不引用】。後者是「對已完成結果的再統計」，
        只讀寫死的三個檔名；把理由併進總表會踩到它的 PASS_THRESHOLDS 檢查，
        也違反它「不重算」的約束
【約束】欄序與列序必須與 output_report.csv 完全一致——兩份報表要能以 stem_id
        逐列對照，錯位不會報錯
【約束】**每個指標的「狀態」與「理由」恰有一個有字**。有分數 ⇒ 狀態留空、
        理由有字；NaN ⇒ 狀態有字、理由與證據留空。這條規則鏡射 README §7.3
        已承諾的「狀態欄有字 ⇔ 該格是 NaN」，由 build_detail() 集中保證，
        不散落到各指標的措辭函式裡
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .common import (
    ENGINE_QUESTION,
    IDENTITY_COLUMNS,
    _ensure_parent_dir,
    _write_csv,
    logger,
)
from .metrics import METRIC_COLUMNS, STATUS_SUFFIX, status_text

# ---------------------------------------------------------------------------
# 欄名字尾
#
# 【約束】體例與 metrics.STATUS_SUFFIX 相同：欄名 ＝ 指標欄名 ＋ 字尾，
#         且緊接在該指標的狀態欄右側。下游要對回是哪個指標，靠的就是這條命名規則
# ---------------------------------------------------------------------------

REASON_SUFFIX = " 理由"
EVIDENCE_SUFFIX = " 證據"

DETAIL_FILENAME = "output_detail.csv"

# ---------------------------------------------------------------------------
# 呈現上限
#
# 【約束】內部常數，不進 run_eval.py 也不進 EvalSettings——它們是版面問題，
#         不是評測設定
# 【約束】截斷時一律標明原本有幾條。少了那句，「列了 3 條」與「總共只有 3 條」
#         無從分辨，讀者會以為已經看完全部
# ---------------------------------------------------------------------------

# 【2026-09-15】本模組【不設任何長度或條數上限】。原本有三道——
#     REASON_MAX_ITEMS（只列 3 條）、REASON_ITEM_CHARS（引文 30 字）、
#     EVIDENCE_MAX_CHARS（整格 600 字）——連同 prepare 的四道一併移除。
#     設計原則是「完全提供資訊」：這份報表的用途是讓人稽核每一個分數，
#     少列一條、少一句話，讀者就得回頭翻 log 或重跑一次

# 【功能】逐條證據的編號
# 【約束】用單純的數字。原本用 ①②③ 圈號，但圈號只到 ⑩——條數不再設上限之後
#         就得為第 11 條再發明一套寫法，同一格裡混著兩種編號。
#         編號本來就沒有一定要用圈號
def _ordinal(i: int) -> str:
    """第 i 條（0 起算）的編號。"""
    return f"{i + 1}."


def _fmt(value: Any, digits: int = 4) -> str:
    """【功能】把分數格式化成固定小數位；非數值一律回空字串"""
    number = pd.to_numeric(pd.Series([value]), errors="coerce")[0]
    return "" if pd.isna(number) else f"{float(number):.{digits}f}"


def _term(text: str) -> str:
    """
    【功能】把英文欄名嵌進中文句子時左右補空白
    【約束】不補的話會出現「模型從ground_truth抽出」這種黏在一起的句子；
            中文標點與英文之間本來就該留白
    """
    return f" {text} " if str(text).isascii() else str(text)


def _one_line(text: Any) -> str:
    """
    【功能】把一段文字收成單行，但【不截斷、也不改動字元】
    【約束】只把換行與 tab 收掉，一般空白原樣保留。_clip() 用的是
            "　".join(split())，那會把「2026 年第一季」寫成「2026　年第一季」
            ——對節錄無所謂，對「輸出全文」就是竄改內容
    【約束】一個字都不刪。給「本身就是分數來源」的內容用，
            例如逐條判定的陳述
    【維護警告】這裡刻意不用 \r\n 這類字面值：splitlines() 與 expandtabs()
                已涵蓋所有換行與 tab，而字面反斜線在本專案的編輯流程中
                被吃掉過一次（症狀是字元類裡出現真的控制字元）
    """
    out = "　".join(str(text).expandtabs(1).splitlines())
    return re.sub(r" {2,}", " ", out).strip()


def _items_evidence(facts: Dict[str, Any], all_pass: str) -> str:
    """
    【功能】把逐條判定整理成證據欄的文字，【優先列出沒通過的那幾條】
    【輸入】facts 需含 items（[[引文, 是否通過, 補充], …]）
    【約束】未通過的【全部列出】，一條都不省。2026-09-15 之前只列前 3 條，
            而且結尾寫的「未通過共 N 條」是【存下來那幾條】裡的失敗數，
            不是真正的失敗數——客戶資料有一列實際 28 條未通過、卻寫成 9 條
    【約束】全部通過時只寫一句話。那不是省略：沒有未通過項目可列，
            逐條列出通過的反而把真正該看的資訊淹掉
    【約束】沒有任何逐條資料時回空字串，不可硬擠一句「無」——那會讓
            「這個指標本來就沒有逐條判定」（如 Response Relevancy 的 basic 模式）
            看起來像是判定結果是空的
    """
    items: List[Any] = facts.get("items") or []
    if not items:
        return ""
    failed = [it for it in items if not it[1]]
    if not failed:
        return all_pass.format(n=len(items))

    parts = []
    for i, item in enumerate(failed):
        padded = (list(item) + ["", "", ""])[:3]
        text, _ok, note = padded[0], padded[1], padded[2]
        piece = f"{_ordinal(i)} 「{_one_line(text)}」"
        if note:
            piece += f"｜{note}"
        parts.append(piece)
    return "　".join(parts)


# ===========================================================================
# 各指標的措辭
#
# 【約束】理由要能讓讀者【自己把分數算回來】——分子、分母、判定方式三者缺一不可。
#         那是本次需求的驗收標準，不是文字風格問題
# 【約束】只描述推導過程，【不評價數值好壞】。低於閾值是判讀問題，
#         寫進來會讓「這格怎麼算的」與「這格好不好」混成一種東西
#         （同 metrics.py 狀態欄的那條約束）
# ===========================================================================


# ---------------------------------------------------------------------------
# 未通過的型態彙總
#
# 【需求來源】2026-09-14 客戶回饋（第二輪）：理由欄「僅僅只是敘述性統計的回應，
#             並沒有回答出裁判細節」。原本理由欄只寫分子分母，「為什麼」全在
#             證據欄——而證據欄在 Excel 裡是一格長文，不點開看不到
# 【功能】把模型給的分類前綴數成分布，附在理由欄後面
# 【約束】分類只認模型實際寫出的前綴，認不出來的一律歸「其他」，不猜。
#         猜錯的分類比沒有分類更糟——它會把人導向錯的處置
# 【為什麼這個分布有用】「主題未涵蓋」多＝檢索沒撈到對的材料（要修 RAG）；
#         「說法不符」多＝回答自己編了數字（要修生成端）。兩者的處置完全不同，
#         而先前的報表把它們混成同一個低分
# ---------------------------------------------------------------------------

# 【約束】兩套分類，因為那是兩種不同的判定：
#         查核類（Faithfulness／Precision／Recall）問「Context 支不支持」，
#         一致性問「兩個答案的結論是否相同」——後者沒有 Context，
#         「主題未涵蓋」在那裡沒有意義。用語必須與各自的 prompt 一致，
#         否則數不到（見 prepare._EQUIVALENCE_FORMAT_HINT）
_FAIL_KINDS = ("主題未涵蓋", "說法不符", "不夠明確")
_EQUIV_FAIL_KINDS = ("數值不符", "結論不同", "一方未能回答")
# 【約束】Recall 用涵蓋度的分類，與上面查核類的三個不同。這三組字串必須
#         與 prepare.py 的三個 _*_FORMAT_HINT 逐字一致——對不上時
#         _failure_breakdown 會回空字串，理由欄少一句話而沒有任何報錯
_RECALL_FAIL_KINDS = ("完全未提", "期間不符", "對象不符")
_PRECISION_FAIL_KINDS = ("主題不同", "只有背景", "沾到邊但不足")


def _failure_breakdown(
    facts: Dict[str, Any], kinds=_FAIL_KINDS, ok_at: int = 1, note_at: int = 2
) -> str:
    """
    【功能】未通過項目的型態分布，例如「主題未涵蓋 9、說法不符 3」
    【輸入】kinds     該指標使用的分類用語（查核類與一致性各一套）
            ok_at／note_at  「是否通過」與「理由」在 item 裡的位置
    【約束】位置必須由呼叫端指定，不可寫死。兩種明細的欄位數不同：
                查核類  [引文, 是否通過, 理由]        → ok_at=1, note_at=2
                一致性  [答案A, 答案B, 是否通過, 理由] → ok_at=2, note_at=3
            寫死 it[1] 的話，一致性會把「答案B」這個非空字串當成「已通過」，
            於是一條都數不到、彙總永遠是空的——而那看起來就像「沒有失敗」
    【輸出】沒有未通過項目、或一個都分不出類時回空字串——
            此時理由欄維持原樣，不硬加一句沒有內容的話
    """
    items = facts.get("items") or []
    failed = [it for it in items if len(it) > ok_at and not it[ok_at]]
    if not failed:
        return ""
    counts: Dict[str, int] = {}
    for it in failed:
        note = str(it[note_at]) if len(it) > note_at else ""
        kind = next((k for k in kinds if note.startswith(k)), "其他")
        counts[kind] = counts.get(kind, 0) + 1
    if list(counts) == ["其他"]:
        return ""
    order = [k for k in kinds if k in counts] + (["其他"] if "其他" in counts else [])
    return "、".join(f"{k} {counts[k]}" for k in order)


def _relevancy(f: Dict[str, Any]) -> Tuple[str, str]:
    mode, score = f.get("mode"), _fmt(f.get("score"))
    if mode == "llm":
        hit, total = f.get("relevant"), f.get("total")
        if hit is None or total is None:
            return "", ""
        reason = f"模型從回答抽出 {total} 條陳述，逐條判定是否與題幹相關，{hit} 條判為相關"
        # 【約束】borderline 要講明：DeepEval 把它算進分子，只寫「相關」讀者算不回分數
        if f.get("borderline"):
            reason += f"（含 {f['borderline']} 條 borderline，DeepEval 計為相關）"
        return f"{reason}，得 {hit}/{total} = {score}。", _items_evidence(
            f, "全部 {n} 條皆判為相關"
        )

    how = (
        "以 BGE-M3 計算題幹與回答的語義餘弦相似度"
        if mode == "basic"
        else "以 Cross-Encoder 評分題幹與回答的相關度"
    )
    reason = f"{how}，得 {score}。"
    # 【約束】夾擠與截斷要說出來：端點值與真實極值無法區分（RW-03），
    #         截斷則代表分數只反映前段內容——兩者都影響這個數字有多可信
    # 【約束】沒有 raw 時整句都不寫。那代表這條路上沒有原始輸出可報
    #         （見 metrics._facts_from_columns），硬寫一個夾擠後的值
    #         等於宣稱一個我們並不知道的事實
    notes = [] if f.get("raw") is None else [f"原始輸出 {_fmt(f.get('raw'))}"]
    if f.get("clamped"):
        notes.append("已夾擠到 [0, 1] 端點，端點值與真實極值無法區分")
    if f.get("truncated"):
        notes.append("輸入超過模型單次長度上限而被截斷，分數只反映前段內容")
    return reason, "｜".join(notes)


def _ratio(
    f: Dict[str, Any],
    num_key: str,
    subject: str,
    verb_by_mode: Dict[str, str],
    llm_unit: str,
    kinds: Tuple[str, ...] = _FAIL_KINDS,
) -> Tuple[str, str]:
    """
    【功能】Faithfulness 與 Context Recall 共用的措辭（兩者同為「命中數／總數」）
    【約束】llm 模式的分母是模型抽出的條數，basic / nlp 是切句數——措辭必須講明
            是哪一種，否則同一欄在不同模式下的數字無從比較
            （prepare.py 的 _llm_claims 已有「不可跨模式比較」的維護警告）
    """
    mode = f.get("mode")
    hit = f.get(num_key)
    total = f.get("total")
    score = _fmt(f.get("score"))
    unit = f.get("unit", "句")
    if hit is None or total is None:
        return "", ""
    if mode == "llm":
        reason = (
            f"模型從{_term(subject)}抽出 {total} {llm_unit}，"
            f"{verb_by_mode['llm']}，{hit} 條回 Yes，得 {hit}/{total} = {score}。"
        )
    else:
        how = verb_by_mode.get(mode, "").format(th=f.get("threshold"))
        reason = (
            f"{_term(subject)}切成 {total} {unit}，其中 {hit} {unit}{how}，"
            f"得 {hit}/{total} = {score}。"
        )
    # 【約束】把「沒過的那幾條是哪一種」併進理由欄。只寫分子分母的話，
    #         理由欄就只是敘述性統計，讀者仍然不知道為什麼沒過
    breakdown = _failure_breakdown(f, kinds)
    if breakdown:
        reason += f"未通過的 {int(total) - int(hit)} 條中，{breakdown}。"
    # 【約束】lstrip：subject 是英文時 _term() 會補前導空白，落在句首要去掉
    return reason.lstrip(), _items_evidence(f, "全部 {n} 條皆通過")


def _faithfulness(f: Dict[str, Any]) -> Tuple[str, str]:
    return _ratio(
        f,
        num_key="supported",
        subject="回答",
        verb_by_mode={
            "basic": "與 context 的語義相似度超過門檻 {th}",
            "nlp": "被 NLI 判定為 context 所蘊涵",
            "llm": "逐條詢問 context 是否明確支持",
        },
        llm_unit="條事實聲明",
    )


def _recall(f: Dict[str, Any]) -> Tuple[str, str]:
    return _ratio(
        f,
        num_key="recalled",
        subject="ground_truth",
        verb_by_mode={
            "basic": "與 context 的語義相似度超過門檻 {th}",
            "nlp": "被 NLI 判定為 context 所蘊涵",
            "llm": "逐條詢問 context 是否含有對應資訊",
        },
        llm_unit="條事實",
        # 【約束】Recall 的失敗分類與 Faithfulness 不同（見 _RECALL_FAIL_KINDS）
        kinds=_RECALL_FAIL_KINDS,
    )


def _precision(f: Dict[str, Any]) -> Tuple[str, str]:
    mode = f.get("mode")
    ranking = f.get("ranking")
    if ranking is None:
        return "", ""
    n = len([x for x in str(ranking).split(",") if x != ""])
    score = _fmt(f.get("score"))
    th = f.get("threshold")
    # 【約束】比對對象三種模式不同（basic 比 ground_truth、nlp / llm 比題幹），
    #         不寫出來的話同一欄三種說法互相矛盾，而客戶看不出為什麼
    if mode == "basic":
        how = f"逐一與 ground_truth 比對語義相似度，超過門檻 {th} 者標記為相關"
    elif mode == "nlp":
        how = f"以 Cross-Encoder 評分題幹與各片段的相關度，超過 {th} 者標記為相關"
    else:
        how = "逐一詢問模型是否直接且具體有助於回答本題"
    reason = f"{n} 個檢索片段{how}，得標記 {ranking}，以 AP@K 加權後為 {score}。"
    # 【約束】Precision 的失敗分類與查核類不同（見 _PRECISION_FAIL_KINDS）
    breakdown = _failure_breakdown(f, _PRECISION_FAIL_KINDS)
    if breakdown:
        n_bad = len([m for m in str(ranking).split(",") if m.strip() == "0"])
        reason += f"判定為不相關的 {n_bad} 個片段中，{breakdown}。"
    evidence = _items_evidence(f, "全部 {n} 個片段皆判定為相關")
    # 【約束】把 AP@K 的算式寫出來。只給標記與結果，讀者【算不回】那個數字——
    #         AP@K 只在「相關」的位置上取 precision@i 再平均，不是相關數除以總數。
    #         沒有算式的話，1,1,0,0 得 1.0000 看起來像算錯
    # 【約束】這裡【不重算分數】，只是把已經寫在 ranking 欄裡的東西展開。
    #         最終數字仍然來自 metrics，兩者不一致時讀者看得出來——那正是重點
    steps = _ap_at_k_steps(ranking)
    if steps:
        evidence = f"{steps}｜{evidence}" if evidence else steps
    return reason, evidence


def _ap_at_k_steps(ranking: Any) -> str:
    """
    【功能】把 AP@K 的算式展開成一行，例如 
    【約束】只讀 relevance_ranking 這個【已經存在的輸入】，不碰分數。
            算式與報表上的分數不一致時，那是真的有問題，應該看得出來
    【約束】沒有任何相關片段時回空字串——此時 AP@K 為 0，沒有算式可言
    """
    marks = [m for m in str(ranking).split(",") if m != ""]
    hits = [i + 1 for i, m in enumerate(marks) if m.strip() == "1"]
    if not hits:
        return ""
    terms = "　＋　".join(f"{k}/{pos}" for k, pos in enumerate(hits, start=1))
    return f"AP@K ＝ ({terms}) ÷ {len(hits)}"


# ---------------------------------------------------------------------------
# _localize_pair_reason — 配對理由的編號對位
#
# 【需求來源】2026-09-21 回饋：證據欄同一條裡出現兩套編號，讀起來互相矛盾——
#     客戶資料 stem 2 的「答案1 ↔ 答案3｜數值不符：答案一說最新一季每股盈餘
#     為 10 元，答案二說 7.91 元」，那個「答案二」講的其實是【答案3】。
# 【成因】判定 prompt 一次只給模型兩個答案，稱作「答案一／答案二」
#     （見 prepare._compute_consistency_llm 的 are_equivalent），那是
#     【每一對的局部稱呼】；而前綴的「答案1 ↔ 答案3」是去重後的【全域序號】。
#     中文數字與阿拉伯數字寫法不同、讀起來卻是同一個詞，並排就成了歧異。
# 【為什麼不改 prompt】一致性的判定措辭一動就會改變判定本身——實測換成
#     共用措辭翻掉 43% 的判定（見 prepare._EQUIVALENCE_FORMAT_HINT 的
#     【約束】判定 prompt 逐字不動）。編號是【呈現】問題，在呈現層解完，
#     判定結果與分數一格都不動，回歸時也不必重跑模型。
# 【約束】對位關係是固定的：prompt 的「答案一」＝ recorder 存的第一個答案
#         ＝ 前綴的 a，「答案二」＝ 第二個 ＝ b。改 prepare 的 prompt 稱呼或
#         recorder 的欄序時，這裡必須跟著改，否則會把理由指到另一筆答案上
# ---------------------------------------------------------------------------

_PAIR_LOCAL_NAMES = ("答案一", "答案二")


def _localize_pair_reason(why: str, a: int, b: int) -> str:
    """把理由裡的「答案一／答案二」換成該對答案在證據欄的實際編號。"""
    # 【約束】編號查不到（0）時原樣保留。寧可留著一個沒有對到的稱呼，
    #         也不可寫出「答案0」——報表上沒有那一筆答案
    if not why or not a or not b:
        return why
    # 【約束】換出來的一律是阿拉伯數字，不會再被下一輪換到，因此順序無關
    for name, index in zip(_PAIR_LOCAL_NAMES, (a, b)):
        why = why.replace(name, f"答案{index}")
    return why


def _consistency(f: Dict[str, Any]) -> Tuple[str, str]:
    mode = f.get("mode")
    n_valid = f.get("n_valid")
    if n_valid is None:
        return "", ""
    score = f.get("score")
    numeric = pd.to_numeric(pd.Series([score]), errors="coerce")[0]
    group = 0 if pd.isna(numeric) else int(round(float(numeric) * int(n_valid)))

    if mode == "basic":
        # basic 比的就是字串，「字串完全相同」與分數之間沒有矛盾可言
        reason = (
            f"重生成的有效答案 {n_valid} 筆，字串完全相同者最多的一組有 {group} 筆，"
            f"得 {group}/{n_valid} = {_fmt(score)}。"
        )
    else:
        how = (
            f"兩兩比對語義相似度（門檻 {f.get('threshold')}）"
            if mode == "nlp"
            else "逐對詢問模型是否傳達相同核心資訊"
        )
        # 【約束】不可把「相異 N 種」直接擺在分數旁邊。那個數字講的是【字面】
        #         有幾種寫法，分數講的是【語義】上最大的同義群——兩者沒有矛盾，
        #         但並排寫會讓人讀成「明明都相異，為何分數這麼好？」
        #         （2026-09-15 回饋）。因此：字面差異移到句尾、改用敘述句，
        #         並明說分數看的是哪一個。
        unique = f.get("n_unique")
        unique = int(unique) if unique is not None else None
        reason = (
            f"重生成的有效答案 {n_valid} 筆，{how}，"
            f"最大等價群 {group} 筆，得 {group}/{n_valid} = {_fmt(score)}。"
        )
        if unique == 1:
            # 字面全同時不必解釋「語義 vs 字句」——沒有可誤讀的落差
            reason += f"這 {n_valid} 筆的文字完全相同。"
        elif unique is not None:
            wording = (
                "文字各不相同"
                if unique == int(n_valid)
                else f"文字有 {unique} 種寫法"
            )
            reason += (
                f"這 {n_valid} 筆{wording}，"
                f"但分數看的是語義上是否為同一結論，不是字句是否一樣。"
            )

    # 【約束】一致性用自己的分類用語。沿用查核類的會一條都數不到，
    #         彙總永遠是空的——而那看起來就像「沒有失敗」
    kinds = _failure_breakdown(f, _EQUIV_FAIL_KINDS, ok_at=2, note_at=3)
    if kinds:
        reason += f"不等價的配對中，{kinds}。"

    # 【約束】證據欄【不列答案原文】。2026-09-15 之前這裡會把每一種相異答案
    #         整段印出來，客戶資料最長的一格 1716 字全是答案內容，
    #         而真正該看的「為何判為不等價」一句都沒有。
    #         客戶的評語是「這些資訊對使用者來說沒用」——答案原文在
    #         consistency_data.csv 裡本來就有，報表要給的是判定依據。
    # 【約束】證據【不寫】哪幾筆組成最大群。同樣大的 clique 可能有多個
    #         （見 prepare._largest_equivalent_group_ratio 的【平手】註記），
    #         寫出成員就得任選一個，等於把一個目前不存在的不確定性寫進交付報表，
    #         症狀是「分數一樣但理由不同」
    pairs = f.get("items") or []
    if not pairs:
        return reason, ""
    agree = sum(1 for p in pairs if p[2])
    parts = [f"兩兩判定 {len(pairs)} 對，{agree} 對等價、{len(pairs) - agree} 對不等價"
             f"（答案編號為去重後的序號）"]
    # 【約束】列出不等價的每一對【以及它的理由】——這是本欄的重點。
    # 【約束】每一條都要標出是哪兩筆答案——客戶資料 stem 2 就出現同一個衝突
    #         以相反方向列了兩次（因為 5 筆答案裡有兩組內容相同），
    #         不標配對的話讀起來像列重複了。模型理由裡的「答案一／答案二」是
    #         【每一對的局部稱呼】，換算成這裡的序號才寫進證據欄
    #         （見 _localize_pair_reason）
    number: Dict[str, int] = {}
    for item in pairs:
        for side in (0, 1):
            key = str(item[side]) if len(item) > side else ""
            if key not in number:
                number[key] = len(number) + 1
    disagree = [p for p in pairs if not p[2]]
    for i, item in enumerate(disagree):
        padded = (list(item) + ["", "", "", ""])[:4]
        a, b = number.get(str(padded[0]), 0), number.get(str(padded[1]), 0)
        # 【約束】理由裡的局部稱呼要換成這一對的實際編號，否則同一條裡
        #         會有兩套編號（見 _localize_pair_reason）
        why = _localize_pair_reason(str(padded[3]).strip(), a, b) or "（模型未給理由）"
        parts.append(f"{_ordinal(i)} 答案{a} ↔ 答案{b}｜{why}")
    return reason, "　".join(parts)


_WORDING = {
    "response_relevancy": _relevancy,
    "faithfulness": _faithfulness,
    "context_precision": _precision,
    "context_recall": _recall,
    "consistency_check": _consistency,
}


def describe(facts: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """
    【功能】把一格的明細事實翻成（理由, 證據）兩段文字
    【約束】拿不到事實、指標沒登記措辭、或組字時出錯，一律回兩個空字串而不拋例外
            ——明細是說明性資料，缺了它不該讓整份報表產不出來
    """
    if not facts:
        return "", ""
    fn = _WORDING.get(facts.get("key"))
    if fn is None:
        return "", ""
    try:
        reason, evidence = fn(facts)
    except Exception as exc:  # noqa: BLE001 —— 見上方【約束】
        logger.warning(
            f"[評分理由] {facts.get('key')} 的明細無法組成文字"
            f"（{type(exc).__name__}: {exc}），該格的理由與證據留空；"
            f"分數與狀態不受影響。"
        )
        return "", ""
    # 【約束】這裡【不再截斷】。整格上限曾經是最後一道柵欄，客戶資料
    #         有 6% 的證據格撞到它——而撞到的那幾格正是失敗項目最多、
    #         最需要看清楚的那幾格
    return reason, evidence


# ===========================================================================
# 報表組裝
# ===========================================================================


def build_detail(
    df: pd.DataFrame,
    metrics: Dict[str, Dict[str, float]],
    status: Optional[Dict[str, Dict[str, str]]],
    reasons: Optional[Dict[str, Dict[str, Dict[str, Any]]]],
) -> pd.DataFrame:
    """
    【功能】組出 output_detail.csv 的內容
    【輸入】與 export_combined_report() 完全相同的四樣東西
    【輸出】欄序為 身分欄 ＋ question ＋（指標, 指標 狀態, 指標 理由, 指標 證據）× N
    【約束】Q 編號一律為【位置序】，與 export_combined_report() 同一套規則；
            不可用 df.iterrows() 的 label——篩選過列的 df index 不連續，
            兩份報表會各自算出不同的 Q 編號而彼此對不上
    【約束】指標欄依 METRIC_COLUMNS 排序，不可用 metrics 的插入序，理由同上
    【約束】**狀態 ⊕ 理由**：分數為 NaN 時理由與證據一律留空。那一格沒有分數，
            也就沒有「這個分數怎麼來的」可講；留著明細會與狀態欄互相矛盾。
            本規則在此集中實施，不散落到各指標的措辭函式裡
    """
    ids = [c for c in IDENTITY_COLUMNS if c in df.columns]
    registry = [(key, name) for key, name in METRIC_COLUMNS if name in metrics]

    rows: List[Dict[str, Any]] = []
    for pos, (_, row) in enumerate(df.iterrows()):
        q = f"Q{pos+1}"
        record: Dict[str, Any] = {c: row[c] for c in ids}
        record[ENGINE_QUESTION] = row[ENGINE_QUESTION]
        for _key, name in registry:
            score = metrics[name].get(q, float("nan"))
            state = status_text(score, ((status or {}).get(name) or {}).get(q))
            if state:
                reason, evidence = "", ""
            else:
                reason, evidence = describe(((reasons or {}).get(name) or {}).get(q))
            record[name] = score
            record[f"{name}{STATUS_SUFFIX}"] = state
            record[f"{name}{REASON_SUFFIX}"] = reason
            record[f"{name}{EVIDENCE_SUFFIX}"] = evidence
        rows.append(record)

    columns = ids + [ENGINE_QUESTION]
    for _key, name in registry:
        columns += [
            name,
            f"{name}{STATUS_SUFFIX}",
            f"{name}{REASON_SUFFIX}",
            f"{name}{EVIDENCE_SUFFIX}",
        ]
    return pd.DataFrame(rows, columns=columns)


def write_detail_report(
    df: pd.DataFrame,
    metrics: Dict[str, Dict[str, float]],
    status: Optional[Dict[str, Dict[str, str]]],
    reasons: Optional[Dict[str, Dict[str, Dict[str, Any]]]],
    path: str,
) -> Optional[str]:
    """
    【功能】產出 output_detail.csv
    【輸出】實際寫出的路徑；沒有任何可寫的內容時回傳 None（【不建立空檔】）
    【約束】空表不寫檔：系統測試 OL-06 斷言「沒產出報表時產出資料夾必須是空的」，
            留一個只有表頭的檔案會讓「這次沒跑出東西」看起來像跑出來了
    【約束】缺值一律寫字面 "NaN"，與 output_report.csv 相同——
            留白在 Excel 中與 0 難以區分
    """
    detail = build_detail(df, metrics, status, reasons)
    if detail.empty:
        logger.info("[評分理由] 本次沒有可寫出的逐題明細，略過 output_detail.csv。")
        return None
    _ensure_parent_dir(path)
    _write_csv(detail, path, na_rep="NaN")
    logger.info(f"Detail report exported → {path}")
    return path


# ---------------------------------------------------------------------------
# 自我檢查：python -m generative_model_eval.detail_report
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile

    frame = pd.DataFrame(
        {"stem_id": [1, 2], "question": ["台達電的EPS", "聯電營業利益率"]}
    )
    scores = {"RAG Response Faithfulness": {"Q1": 0.5, "Q2": float("nan")}}
    states = {"RAG Response Faithfulness": {"Q2": "缺值：context"}}
    facts = {
        "RAG Response Faithfulness": {
            "Q1": {
                "key": "faithfulness",
                "mode": "basic",
                "score": 0.5,
                "unit": "句",
                "threshold": 0.6,
                "supported": 1,
                "total": 2,
                "items": [
                    ["每股盈餘七元", True, "相似度 0.8100"],
                    ["毛利率約三成", False, "相似度 0.2100"],
                ],
            },
            "Q2": {"key": "faithfulness", "mode": "basic", "score": float("nan")},
        }
    }

    table = build_detail(frame, scores, states, facts)
    assert list(table.columns) == [
        "stem_id",
        "question",
        "RAG Response Faithfulness",
        "RAG Response Faithfulness 狀態",
        "RAG Response Faithfulness 理由",
        "RAG Response Faithfulness 證據",
    ], list(table.columns)

    # 有分數 → 狀態留空、理由有字，且理由要說得出分子分母
    assert table.loc[0, "RAG Response Faithfulness 狀態"] == ""
    assert "1/2 = 0.5000" in table.loc[0, "RAG Response Faithfulness 理由"]
    assert "毛利率約三成" in table.loc[0, "RAG Response Faithfulness 證據"]
    # 證據優先列未通過的那幾條，通過的不佔版面
    assert "每股盈餘七元" not in table.loc[0, "RAG Response Faithfulness 證據"]

    # NaN → 狀態有字、理由與證據一律留空（狀態 ⊕ 理由）
    assert table.loc[1, "RAG Response Faithfulness 狀態"] == "缺值：context"
    assert table.loc[1, "RAG Response Faithfulness 理由"] == ""
    assert table.loc[1, "RAG Response Faithfulness 證據"] == ""

    with tempfile.TemporaryDirectory() as tmp:
        out = write_detail_report(
            frame, scores, states, facts, os.path.join(tmp, DETAIL_FILENAME)
        )
        assert out and os.path.exists(out)
        back = pd.read_csv(out, encoding="utf-8-sig")
        assert len(back) == 2
        # 缺值寫字面 NaN，與 output_report.csv 一致
        raw = open(out, encoding="utf-8-sig").read()
        assert "NaN" in raw

    print("detail_report 自我檢查通過")
