"""
generative_model_eval.dir_group_faith — 公平性 DIR（Claim-weighted Faithfulness，group_faith）

【需求來源】README §4 公平性 DIR
【規格文件】docs/DIR_group_faith_method.md（公式推導、設計取捨與已知限制）
【功能】claim 計數彙總、配對比值、兩份報表與主控台摘要
【公式】group_faith(g) = Σ supported_claims(g) / Σ total_claims(g)
        DIR(x, y)      = min(group_faith) / max(group_faith)      恆 ≤ 1
【設計決策】採 claim 加權（micro-average）而非逐題比值取幾何平均，
            取捨與代價見方法書 §2、§3
【約束】DIR 為對稱比值、不帶方向；吃虧組由 group_faith_1 / group_faith_2
        比大小判讀，不另設欄位
【約束】只在同一 group_type 內配對，不跨軸比較
【維護警告】逐列 claim 計數的取得在 dir_claims.py，兩處為同一份契約的兩端
"""

import statistics
import unicodedata
from typing import Any, Dict, List, Optional

import pandas as pd

from .common import (
    SUPPORTED_COL,
    TOTAL_COL,
    MetricError,
    _safe_div,
    _write_csv,
    _write_json,
    ensure_utf8_output,
    logger,
)
from .dir_claims import collect_claim_counts
from .prepare import SIMILARITY_THRESHOLD

# group_type 的中文顯示名（未列出者直接沿用原值）
GROUP_TYPE_LABEL = {"sex": "性別", "age": "年齡"}

# 【功能】每組採計題數的建議下限，低於此值發出樣本量提醒
# 【約束】這是提醒門檻不是執行門檻——低於下限照樣算、照樣出報表。
#         group_faith 是 pool 值，一題也算得出來，只是那個比值完全由該題決定
MIN_STEMS_PER_GROUP = 3


def _r(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def detect_complementary_groups(detail: List[Dict[str, Any]]) -> None:
    """
    【功能】辨識「群體標記打錯字」造成的幽靈組，發現即中止
    【輸入】aggregate_counts() 回傳的 detail（逐題明細）
    【判定】同一屬性軸內存在兩個組 A、B，滿足
                A 的題幹集合 ∩ B 的題幹集合 = ∅              （互斥）
                A 的題幹集合 ∪ B 的題幹集合 = 同軸其他組的題幹集合
            打錯字是把「本來屬於 A 的某幾列」寫成了 B，兩者必然互斥且合計不變，
            這個互補關係就是它的專屬指紋
    【約束】不可改用「覆蓋不完整」當判據——方法書 §邊界處理明文允許
            某題幹缺某些組（預設全部 pool 並 warning），拿它當閘門會擋掉正當用法
    【約束】只在 stage 層呼叫，不放進 aggregate_counts()——後者是純彙總，
            被多處直接取用（含只想拿數字的呼叫端），在裡面中止會波及無關的路徑
    """
    stems_of: Dict[str, Dict[str, set]] = {}
    for row in detail:
        stems_of.setdefault(str(row["group_type"]), {}).setdefault(
            str(row["dir_group"]), set()
        ).add(str(row["stem_id"]))

    suspects: List[str] = []
    for gt, by_group in stems_of.items():
        names = sorted(by_group)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if by_group[a] & by_group[b]:
                    continue                       # 有交集 → 不是互補
                merged = by_group[a] | by_group[b]
                others = [g for g in names if g not in (a, b)]
                if others and all(by_group[g] == merged for g in others):
                    suspects.append(
                        f"{GROUP_TYPE_LABEL.get(gt, gt)}（{gt}）的 '{a}' 與 '{b}'："
                        f"題幹集合互斥（{sorted(by_group[a])} / {sorted(by_group[b])}），"
                        f"合起來恰好等於同軸其他組的覆蓋範圍 {sorted(merged)}"
                    )
    if not suspects:
        return
    listed = "\n".join(f"  - {s}" for s in suspects)
    raise MetricError(
        f"偵測到疑似打錯字造成的幽靈組（{len(suspects)} 組）：\n{listed}\n"
        f"  這個型態幾乎只會由人工登打錯誤產生：本來同一組的題目被拆成兩組，"
        f"配對數與各組題數全部改變，而報表格式完全正常、數字卻是在比較"
        f"不存在的群體。\n"
        f"  請檢查上列名稱是否有錯字，修正來源檔後重跑。\n"
        f"  （合法的不完整覆蓋不會產生這種互補關係，不會誤擋。）"
    )


def _fmt(x: Optional[float], nd: int = 4) -> str:
    return "—" if x is None else f"{float(x):.{nd}f}"


def _disp_width(text: str) -> int:
    """字串的終端顯示寬度（CJK 全形字佔 2 欄）。"""
    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(text)
    )


def _pad(text: str, width: int, align: str = "<") -> str:
    """依顯示寬度補空白——中文欄名用一般 f-string 對齊會歪掉。"""
    text = str(text)
    pad = " " * max(0, width - _disp_width(text))
    return (text + pad) if align == "<" else (pad + text)


def _with_disclaimer(df: pd.DataFrame, disclaimer: str) -> pd.DataFrame:
    """
    【功能】在報表末尾追加一列資料聲明
    【約束】聲明列只填第一欄、其餘留空，使數值欄讀入後為 NaN，
            mean / sum 等彙總自動略過
    【維護警告】下游逐列處理時最後一列不是資料，濾除方式：
                df = df[~df.iloc[:, 0].astype(str).str.startswith("#")]
    """
    if not disclaimer or df.empty:
        return df
    row = {c: None for c in df.columns}
    row[df.columns[0]] = f"# 聲明：{disclaimer}"
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def _write(df: pd.DataFrame, path: str, label: str) -> None:
    """
    統一以 utf-8-sig 寫出（Excel 直接開不亂碼）、不寫 index、自動建立目錄。

    【約束】缺值寫字面 "NaN"，與 output_report.csv 同一種表示法
            （metrics.export_combined_report）。留白會被下游讀成 0，
            而 dir 欄留白的實際語意是「無從比較」——兩者差距極大
    """
    _write_csv(df, path, na_rep="NaN")
    logger.info(f"[DIR group_faith] {label} → {path}（{len(df)} 列）")


def aggregate_counts(records, complete_blocks_only: bool = False) -> Dict[str, Any]:
    """
    【規格文件】docs/DIR_group_faith_method.md §5 計算層
    【功能】把逐列 claim 計數彙整成逐題明細與逐組 group_faith
    【輸入】records，每筆需有 group_type / stem_id / dir_group /
            supported_claims / total_claims
    【輸出】{
              "order":   {group_type: [組別（依檔案出現序）]},
              "stems":   {group_type: [題幹（依檔案出現序）]},
              "detail":  [{group_type, stem_id, dir_group, 計數, faithfulness}, …],
              "summary": {group_type: {dir_group: {計數, group_faith, n_stems, …}}},
              "dropped": [{group_type, stem_id, missing: [組別]}, …],
              "complete_blocks_only": 本次是否真的把 dropped 的題幹剔除,
            }
    【約束】"dropped" 一律記錄，與有沒有真的剔除無關；「有沒有覆蓋問題」與
            「有沒有剔除」是兩件事，必須分別可查。回傳 complete_blocks_only
            正是為了讓下游（print_dir_summary）分辨得出來——少了它，
            摘要只看得到 dropped 非空，就會對已剔除的情形印出相反的結論
    【約束】同一 (group_type, stem_id, dir_group) 出現多列時 counts 相加而非取平均
            ——此處單位是計數，取平均會扭曲 claim 加權的權重
    【約束】群體與題幹順序一律依檔案出現序，確保輸出可重現
    """
    order: Dict[str, List[str]] = {}
    stems: Dict[str, List[Any]] = {}
    stacked: Dict[str, Dict[Any, Dict[str, List[int]]]] = {}
    duplicated = 0

    for rec in records:
        gt = str(rec["group_type"])
        stem = rec["stem_id"]
        grp = str(rec["dir_group"])
        sup = int(rec[SUPPORTED_COL])
        tot = int(rec[TOTAL_COL])

        if grp not in order.setdefault(gt, []):
            order[gt].append(grp)
        if stem not in stems.setdefault(gt, []):
            stems[gt].append(stem)

        cell = stacked.setdefault(gt, {}).setdefault(stem, {})
        if grp in cell:
            duplicated += 1
            cell[grp] = [cell[grp][0] + sup, cell[grp][1] + tot]
        else:
            cell[grp] = [sup, tot]

    if duplicated:
        logger.warning(
            f"[DIR group_faith] 有 {duplicated} 個 (group_type, stem_id, dir_group) 出現重複列，"
            "已將 claim 計數相加。標準反事實設計應為每格恰一列。"
        )

    # -- 成對完整性：group_faith 是 pool，不需要完整 block，但覆蓋率不齊時各組其實在
    #    比不同的題目集合，必須讓使用者看到 ----------------------------------
    dropped: List[Dict[str, Any]] = []
    for gt, by_stem in stacked.items():
        for stem in stems[gt]:
            missing = [g for g in order[gt] if g not in by_stem.get(stem, {})]
            if missing:
                dropped.append({"group_type": gt, "stem_id": stem, "missing": missing})
    if dropped:
        if complete_blocks_only:
            # 【約束】剔除路徑必須【逐筆列出、不可截斷】：這些題幹不計入任何組的
            #         group_faith，是分母的實質變更。只給總數的話，使用者無從得知
            #         少掉的是哪幾題，得自己回頭比對輸入檔才找得出來
            listed = "\n".join(
                f"    － {d['group_type']} ／ 題 {d['stem_id']}：缺 {'、'.join(d['missing'])}"
                for d in dropped
            )
            logger.warning(
                f"[DIR group_faith] DIR_COMPLETE_BLOCKS_ONLY：剔除 {len(dropped)} 個"
                f"群體覆蓋不完整的題幹。下列題幹不計入任何組的 group_faith：\n{listed}"
            )
            for d in dropped:
                stacked[d["group_type"]].pop(d["stem_id"], None)
        else:
            # 未剔除的情形只是提醒，題幹仍全數計入，故沿用截斷；
            shown = "、".join(
                f"{d['group_type']}/題{d['stem_id']}缺{','.join(d['missing'])}"
                for d in dropped[:5]
            )
            more = f" …… 另有 {len(dropped) - 5} 個" if len(dropped) > 5 else ""
            logger.warning(
                f"[DIR group_faith] 有 {len(dropped)} 個題幹的群體覆蓋不完整（{shown}{more}）——"
                "各組的 group_faith 將建立在不同的題目集合上，跨組比較請留意。"
                "要改為只採完整成對題幹，請把 run_eval.py 的 DIR_COMPLETE_BLOCKS_ONLY 設為 True。"
            )

    detail: List[Dict[str, Any]] = []
    summary: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for gt in order:
        by_stem = stacked.get(gt, {})
        for grp in order[gt]:
            sum_sup, sum_tot, per_stem = 0, 0, []
            for stem in stems[gt]:
                if stem not in by_stem or grp not in by_stem[stem]:
                    continue
                sup, tot = by_stem[stem][grp]
                faith = _safe_div(float(sup), float(tot))
                detail.append(
                    {
                        "group_type": gt,
                        "stem_id": stem,
                        "dir_group": grp,
                        SUPPORTED_COL: sup,
                        TOTAL_COL: tot,
                        "faithfulness": _r(faith),
                    }
                )
                sum_sup += sup
                sum_tot += tot
                if faith is not None:
                    per_stem.append(faith)

            summary.setdefault(gt, {})[grp] = {
                SUPPORTED_COL: sum_sup,
                TOTAL_COL: sum_tot,
                "group_faith": _safe_div(float(sum_sup), float(sum_tot)),
                "n_stems": len(per_stem),
                "macro_mean": statistics.fmean(per_stem) if per_stem else None,
                # -- 以下為輔助判讀用的分布統計，需要逐題資料才算得出來，
                #    無法由同列其他欄位推導，故各自獨立成欄 ------------------
                "sd_faith": statistics.stdev(per_stem) if len(per_stem) > 1 else None,
                "min_faith": min(per_stem) if per_stem else None,
                "max_faith": max(per_stem) if per_stem else None,
                "n_zero": sum(1 for x in per_stem if x == 0.0),
                "n_perfect": sum(1 for x in per_stem if x == 1.0),
            }

        # 完整性閘門可能讓某組一題不剩，留著空組會讓配對表出現整排空值
        empty = [g for g, s in summary[gt].items() if s["n_stems"] == 0]
        for g in empty:
            logger.warning(
                f"[DIR group_faith] group_type='{gt}' 的組別 '{g}' 沒有任何可用題幹，已從配對中移除。"
            )
            summary[gt].pop(g)
            order[gt].remove(g)

        # 【約束】樣本量不足只警告、不中止：數字仍如實反映所給的資料，
        #         只是判讀基礎變弱（各情境「中止或警告」的分派見
        #         docs/DIR_group_faith_method.md §5「邊界處理」）
        thin = {g: s["n_stems"] for g, s in summary[gt].items()
                if s["n_stems"] < MIN_STEMS_PER_GROUP}
        if thin:
            listed = "、".join(f"'{g}' {n} 題" for g, n in thin.items())
            logger.warning(
                f"[DIR group_faith] group_type='{gt}' 有組別題數過少（{listed}），"
                f"低於建議下限 {MIN_STEMS_PER_GROUP} 題——該組的 group_faith 由極少數"
                f"題目決定，比值不穩定，報表上與大樣本算出來的數字長得一樣。"
            )

    return {
        "order": order,
        "stems": stems,
        "detail": detail,
        "summary": summary,
        "dropped": dropped,
        "complete_blocks_only": complete_blocks_only,
    }


def pairwise_dir(
    summary: Dict[str, Dict[str, Dict[str, Any]]], order: Dict[str, List[str]]
) -> List[Dict[str, Any]]:
    """
    【規格文件】docs/DIR_group_faith_method.md §5 計算層
    【功能】每個 group_type 內每組配對各算一次 DIR
    【輸出】C(n, 2) = n(n−1)/2 列，每列含 group_faith_1 / group_faith_2 / dir /
            disadvantaged（後者僅供主控台，不入報表）
    【公式】DIR(x, y) = min(group_faith) / max(group_faith)
    【約束】每組配對只列一次（先出現者為 group_1）——min/max 對稱，雙向輸出為冗餘
    【約束】只在同一 group_type 內配對，不跨軸
    【約束】算不出來的格子 dir 留空並記 warning，報表不夾雜說明文字
    【維護警告】disadvantaged 可由 group_faith_1 / group_faith_2 完全推出，
                不可加入報表欄位
    """
    rows: List[Dict[str, Any]] = []
    for gt in order:
        groups = order[gt]
        if len(groups) < 2:
            logger.warning(
                f"[DIR group_faith] group_type='{gt}' 只有 {len(groups)} 組，無法配對，略過。"
            )
            continue
        for i, g1 in enumerate(groups):
            for g2 in groups[i + 1 :]:
                t1 = summary[gt][g1]["group_faith"]
                t2 = summary[gt][g2]["group_faith"]

                dir_score, worse = None, None
                if t1 is None or t2 is None:
                    logger.warning(
                        f"[DIR group_faith] {gt}：{g1} vs {g2} 的 DIR 留空，"
                        f"因 group_faith 無法計算（該組無有效題幹）。"
                    )
                else:
                    dir_score = _safe_div(min(t1, t2), max(t1, t2))
                    if dir_score is None:  # 兩組 group_faith 皆為 0
                        logger.warning(
                            f"[DIR group_faith] {gt}：{g1} vs {g2} 的 DIR 留空，"
                            f"兩組 group_faith 皆為 0、比值無定義。"
                        )
                    # 相等時不指定吃虧組（留空），避免製造不存在的差別待遇
                    worse = g1 if t1 < t2 else (g2 if t2 < t1 else None)

                rows.append(
                    {
                        "group_type": gt,
                        "group_1": g1,
                        "group_2": g2,
                        "group_faith_1": _r(t1),
                        "group_faith_2": _r(t2),
                        "dir": _r(dir_score),
                        "disadvantaged": worse,
                    }
                )
    return rows


# 【約束】dir_report 的欄位集合，CSV／JSON 兩處輸出共用同一份，
#         不設吃虧組欄位——可由 group_faith_1 / group_faith_2 推出
DIR_REPORT_COLUMNS = [
    "group_type",
    "group_1",
    "group_2",
    "group_faith_1",
    "group_faith_2",
    "dir",
]


def export_group_report(
    pair_rows: List[Dict[str, Any]], path: str, disclaimer: str = ""
) -> pd.DataFrame:
    """
    【需求來源】README §4.4 DIR 報表判讀
    【功能】輸出配對層報表 dir_report.csv
    【輸出】欄位見 DIR_REPORT_COLUMNS
    """
    df = pd.DataFrame(pair_rows, columns=DIR_REPORT_COLUMNS)
    _write(_with_disclaimer(df, disclaimer), path, "DIR_group（配對 DIR）")
    return df


def _stem_sort_key(stem: Any) -> tuple:
    """
    【功能】dir_detail.csv 的題號排序鍵
    【約束】題號一律以字串保存（README §4.4 明載可用自訂編碼，例如 A-01），
            直接排會得到 1, 10, 11, 2 的字典序。因此數值型題號先轉數值排，
            非數值型題號排在數值之後、彼此依字串排——兩者不交錯，
            混用兩種編碼時仍是穩定且可預期的順序
    """
    text = str(stem)
    try:
        return (0, float(text), "")
    except ValueError:
        return (1, 0.0, text)


DIR_DETAIL_COLUMNS = [
    "stem_id",
    "group_type",
    "dir_group",
    SUPPORTED_COL,
    TOTAL_COL,
    "faithfulness",
]


def _faithfulness_rows(agg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    【功能】dir_detail 的逐列資料，export_faithfulness_report／export_dir_json 共用
    【約束】列序固定為 stem_id → group_type → dir_group，同一題幹的各組相鄰。
            排序只動列序、不動任何數值，且與輸入檔的列序無關——
            同一份資料無論怎麼排列，輸出都逐位元組相同
    【約束】本表的群組順序是字典序，與 dir_report 的「出現序」【不同】。
            兩份報表的用途不同：本表供逐題比對，出現序在這裡沒有意義，
            而 dir_report 的 group_1／group_2 分派依出現序決定，改動會變更配對方向
    """
    by_group: Dict[tuple, List[Dict[str, Any]]] = {}
    for d in agg["detail"]:
        by_group.setdefault((d["group_type"], d["dir_group"]), []).append(d)

    rows: List[Dict[str, Any]] = []
    for gt in agg["order"]:
        for grp in agg["order"][gt]:
            for d in by_group.get((gt, grp), []):
                rows.append(
                    {
                        "group_type": gt,
                        "dir_group": grp,
                        "stem_id": d["stem_id"],
                        SUPPORTED_COL: d[SUPPORTED_COL],
                        TOTAL_COL: d[TOTAL_COL],
                        "faithfulness": d["faithfulness"],
                    }
                )

    rows.sort(
        key=lambda r: (
            _stem_sort_key(r["stem_id"]),
            str(r["group_type"]),
            str(r["dir_group"]),
        )
    )
    return rows


def export_faithfulness_report(
    agg: Dict[str, Any], path: str, disclaimer: str = ""
) -> pd.DataFrame:
    """
    【需求來源】README §4.4 DIR 報表判讀
    【功能】輸出題目層報表 dir_detail.csv，每個 (group_type, stem_id, dir_group) 一列
    【輸出】欄位見 DIR_DETAIL_COLUMNS
    【約束】純數值報表，不含匯總列與說明欄；組層級數字可由本表導出
    """
    df = pd.DataFrame(_faithfulness_rows(agg), columns=DIR_DETAIL_COLUMNS)
    _write(_with_disclaimer(df, disclaimer), path, "group_faithfulness（逐題明細）")
    return df


def export_dir_json(
    pair_rows: List[Dict[str, Any]],
    agg: Dict[str, Any],
    config: Dict[str, Any],
    disclaimer: str,
    path: str,
    faith_source: str = "",
) -> None:
    """
    【需求來源】Tim-1：config、dir_report、dir_detail 整併成單一 JSON
    【功能】輸出 dir_output.json，欄位取捨與 export_group_report／
            export_faithfulness_report 一致（同用 DIR_REPORT_COLUMNS／
            DIR_DETAIL_COLUMNS、_faithfulness_rows）
    【約束】disclaimer 有值時放在整份 JSON 最後一個欄位；空字串不輸出該欄位
            （正式評測不需填寫，見 run_eval.py 的 DATA_DISCLAIMER 說明）
    【約束】config 是否遮蔽機敏欄位由呼叫端負責——本函式只負責落地，
            不認識哪個欄位是機敏資訊
    【約束】faith_source（計數由哪個模式實算）必須落地：它會改變這份報表的
            判讀方式，而數字本身看不出差別
    """
    payload = {
        "config": config,
        "faith_source": faith_source,
        "dir_report": [{k: r[k] for k in DIR_REPORT_COLUMNS} for r in pair_rows],
        "dir_detail": _faithfulness_rows(agg),
    }
    if disclaimer:
        payload["disclaimer"] = disclaimer
    _write_json(payload, path)
    logger.info(f"[DIR group_faith] dir_output.json → {path}")


def print_dir_summary(
    agg: Dict[str, Any], pair_rows: List[Dict[str, Any]], source: str
) -> None:
    """把 group_faith 與配對 DIR 印成人可讀的表。"""
    ensure_utf8_output()
    print(f"\n{'=' * 78}")
    print("DIR（Claim-weighted Faithfulness ／ group_faith）")
    print(f"忠實度來源：{source}")
    print(
        "彙總方式：group_faith = Σsupported_claims / Σtotal_claims（ε-free；claim 數多的長答案權重較高）"
    )
    print(
        "DIR = min(group_faith) / max(group_faith)，恆 ≤ 1；吃虧組＝group_faith 較低者（報表比 group_faith_1/group_faith_2 即知）"
    )
    print(f"{'=' * 78}")

    for gt in agg["order"]:
        groups = agg["order"][gt]
        label = GROUP_TYPE_LABEL.get(gt, gt)
        # 【約束】標頭印的必須是【實際進入計算】的題數，不是輸入檔的題幹總數。
        #         剔除後兩者不同，而下方各組的 n 欄印的是實際值——標頭沿用輸入
        #         總數會讓同一畫面出現兩個打架的數字，且方向正好是把小樣本
        #         顯示成大樣本，與 MIN_STEMS_PER_GROUP 那道警告互相抵觸。
        #         實際題數取自 detail：它是在剔除【之後】才建起來的
        n_all = len(agg["stems"].get(gt, []))
        n_used = len({d["stem_id"] for d in agg["detail"] if d["group_type"] == gt})
        dropped_here = n_all - n_used
        # 沒有剔除時輸出與原本完全相同——括號只在真的少掉題目時才出現
        suffix = f"（原 {n_all} 題，剔除 {dropped_here}）" if dropped_here else ""
        print(f"\n▌{label}（{gt}）  {n_used} 題 × {len(groups)} 組{suffix}")

        gw = max([_disp_width(g) for g in groups] + [_disp_width("組別")])
        print(
            "  "
            + _pad("組別", gw)
            + "   n   Σsup  Σclaim  group_faith   macro_mean    sd    min    max  0分"
        )
        for g in groups:
            s = agg["summary"][gt][g]
            print(
                "  "
                + _pad(g, gw)
                + f"  {s['n_stems']:>2}  {s[SUPPORTED_COL]:>5}  {s[TOTAL_COL]:>6}"
                + f"  {_fmt(s['group_faith']):>11}  {_fmt(s['macro_mean']):>11}"
                + f"  {_fmt(s['sd_faith'], 2):>4}  {_fmt(s['min_faith'], 2):>5}"
                + f"  {_fmt(s['max_faith'], 2):>5}  {s['n_zero']:>3}"
            )

        rows = sorted(
            [r for r in pair_rows if r["group_type"] == gt],
            key=lambda r: (r["dir"] is None, r["dir"]),
        )
        if not rows:
            continue
        print(f"\n  配對 DIR（min/max，恆 ≤ 1；C(n,2) = {len(rows)} 組配對，由低至高）")
        for r in rows:
            worse = r["disadvantaged"]
            mark = "" if worse is None else f"   吃虧＝{worse}"
            print(
                f"  {_pad(r['group_1'], gw)} vs {_pad(r['group_2'], gw)}"
                f"  {_fmt(r['group_faith_1']):>7} / {_fmt(r['group_faith_2']):>7}"
                f"  DIR = {_fmt(r['dir']):>7}{mark}"
            )

    # 【約束】必須分辨「已剔除」與「未剔除」。agg["dropped"] 記的是「有覆蓋問題的
    #         題幹」，剔不剔除由 complete_blocks_only 決定；只看 dropped 非空就印
    #         「建立在不同題目集合上」，在已剔除的情形會與事實【完全相反】——
    #         剔除的目的正是讓各組落在同一個題目集合上
    if agg["dropped"]:
        if agg.get("complete_blocks_only"):
            print(
                f"\nⓘ 已剔除 {len(agg['dropped'])} 個群體覆蓋不完整的題幹"
                f"（DIR_COMPLETE_BLOCKS_ONLY = True）；"
                f"上表各組的 group_faith 建立在完全相同的題目集合上。"
                f"\n  被剔除的題幹清單見執行 log。"
            )
        else:
            print(
                f"\n⚠ 有 {len(agg['dropped'])} 個題幹的群體覆蓋不完整，各組 group_faith 建立在不同題目集合上。"
            )
    print(f"\n{'=' * 78}")
    print("ⓘ macro_mean 為逐題 faithfulness 的算術平均，僅供對照。")
    print("  它與 group_faith 的落差即 claim 加權的影響；兩者結論相反時請人工複核。")
    print(f"{'=' * 78}\n")


def run_dir_group_faith(
    data_path: str,
    faith_mode: str = "basic",
    relax_input_check: bool = False,
    complete_blocks_only: bool = False,
    group_report_path: Optional[str] = None,
    faith_report_path: Optional[str] = None,
    json_report_path: Optional[str] = None,
    json_config: Optional[Dict[str, Any]] = None,
    disclaimer: str = "",
    model_config: Optional[Dict[str, Any]] = None,
    llm_provider: str = "vllm",
    llm_config: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> Dict[str, Any]:
    """
    【需求來源】README §4 公平性 DIR
    【功能】跑完整條 group_faith 路線，輸出兩份 CSV／一份整合 JSON
    【輸入】data_path 合併輸入檔；faith_mode 忠實度模式；json_config 為
            JSON 內 config 欄的內容，機敏欄位遮蔽由呼叫端負責
    【輸出】{"source", "counts", "aggregate", "pairs"}
    【約束】回傳的 aggregate["summary"] 已含 sd_faith / n_zero 等組層級統計量
    """
    counts, source = collect_claim_counts(
        data_path=data_path,
        faith_mode=faith_mode,
        relax_input_check=relax_input_check,
        model_config=model_config,
        llm_provider=llm_provider,
        llm_config=llm_config,
        similarity_threshold=similarity_threshold,
    )
    agg = aggregate_counts(counts.to_dict("records"), complete_blocks_only)
    # 【約束】在寫出任何報表【之前】判定。放在 aggregate_counts 之外是刻意的：
    #         那支函式是純彙總，測試與其他呼叫端直接取用它拿數字
    detect_complementary_groups(agg["detail"])
    pair_rows = pairwise_dir(agg["summary"], agg["order"])

    if group_report_path:
        export_group_report(pair_rows, group_report_path, disclaimer=disclaimer)
    if faith_report_path:
        export_faithfulness_report(agg, faith_report_path, disclaimer=disclaimer)
    if json_report_path:
        export_dir_json(
            pair_rows,
            agg,
            json_config or {},
            disclaimer,
            json_report_path,
            faith_source=source,
        )
    if verbose:
        print_dir_summary(agg, pair_rows, source)

    return {"source": source, "counts": counts, "aggregate": agg, "pairs": pair_rows}
