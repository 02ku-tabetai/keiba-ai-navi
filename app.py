import sys
import os
import json
import subprocess
from datetime import datetime, timedelta
import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb

from betting_engine import (
    ALL_TICKET_TYPES,
    build_ai_recommended_plan,
    build_custom_ticket_plan,
    calc_race_confidence,
    compute_calibrated_probs,
    generate_buy_skip_reason,
    load_calibration_params,
)

st.set_page_config(
    page_title="AI競馬ナビ",
    page_icon="🐎",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }
    div[data-testid="stRadio"] label,
    div[data-testid="stCheckbox"] label {
        padding: 0.55rem 0.7rem;
        border-radius: 0.6rem;
        width: 100%;
        font-size: 1rem;
    }
    div[data-testid="stButton"] button {
        min-height: 3rem;
        font-size: 1rem;
        font-weight: 700;
        border-radius: 0.65rem;
    }
    .ticket-card {
        border: 1px solid #cbd5e1;
        border-left: 5px solid #0f766e;
        background: #ffffff;
        border-radius: 0.7rem;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.55rem;
    }
    .ticket-top {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.5rem;
    }
    .ticket-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
    }
    .ticket-bet {
        font-size: 1.15rem;
        font-weight: 800;
        color: #0f766e;
        white-space: nowrap;
    }
    .ticket-meta {
        font-size: 0.9rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🐎 主観ゼロ：AI競馬ナビ")
st.caption(
    "3年分の重賞（38特徴量＋Platt補正）を学習したAIが、勝率×複勝率のバランス選定と100円単位トリガミ防止配分で買い目を提示します。"
)

GRADE_SCORE_MAP = {
    "G1": 5.0, "G2": 4.0, "G3": 3.0, "L": 2.3, "OP": 2.0,
    "3勝": 1.6, "2勝": 1.3, "1勝": 1.0, "未勝利": 0.6, "新馬": 0.6, "一般": 1.2,
}

NEW_FEATURES = [
    "num_horses", "distance", "is_turf", "race_grade_lv", "umaban_ratio", "num_past",
    "last1_rank", "last1_margin", "last1_grade", "dist_change", "is_surf_change",
    "avg3_rank", "best3_rank", "avg3_margin", "min3_margin", "avg3_last3f", "avg3_grade",
    "win_rate_5", "top3_rate_5", "graded_exp_5", "same_cond_rate",
    "j_win_rate", "j_top3_rate", "z_last3f", "z_margin", "z_grade",
    "impost", "impost_diff_race", "impost_weight_ratio", "age", "is_female", "weight_diff", "weight_diff_abs",
    "days_since_last", "avg3_fcr", "race_front_ratio", "heavy_baba_rate", "last1_pop_gap",
]


@st.cache_resource
def load_ai_models(model_mtime: float):
    if not os.path.exists("model_win.txt") or not os.path.exists("model_top3.txt") or not os.path.exists("model_rank.txt"):
        return None, None, None
    return (
        lgb.Booster(model_file="model_win.txt"),
        lgb.Booster(model_file="model_top3.txt"),
        lgb.Booster(model_file="model_rank.txt"),
    )


@st.cache_data
def build_jockey_stats(list_mtime: float, stats_mtime: float):
    jockey_history = {}
    if os.path.exists("target_races_3years.json"):
        with open("target_races_3years.json", "r", encoding="utf-8") as f:
            races = json.load(f)
        races_chrono = sorted(races, key=lambda r: (str(r.get("date_raw", "")), str(r.get("race_id", ""))))
        for r_info in races_chrono:
            r_id = r_info["race_id"]
            rf, resf = f"race_v3_{r_id}.json", f"result_v2_{r_id}.json"
            if not os.path.exists(rf) or not os.path.exists(resf):
                continue
            with open(rf, "r", encoding="utf-8") as f:
                rdata = json.load(f)
            with open(resf, "r", encoding="utf-8") as f:
                top3 = json.load(f).get("top3", [])
            if len(top3) < 3:
                continue
            for h in rdata.get("horses", []):
                u = int(h["馬番"])
                j = str(h.get("騎手", "-"))
                if j not in jockey_history:
                    jockey_history[j] = {"runs": 0, "wins": 0, "top3": 0}
                jockey_history[j]["runs"] += 1
                if u == top3[0]:
                    jockey_history[j]["wins"] += 1
                if u in top3:
                    jockey_history[j]["top3"] += 1
    if not jockey_history and os.path.exists("jockey_stats.json"):
        with open("jockey_stats.json", "r", encoding="utf-8") as f:
            jockey_history = json.load(f)
    return jockey_history


def compute_37_features(race_data: dict, jockey_history: dict, race_date_str: str) -> pd.DataFrame:
    horses = race_data.get("horses", [])
    today_surf = race_data.get("surface", "")
    today_dist = race_data.get("distance", 0)
    today_baba = race_data.get("baba", "良")
    is_heavy_today = 1 if today_baba in ("稍", "重", "不") else 0
    race_grade_lv = race_data.get("race_grade_lv", 1)
    num_horses = len(horses)

    rows = []
    for h in horses:
        umaban = int(h["馬番"])
        jockey = str(h.get("騎手", "-"))
        past_list = h.get("過去詳細", [])

        j_stat = jockey_history.get(jockey, {"runs": 0, "wins": 0, "top3": 0})
        j_win_rate = (j_stat["wins"] + 5 * 0.07) / (j_stat["runs"] + 5)
        j_top3_rate = (j_stat["top3"] + 5 * 0.22) / (j_stat["runs"] + 5)

        impost = h.get("斤量") if h.get("斤量") is not None else np.nan
        horse_w = h.get("馬体重")
        impost_weight_ratio = (
            (float(impost) / float(horse_w) * 100.0)
            if (impost is not None and not np.isnan(impost) and horse_w is not None and float(horse_w) > 0)
            else np.nan
        )
        age = h.get("齢") if h.get("齢") is not None else np.nan
        is_female = 1 if h.get("性") == "牝" else 0
        w_diff = h.get("体重増減", 0) or 0

        num_past = len(past_list)
        if num_past > 0:
            p1 = past_list[0]
            last1_rank = p1.get("rank", 10)
            last1_margin = p1.get("margin") if p1.get("margin") is not None else 1.5
            last1_grade = GRADE_SCORE_MAP.get(p1.get("grade", "一般"), 1.2)
            dist_change = (today_dist - p1.get("distance", today_dist)) if (today_dist and p1.get("distance")) else 0
            is_surf_change = 1 if (today_surf and p1.get("surface") and p1["surface"] != today_surf) else 0
            last1_pop_gap = (p1["pop"] - last1_rank) if p1.get("pop") else 0

            days_since_last = np.nan
            if p1.get("date") and race_date_str:
                try:
                    d1 = datetime.strptime(p1["date"], "%Y.%m.%d")
                    d2 = datetime.strptime(race_date_str[:8], "%Y%m%d")
                    days_since_last = (d2 - d1).days
                except Exception:
                    pass

            ranks_3 = [p.get("rank", 10) for p in past_list[:3]]
            margins_3 = [p["margin"] for p in past_list[:3] if p.get("margin") is not None]
            l3fs_3 = [p["last3f"] for p in past_list[:3] if p.get("last3f") is not None]
            grades_3 = [GRADE_SCORE_MAP.get(p.get("grade", "一般"), 1.2) for p in past_list[:3]]

            avg3_rank = float(np.mean(ranks_3))
            best3_rank = float(np.min(ranks_3))
            avg3_margin = float(np.mean(margins_3)) if margins_3 else 1.5
            min3_margin = float(np.min(margins_3)) if margins_3 else 1.5
            avg3_last3f = float(np.mean(l3fs_3)) if l3fs_3 else np.nan
            avg3_grade = float(np.mean(grades_3))

            fcrs = [
                (p["first_pos"] - 1) / (p["heads"] - 1)
                for p in past_list[:3]
                if p.get("first_pos") is not None and p.get("heads") and p["heads"] > 1
            ]
            avg3_fcr = float(np.mean(fcrs)) if fcrs else 0.5

            ranks_5 = [p.get("rank", 10) for p in past_list[:5]]
            win_rate_5 = sum(1 for r in ranks_5 if r == 1) / len(ranks_5)
            top3_rate_5 = sum(1 for r in ranks_5 if r <= 3) / len(ranks_5)
            graded_exp_5 = sum(1 for p in past_list[:5] if p.get("grade") in ("G1", "G2", "G3"))

            same_cond = [
                p for p in past_list
                if today_surf and p.get("surface") == today_surf
                and today_dist and p.get("distance") and abs(today_dist - p["distance"]) <= 200
            ]
            same_top3 = sum(1 for p in same_cond if p.get("rank", 10) <= 3)
            same_cond_rate = (same_top3 + 2 * 0.25) / (len(same_cond) + 2)

            if is_heavy_today:
                heavy_runs = [p for p in past_list if p.get("baba") in ("稍", "重", "不")]
                h_top3 = sum(1 for p in heavy_runs if p.get("rank", 10) <= 3)
                heavy_baba_rate = (h_top3 + 2 * 0.25) / (len(heavy_runs) + 2)
            else:
                heavy_baba_rate = same_cond_rate
        else:
            last1_rank, last1_margin, last1_grade = 8, 1.5, 1.0
            dist_change, is_surf_change, last1_pop_gap = 0, 0, 0
            days_since_last = np.nan
            avg3_rank, best3_rank, avg3_margin, min3_margin = 8.0, 8.0, 1.5, 1.5
            avg3_last3f, avg3_grade, avg3_fcr = np.nan, 1.0, 0.5
            win_rate_5, top3_rate_5, graded_exp_5 = 0.0, 0.0, 0
            same_cond_rate, heavy_baba_rate = 0.25, 0.25

        style = "逃げ" if avg3_fcr <= 0.18 else ("先行" if avg3_fcr <= 0.42 else ("差し" if avg3_fcr <= 0.72 else "追込"))
        summary_items = []
        for p in past_list[:3]:
            g = p.get("grade", "")
            gs = f"[{g}]" if g and g != "一般" else ""
            m = p.get("margin")
            ms = f"({m:+.1f}s)" if m is not None else ""
            summary_items.append(f"{gs}{p['rank']}着{ms}")

        rows.append({
            "馬番": umaban, "馬名": h["馬名"], "騎手": jockey, "脚質": style, "オッズ": h.get("オッズ"),
            "近走の根拠": " / ".join(summary_items) if summary_items else "初出走/データなし",
            "num_horses": num_horses, "distance": today_dist, "is_turf": 1 if today_surf == "芝" else 0,
            "race_grade_lv": race_grade_lv, "umaban_ratio": umaban / max(1, num_horses), "num_past": num_past,
            "last1_rank": last1_rank, "last1_margin": last1_margin, "last1_grade": last1_grade,
            "dist_change": dist_change, "is_surf_change": is_surf_change,
            "avg3_rank": avg3_rank, "best3_rank": best3_rank, "avg3_margin": avg3_margin, "min3_margin": min3_margin,
            "avg3_last3f": avg3_last3f, "avg3_grade": avg3_grade, "win_rate_5": win_rate_5, "top3_rate_5": top3_rate_5,
            "graded_exp_5": graded_exp_5, "same_cond_rate": same_cond_rate,
            "j_win_rate": j_win_rate, "j_top3_rate": j_top3_rate,
            "impost": impost, "impost_weight_ratio": impost_weight_ratio, "age": age, "is_female": is_female,
            "weight_diff": w_diff, "weight_diff_abs": abs(w_diff),
            "days_since_last": days_since_last, "avg3_fcr": avg3_fcr,
            "heavy_baba_rate": heavy_baba_rate, "last1_pop_gap": last1_pop_gap,
        })

    r_df = pd.DataFrame(rows)
    for col, new_col, invert in [("avg3_last3f", "z_last3f", True), ("avg3_margin", "z_margin", True), ("avg3_grade", "z_grade", False)]:
        valid = r_df[col].dropna()
        if len(valid) >= 2 and valid.std() > 0:
            m, s = valid.mean(), valid.std()
            r_df[new_col] = ((m - r_df[col]) / s) if invert else ((r_df[col] - m) / s)
        else:
            r_df[new_col] = 0.0

    valid_imp = r_df["impost"].dropna()
    mean_imp = valid_imp.mean() if len(valid_imp) > 0 else 55.0
    r_df["impost_diff_race"] = r_df["impost"].fillna(mean_imp) - mean_imp
    r_df["race_front_ratio"] = (r_df["avg3_fcr"] <= 0.35).sum() / max(1, len(r_df))
    return r_df


def analyze_race_update_timing(race_data: dict):
    now = datetime.now()
    r_date = race_data.get("race_date", "")
    s_time = race_data.get("start_time", "")
    fetched_str = race_data.get("fetched_at", "")
    fetched_dt = datetime.strptime(fetched_str, "%Y-%m-%d %H:%M:%S") if fetched_str else now

    horses = race_data.get("horses", [])
    weight_cnt = sum(1 for h in horses if h.get("馬体重") is not None)
    has_weights = weight_cnt > 0
    baba = race_data.get("baba", "良") or "良"

    if not r_date or not s_time:
        return {
            "start_disp": "不明",
            "fetched_disp": fetched_str[5:16] if fetched_str else "-",
            "cond_disp": f"馬場:{baba} / 馬体重:{'発表済' if has_weights else '未発表'}",
            "next_disp": "発走30分前〜15分前がおすすめ",
            "should_auto_fetch": False,
            "need_refresh_now": False,
        }

    race_dt = datetime.strptime(f"{r_date[:8]} {s_time}", "%Y%m%d %H:%M")
    t_60 = race_dt - timedelta(minutes=60)
    t_30 = race_dt - timedelta(minutes=30)
    t_15 = race_dt - timedelta(minutes=15)
    t_close = race_dt - timedelta(minutes=2)

    checkpoints = [
        (t_60, "馬体重・直前馬場発表"),
        (t_30, "発走30分前オッズ"),
        (t_15, "発走15分前(最終オッズ)"),
    ]

    passed_since_fetch = [cp for cp in checkpoints if fetched_dt < cp[0] <= now]
    upcoming = [cp for cp in checkpoints if cp[0] > now]

    if now >= race_dt:
        next_disp = "🏁 発走済み（更新終了）"
        need_now = False
    elif now >= t_close:
        next_disp = "🔥 投票締切間近！（今すぐ買いましょう）"
        need_now = len(passed_since_fetch) > 0
    elif passed_since_fetch:
        cp_name = passed_since_fetch[-1][1]
        next_disp = f"🔔 更新時期到達（{cp_name}）！今すぐ更新推奨"
        need_now = True
    elif upcoming:
        nxt_dt, nxt_label = upcoming[0]
        rem = nxt_dt - now
        if rem.days > 0:
            rem_str = f"あと{rem.days}日{rem.seconds // 3600}時間"
        elif rem.seconds >= 3600:
            rem_str = f"あと{rem.seconds // 3600}時間{(rem.seconds % 3600) // 60}分"
        else:
            rem_str = f"あと{max(1, rem.seconds // 60)}分"
        next_disp = f"⏰ {nxt_dt.strftime('%m/%d %H:%M')}（{nxt_label} / {rem_str}）"
        need_now = False
    else:
        next_disp = f"🔥 最終確認完了！（発走 {s_time} まで購入OK）"
        need_now = False

    should_auto = need_now and ((now - fetched_dt).total_seconds() >= 180) and (now < race_dt)

    return {
        "start_disp": f"{race_dt.strftime('%m/%d %H:%M')} 発走",
        "fetched_disp": fetched_dt.strftime("%m/%d %H:%M"),
        "cond_disp": f"馬場:{baba} / 馬体重:{'発表済(' + str(weight_cnt) + '頭)' if has_weights else '未発表(60分前発表)'}",
        "next_disp": next_disp,
        "should_auto_fetch": should_auto,
        "need_refresh_now": need_now,
    }


def render_plan_result(
    plan: dict,
    budget: int,
    has_odds: bool,
    is_strong_stage: bool = True,
    race_name: str = "",
):
    """Render purchase plan, reason summary, one-click copy box, and excluded list."""
    summary_msg = generate_buy_skip_reason(plan, is_strong_stage=is_strong_stage, has_odds=has_odds)

    if plan["status"] == "EMPTY":
        st.info(plan["title"])
        st.write(plan["reason"])
        return

    if plan["status"] == "SKIP":
        st.error(plan["title"])
        if summary_msg:
            st.warning(summary_msg)
        st.write(plan["reason"])
        if plan.get("excluded"):
            with st.expander("🛡️ 自動除外された買い目の理由を見る", expanded=False):
                for ex in plan["excluded"]:
                    st.write(f"- **{ex['ticket_type']} {ex['nums_disp']}**（{ex['names_disp']}）: {ex.get('exclude_reason', '-')}")
        return

    st.success(plan["title"])
    if summary_msg:
        st.info(summary_msg)
    st.write(plan["reason"])

    tickets = plan["tickets"]
    total_bet = plan["total_bet"]

    if has_odds:
        min_ret = min(t["ret_low"] for t in tickets)
        max_ret_single = max(t["ret_high"] for t in tickets)
        sum_ret_high = sum(t["ret_high"] for t in tickets)
        min_profit = min_ret - total_bet

        m1, m2 = st.columns(2)
        with m1:
            st.metric("💴 合計購入金額", f"{total_bet:,}円", f"予算 {budget:,}円 以内")
        with m2:
            st.metric(
                "🛡️ 最低払戻目安",
                f"約 {min_ret:,}円",
                f"純利益 {min_profit:+,}円（トリガミ防止済）",
            )
        st.caption(
            f"💎 最大想定払戻：約 {max_ret_single:,}〜{sum_ret_high:,}円"
            f"（単体的中 最大回収率 {int(max_ret_single / max(1, total_bet) * 100)}%）"
        )

    st.subheader(f"🧾 購入予定リスト（{len(tickets)}点 / 計{total_bet:,}円）")
    rows = []
    for idx, t in enumerate(tickets, 1):
        if has_odds and t["odds_low"] is not None:
            if t["ticket_type"] == "単勝":
                card_odds = f"単勝 {t['odds_low']:.1f}倍"
                card_ret = f"払戻目安 約{t['ret_low']:,}円"
                tbl_odds = f"{t['odds_low']:.1f}倍"
                tbl_ret = f"約 {t['ret_low']:,}円"
            else:
                card_odds = f"想定 {t['odds_low']:.1f}〜{t['odds_high']:.1f}倍"
                card_ret = f"払戻目安 約{t['ret_low']:,}〜{t['ret_high']:,}円"
                tbl_odds = f"{t['odds_low']:.1f}〜{t['odds_high']:.1f}倍"
                tbl_ret = f"約 {t['ret_low']:,}〜{t['ret_high']:,}円"
        else:
            card_odds, tbl_odds = "オッズ発売前", "発売前"
            card_ret, tbl_ret = "発売後に自動算出", "オッズ発売後に算出"

        st.markdown(
            f"""
            <div class="ticket-card">
                <div class="ticket-top">
                    <div class="ticket-title">{idx}. [{t['ticket_type']}] {t['nums_disp']}</div>
                    <div class="ticket-bet">{t['bet']:,}円</div>
                </div>
                <div class="ticket-meta">{t['names_disp']} ／ {card_odds} ／ {card_ret}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        rows.append({
            "式別": t["ticket_type"],
            "買い目": t["nums_disp"],
            "馬名": t["names_disp"],
            "金額": f"{t['bet']:,}円",
            "想定オッズ": tbl_odds,
            "払戻目安": tbl_ret,
        })

    header_title = f"【{race_name}】" if race_name else "【AI購入リスト】"
    copy_lines = [f"{header_title} 計{len(tickets)}点 / 合計 {total_bet:,}円"]
    for idx, t in enumerate(tickets, 1):
        ret_hint = f" (払戻目安 約{t['ret_low']:,}円〜)" if (has_odds and t.get("ret_low")) else ""
        copy_lines.append(f"{idx}. [{t['ticket_type']}] {t['nums_disp']} ({t['names_disp']}) : {t['bet']:,}円{ret_hint}")
    st.markdown("**📋 ネット投票・メモ用 ワンクリックコピー**")
    st.code("\n".join(copy_lines), language=None, wrap_lines=True)
    st.caption("⬆️ 枠の右上のコピーを押すと、そのままスマホやメモに貼り付けられます。")

    with st.expander("📊 一覧テーブル表示（PC・横画面向け）", expanded=False):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    if plan.get("excluded"):
        with st.expander(f"🛡️ トリガミ防止のため自動除外された候補（{len(plan['excluded'])}点）", expanded=False):
            for ex in plan["excluded"]:
                st.write(f"- **{ex['ticket_type']} {ex['nums_disp']}**（{ex['names_disp']}）: {ex.get('exclude_reason', '-')}")

    if has_odds:
        st.caption("※ 単勝以外のオッズ・払戻目安は現在の単勝オッズから過去重賞380戦の実払戻係数で保守的に算出した想定値です。確定オッズにより変動します。")


def render_performance_tab():
    """Render past backtest ROI, cumulative P&L chart, monthly stats, and recent race log."""
    st.subheader("📊 過去重賞バックテスト実績・回収率ダッシュボード")
    if not os.path.exists("performance_summary.json"):
        st.info("まだ実績データ（`performance_summary.json`）が生成されていません。ローカル環境で `python generate_perf_summary.py` を実行すると表示されます。")
        return

    with open("performance_summary.json", "r", encoding="utf-8") as f:
        perf = json.load(f)

    cal_note = "＋Platt確率補正" if perf.get("calibration_method") else ""
    st.caption(
        f"※ 厳密な時系列学習（前日以前のみ騎手集計）{cal_note}＋現行「AIおすすめ（案3基準・1レース上限{perf.get('budget_per_race', 3000):,}円）」の検証結果"
        f"（生成日時: {perf.get('generated_at', '-')}）"
    )

    scope_label = st.radio(
        "表示する検証期間",
        options=["🌟 完全未知テスト（直近100戦）", "📚 検証＋テスト全体（直近156戦）"],
        horizontal=True,
    )
    block = perf["test_100"] if scope_label.startswith("🌟") else perf["all_156"]
    sm = block["summary"]

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.metric("📈 回収率 (ROI)", f"{sm['roi_pct']:.1f}%", f"総払戻 {sm['total_payout']:,}円")
    with r1c2:
        st.metric("💰 累計純利益", f"{sm['profit']:+,}円", f"投資 {sm['total_cost']:,}円")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.metric("🎯 参戦・的中率", f"{sm['hit_rate_pct']:.1f}%", f"{sm['buy_count']}戦参戦 / {sm['hits']}勝（見送り{sm['skip_count']}）")
    with r2c2:
        st.metric("🛡️ 的中時トリガミ", f"{sm['torigami_count']} / {sm['hits']}回", "0回（完全回避）" if sm["torigami_count"] == 0 else "要確認")

    st.caption(f"集計期間：{sm.get('period_start', '')} 〜 {sm.get('period_end', '')}（全 {sm['total_races']} 重賞）")

    curve = block.get("curve", [])
    if curve:
        st.markdown("### 📈 累計収支の推移（参戦レース順）")
        df_curve = pd.DataFrame(curve).set_index("label")
        st.line_chart(df_curve[["cum_profit"]], width="stretch")

    monthly = block.get("monthly", [])
    stages = block.get("stages", [])

    if monthly:
        st.markdown("### 🗓️ 月別回収率（%）")
        df_m = pd.DataFrame(monthly)
        st.bar_chart(df_m.set_index("month")[["roi_pct"]], width="stretch")
        df_m_disp = df_m.rename(columns={
            "month": "年月", "total_races": "重賞数", "buys": "参戦",
            "hits": "的中", "cost": "投資(円)", "payout": "払戻(円)",
            "profit": "収支(円)", "roi_pct": "回収率(%)",
        })
        st.dataframe(df_m_disp, hide_index=True, width="stretch")

    if stages:
        st.markdown("### 🎯 ステージ別成績")
        df_st = pd.DataFrame(stages).rename(columns={
            "stage": "ステージ", "total_races": "対象数", "buys": "参戦",
            "skips": "見送り", "hits": "的中", "hit_rate_pct": "的中率(%)",
            "profit": "収支(円)", "roi_pct": "回収率(%)",
        })[["ステージ", "対象数", "参戦", "見送り", "的中", "的中率(%)", "回収率(%)", "収支(円)"]]
        st.dataframe(df_st, hide_index=True, width="stretch")

    records = block.get("records", [])
    if records:
        st.markdown("### 🧾 直近レース判定＆損益履歴（新しい順）")
        show_only_buy = st.checkbox("参戦レースのみ表示（見送りを隠す）", value=False, key="perf_only_buy")
        rec_rows = [r for r in records if (not show_only_buy or r["status"] == "参戦")]
        df_r = pd.DataFrame(rec_rows[:50]).rename(columns={
            "date": "開催日", "race_name": "レース名", "stage": "ステージ",
            "status": "判定", "tickets_disp": "推奨買い目", "cost": "投資(円)",
            "payout": "払戻(円)", "profit": "損益(円)",
        })[["開催日", "レース名", "ステージ", "判定", "推奨買い目", "投資(円)", "払戻(円)", "損益(円)"]]
        st.dataframe(df_r, hide_index=True, width="stretch")


# ==========================================
# サイドバー（学習データ管理 & 実行環境判定）
# ==========================================
IS_CLOUD_READONLY = (
    (os.environ.get("KEIBA_READONLY") == "1")
    or (sys.platform != "win32" and os.path.exists("/mount/src"))
    or (not os.path.exists("fetch_race.py"))
)
has_fetch_script = os.path.exists("fetch_race.py") and not IS_CLOUD_READONLY
has_update_script = os.path.exists("update_ai.py") and not IS_CLOUD_READONLY

with st.sidebar:
    st.header("🧠 AI学習データ")
    if os.path.exists("ai_history.json"):
        with open("ai_history.json", "r", encoding="utf-8") as f:
            hist = json.load(f)
        if hist:
            latest = hist[-1]
            st.metric("学習済み重賞数", f"{latest['total_races']} レース", f"計 {latest['total_horses']:,} 頭")
    if load_calibration_params() is not None:
        st.caption("📐 Platt確率キャリブレーション補正：有効")
    if has_update_script:
        if st.button("🔄 AIを手動で再学習", width="stretch"):
            with st.spinner("最新重賞で再学習中..."):
                subprocess.run([sys.executable, "update_ai.py"], check=True)
            st.success("完了しました！")
            st.rerun()
    else:
        st.caption("☁️ 閲覧専用モード（学習済みモデルで推論表示中）")

    st.divider()
    st.subheader(f"📋 判定特徴量（全{len(NEW_FEATURES)}項目）")
    st.caption("※ すべて出走前の客観データのみで推論（主観・オッズ非依存で実力を評価）")

    FEATURE_GROUPS = [
        ("レース条件・枠（6項目）", [
            ("num_horses", "出走頭数"),
            ("distance", "距離"),
            ("is_turf", "芝/ダート区分"),
            ("race_grade_lv", "レース格（G1/G2/G3）"),
            ("umaban_ratio", "馬番比率（内外位置）"),
            ("num_past", "過去走データ数"),
        ]),
        ("近走成績・末脚・格（12項目）", [
            ("last1_rank", "前走着順"),
            ("last1_margin", "前走着差"),
            ("last1_grade", "前走レース格"),
            ("avg3_rank", "近3走平均着順"),
            ("best3_rank", "近3走最高着順"),
            ("avg3_margin", "近3走平均着差"),
            ("min3_margin", "近3走最小着差"),
            ("avg3_last3f", "近3走平均上がり3F"),
            ("avg3_grade", "近3走平均レース格"),
            ("win_rate_5", "近5走勝率"),
            ("top3_rate_5", "近5走3着内率"),
            ("graded_exp_5", "近5走の重賞出走数"),
        ]),
        ("コース・距離・馬場適性（5項目）", [
            ("dist_change", "前走からの距離増減"),
            ("is_surf_change", "芝⇔ダート替わり"),
            ("same_cond_rate", "同条件（同馬場・距離±200m）3着内率"),
            ("heavy_baba_rate", "道悪（稍重〜不良）適性"),
            ("days_since_last", "前走からの休み明け日数"),
        ]),
        ("展開・レース内相対指標（6項目）", [
            ("avg3_fcr", "近3走の道中位置取り（脚質）"),
            ("race_front_ratio", "レース内の逃げ・先行馬比率"),
            ("z_last3f", "上がり3F（レース内偏差値）"),
            ("z_margin", "近3走着差（レース内偏差値）"),
            ("z_grade", "近走相手レベル（レース内偏差値）"),
            ("last1_pop_gap", "前走人気と着順のギャップ"),
        ]),
        ("馬体・属性・騎手（9項目）", [
            ("impost", "斤量"),
            ("impost_diff_race", "レース平均との斤量差"),
            ("impost_weight_ratio", "斤量÷馬体重比（負荷率%）"),
            ("age", "馬齢"),
            ("is_female", "牝馬フラグ"),
            ("weight_diff", "馬体重増減"),
            ("weight_diff_abs", "馬体重増減（絶対値）"),
            ("j_win_rate", "騎手重賞勝率"),
            ("j_top3_rate", "騎手重賞3着内率"),
        ]),
    ]

    for g_title, items in FEATURE_GROUPS:
        with st.expander(g_title, expanded=False):
            for key, jp_name in items:
                st.markdown(f"- **{jp_name}** (`{key}`)")

    st.divider()
    with st.expander("📱 スマホのホーム画面にアプリ追加", expanded=False):
        st.markdown(
            "**iPhone (Safari)**\n"
            "1. 下の共有ボタン（□↑）をタップ\n"
            "2. **「ホーム画面に追加」** を選択\n\n"
            "**Android (Chrome)**\n"
            "1. 右上メニュー（⋮）をタップ\n"
            "2. **「ホーム画面に追加」**（またはアプリをインストール）を選択"
        )

# ==========================================
# モデル読み込み
# ==========================================
m_mtime = os.path.getmtime("model_rank.txt") if os.path.exists("model_rank.txt") else 0.0
l_mtime = os.path.getmtime("target_races_3years.json") if os.path.exists("target_races_3years.json") else 0.0
j_mtime = os.path.getmtime("jockey_stats.json") if os.path.exists("jockey_stats.json") else 0.0
model_win, model_top3, model_rank = load_ai_models(m_mtime)

if model_win is None or model_top3 is None or model_rank is None:
    st.warning("⚠️ 先に PowerShell で `python update_ai.py` を1回実行して、AIモデルを作成してください！")
    st.stop()

jockey_history = build_jockey_stats(l_mtime, j_mtime)
now_dt = datetime.now()

race_date_str = now_dt.strftime("%Y%m%d")

tab_predict, tab_perf = st.tabs(["🎯 予想＆買い目", "📊 過去実績・回収率"])

with tab_predict:
    # ==========================================
    # 1. レース選択
    # ==========================================
    if has_fetch_script:
        st.subheader("1️⃣ 予想するレースを選ぶ")
        with st.container(border=True):
            c_date, c_btn = st.columns([2, 1])
            with c_date:
                default_date = now_dt.date() + timedelta(days=1) if now_dt.weekday() == 5 else now_dt.date()
                sel_date = st.date_input("開催日を選ぶ", value=default_date)
            with c_btn:
                st.write("")
                st.write("")
                if st.button("📅 この日のレース一覧を取得", width="stretch"):
                    d_str = sel_date.strftime("%Y%m%d")
                    with st.spinner(f"{d_str} のレース一覧を取得中..."):
                        subprocess.run([sys.executable, "fetch_race.py", "list", d_str], check=True)
                    st.success("一覧を更新しました！")

            selected_race_id = "202605050711"
            race_date_str = sel_date.strftime("%Y%m%d")
            if os.path.exists("race_list.json"):
                with open("race_list.json", "r", encoding="utf-8") as f:
                    rl = json.load(f)
                races_opts = rl.get("races", [])
                if races_opts:
                    default_idx = 0
                    for idx, r in enumerate(races_opts):
                        if r["grade"] in ("[G1]", "[G2]", "[G3]"):
                            default_idx = idx
                            break
                    choice = st.selectbox(
                        f"レース一覧（{rl.get('date', '')} 開催）",
                        options=races_opts, index=default_idx, format_func=lambda x: x["label"],
                    )
                    selected_race_id = choice["race_id"]
                    race_date_str = rl.get("date", race_date_str)

            race_id = st.text_input("選択中のレースID", value=selected_race_id)
            if st.button("📡 最新オッズ・馬場を取得して予想！", type="primary", width="stretch"):
                with st.spinner("最新オッズ・馬場状態・馬体重を取得し、AI計算中（約8秒）..."):
                    subprocess.run([sys.executable, "fetch_race.py", "race", race_id, race_date_str], check=True)
                st.success("最新情報に更新しました！")

    if IS_CLOUD_READONLY:
        st.info("☁️ モバイル閲覧モード：PCで取得した最新レース・オッズのAI予想を表示しています。")

    if not os.path.exists("latest_race.json"):
        st.info("上の「📅 この日のレース一覧を取得」→ レースを選んで「📡 最新オッズ・馬場を取得して予想！」を押してください。")
    else:
        with open("latest_race.json", "r", encoding="utf-8") as f:
            race_data = json.load(f)

        if not race_data.get("horses"):
            st.warning("出走馬データがまだ取得できませんでした。")
        else:
            # ==========================================
            # オッズ・馬場・馬体重の更新タイミングと自動更新
            # ==========================================
            course_info = f"{race_data.get('surface', '')}{race_data.get('distance', '')}m" if race_data.get("distance") else ""
            baba_info = f"({race_data.get('baba', '良')})" if race_data.get("baba") else ""
            st.subheader(f"📋 {race_data['race_name']} {course_info}{baba_info}")

            upd_info = analyze_race_update_timing(race_data)

            with st.container(border=True):
                st.markdown("**📡 オッズ・馬場・馬体重の更新状況**")
                u1, u2 = st.columns(2)
                with u1:
                    st.metric("取得時刻", upd_info["fetched_disp"], upd_info["start_disp"])
                with u2:
                    st.metric("馬場・馬体重", upd_info["cond_disp"].split(" / ")[1], upd_info["cond_disp"].split(" / ")[0])
                if upd_info["need_refresh_now"]:
                    st.warning(upd_info["next_disp"])
                else:
                    st.info(upd_info["next_disp"])

                if has_fetch_script:
                    auto_watch = st.checkbox("⏰ 画面を開いたまま、次の更新タイミング（馬体重発表・30分前・15分前）になったら自動で再取得する")
                    if auto_watch:
                        @st.fragment(run_every=60)
                        def auto_refresh_watcher():
                            with open("latest_race.json", "r", encoding="utf-8") as f:
                                cur = json.load(f)
                            check = analyze_race_update_timing(cur)
                            if check["should_auto_fetch"]:
                                subprocess.run(
                                    [sys.executable, "fetch_race.py", "race", cur["race_id"], cur.get("race_date", race_date_str)],
                                    check=True,
                                )
                                st.rerun()
                        auto_refresh_watcher()
                        st.caption("🟢 自動監視ON：更新タイミングが来ると自動で最新オッズ・馬場・馬体重を取り直します。")

            # ==========================================
            # AI推論
            # ==========================================
            use_date_for_feat = race_data.get("race_date") or race_date_str
            df = compute_37_features(race_data, jockey_history, use_date_for_feat)
            raw_bin = model_win.predict(df[NEW_FEATURES], num_iteration=model_win.best_iteration)
            raw_top3 = model_top3.predict(df[NEW_FEATURES], num_iteration=model_top3.best_iteration)
            raw_rank = model_rank.predict(df[NEW_FEATURES], num_iteration=model_rank.best_iteration)

            cal_params = load_calibration_params()
            p_win_cal, p_top3_cal = compute_calibrated_probs(raw_bin, raw_top3, raw_rank, cal_params=cal_params)
            df["AI勝率"] = p_win_cal
            df["AI複勝率"] = p_top3_cal
            df["AI勝率(%)"] = (df["AI勝率"] * 100).round(1)
            df["AI複勝率(%)"] = (df["AI複勝率"] * 100).round(1)

            has_odds = df["オッズ"].notna().any()
            df["人気"] = df["オッズ"].rank(method="min").fillna(99).astype(int) if has_odds else "-"

            max_age = df["age"].max() if df["age"].notna().any() else 4
            grade_lv = race_data.get("race_grade_lv", 1)
            is_strong_stage = (max_age <= 3) or (grade_lv >= 2)

            stage_badge = (
                "🔥 AI得意ステージ（G1/G2 または 2〜3歳戦：単勝最大2点／ワイド最大2点）"
                if is_strong_stage
                else "⚠️ 慎重ステージ（古馬G3・厳選基準：軸3着内率50%以上／ワイド最大2点）"
            )
            conf = calc_race_confidence(df, is_strong_stage=is_strong_stage)

            with st.container(border=True):
                st.metric(
                    "🎯 AI自信度",
                    f"{conf['rank']}ランク（{conf['label']}）",
                    f"{conf['stars']}（スコア {conf['score']}/100）",
                )
                st.progress(conf["score"] / 100.0)
                st.write(f"**レース適性：** {stage_badge}")
                st.caption(f"根拠：{conf['summary']}")

            st.divider()
            st.subheader("2️⃣ 1レースに使う予算")
            budget = st.slider("予算（円）", min_value=500, max_value=20000, value=3000, step=500)

            # ==========================================
            # 3. 最適買い方＆券種カスタム選択
            # ==========================================
            st.divider()
            st.subheader("🎯 3️⃣ 買い方プラン（トリガミ防止・100円単位最適化）")

            if not has_odds:
                st.warning("⚠️ まだオッズ発売前のため、暫定配分を表示しています。オッズ発売後に再取得するとトリガミ防止配分が確定します。")

            buy_mode = st.radio(
                "買い方の決め方を選択",
                options=[
                    "🤖 AIおすすめにおまかせ（自動最適化・見送り判定あり）",
                    "🎛️ 券種を自分で選ぶ（5券種カスタム選択）",
                ],
                horizontal=False,
            )

            if buy_mode.startswith("🤖"):
                plan = build_ai_recommended_plan(df, budget=budget, is_strong_stage=is_strong_stage, has_odds=has_odds)
            else:
                TICKET_DESC = {
                    "単勝": "単勝（1着を当てる）",
                    "複勝": "複勝（3着以内を当てる）",
                    "ワイド": "ワイド（3着以内に2頭）",
                    "馬連": "馬連（1〜2着を当てる）",
                    "3連複": "3連複（1〜3着を当てる）",
                }
                default_checked = {"単勝": True, "複勝": True, "ワイド": True, "馬連": True, "3連複": True}
                selected_types = []
                with st.container(border=True):
                    st.markdown("**買いたい券種を選択してください（複数選択OK）**")
                    for ttype in ALL_TICKET_TYPES:
                        if st.checkbox(TICKET_DESC[ttype], value=default_checked[ttype], key=f"chk_{ttype}"):
                            selected_types.append(ttype)

                plan = build_custom_ticket_plan(
                    df,
                    selected_types=selected_types,
                    budget=budget,
                    is_strong_stage=is_strong_stage,
                    has_odds=has_odds,
                )

            render_plan_result(
                plan,
                budget=budget,
                has_odds=has_odds,
                is_strong_stage=is_strong_stage,
                race_name=race_data.get("race_name", ""),
            )

            df_disp = plan["df_scored"].sort_values("AIバランス値", ascending=False).reset_index(drop=True)
            with st.expander("🧠 AIの全馬評価データ一覧（総合スコア順・クリックで開閉）", expanded=False):
                st.dataframe(
                    df_disp[[
                        "総合順位", "馬番", "馬名", "騎手", "脚質",
                        "AI総合スコア(%)", "AI複勝率(%)", "AI勝率(%)", "オッズ", "人気", "近走の根拠",
                    ]],
                    hide_index=True,
                    width="stretch",
                )

with tab_perf:
    render_performance_tab()
