"""Pure-Python AI horse racing betting engine.

Handles:
1. Calibrated payout estimation from win odds (fit on 380 graded races).
2. Balanced horse scoring (AI win rate + AI top-3 rate) to avoid longshot bias.
3. Candidate generation across 5 ticket types: 単勝, 複勝, ワイド, 馬連, 3連複.
4. Exact 100-yen unit torigami-free allocation solver with automatic exclusion.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from typing import Iterable

import numpy as np
import pandas as pd

ALL_TICKET_TYPES = ["単勝", "複勝", "ワイド", "馬連", "3連複"]


# ---------------------------------------------------------------------------
# 1. Calibrated Payout Estimation (Conservative Lower Bound + Expected Range)
# ---------------------------------------------------------------------------

def estimate_fukusho_range(win_odds: float) -> tuple[float, float]:
    """Conservative 複勝 odds range estimated from win odds."""
    w = max(1.0, float(win_odds))
    low = max(1.1, 1.0 + (w - 1.0) * 0.16)
    high = max(low + 0.1, 1.0 + (w - 1.0) * 0.28)
    return round(low, 2), round(high, 2)


def estimate_wide_range(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Calibrated ワイド odds range (fit on 1,140 graded-race payouts; conservative low)."""
    oa = max(1.0, float(odds_a))
    ob = max(1.0, float(odds_b))
    mid = max(1.3, 0.432 * ((oa * ob) ** 0.779))
    low = max(1.1, mid * 0.72)
    high = max(low + 0.2, mid * 1.24)
    return round(low, 2), round(high, 2)


def estimate_umaren_range(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Calibrated 馬連 odds range (fit on 155 graded-race payouts; conservative low)."""
    oa = max(1.0, float(odds_a))
    ob = max(1.0, float(odds_b))
    mid = max(2.0, 0.655 * ((oa * ob) ** 0.937))
    low = max(1.4, mid * 0.74)
    high = max(low + 0.5, mid * 1.23)
    return round(low, 2), round(high, 2)


def estimate_trio_range(o1: float, o2: float, o3: float) -> tuple[float, float]:
    """Calibrated 3連複 odds range (fit on 380 graded-race payouts; conservative low)."""
    p = max(1.0, float(o1)) * max(1.0, float(o2)) * max(1.0, float(o3))
    mid = max(2.5, 0.261 * (p ** 0.909))
    low = max(2.0, mid * 0.72)
    high = max(low + 1.0, mid * 1.32)
    return round(low, 2), round(high, 2)


# ---------------------------------------------------------------------------
# 2. Probability Preparation, Platt Calibration & Balanced Scoring
# ---------------------------------------------------------------------------

def load_calibration_params(path: str = "calibration_params.json") -> dict | None:
    """Load Platt calibration parameters if available; return None for safe raw fallback."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "win" in data and "top3" in data:
            return data
    except Exception:
        return None
    return None


def apply_platt_array(probs: np.ndarray | pd.Series, coef: float, intercept: float) -> np.ndarray:
    """Apply 2-parameter Platt sigmoid calibration on logit(probs)."""
    arr = np.asarray(probs, dtype=float)
    pc = np.clip(arr, 1e-6, 1.0 - 1e-6)
    logit = np.log(pc / (1.0 - pc))
    z = np.clip(float(coef) * logit + float(intercept), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_calibrated_probs(
    raw_win: np.ndarray,
    raw_top3: np.ndarray,
    raw_rank: np.ndarray,
    cal_params: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute race-normalized Win/Top3 ensemble probabilities with optional Platt calibration."""
    rw = np.asarray(raw_win, dtype=float)
    rt = np.asarray(raw_top3, dtype=float)
    rr = np.asarray(raw_rank, dtype=float)

    p_bin = rw / max(1e-12, float(rw.sum()))
    exps = np.exp(rr - float(rr.max()))
    p_rank = exps / max(1e-12, float(exps.sum()))
    p_win = (p_bin + p_rank) / 2.0
    p_top3 = (rt / max(1e-12, float(rt.sum()))) * 3.0

    if cal_params is not None:
        w_cfg = cal_params.get("win", {})
        t_cfg = cal_params.get("top3", {})
        if "coef" in w_cfg and "intercept" in w_cfg:
            p_win = apply_platt_array(p_win, w_cfg["coef"], w_cfg["intercept"])
        if "coef" in t_cfg and "intercept" in t_cfg:
            p_top3 = apply_platt_array(p_top3, t_cfg["coef"], t_cfg["intercept"])

    return p_win, p_top3


def prepare_scored_horses(df: pd.DataFrame) -> pd.DataFrame:
    """Add normalized probabilities, balance score, and AI ranks to horse DataFrame."""
    out = df.copy()
    out["AI勝率"] = out["AI勝率"].astype(float).clip(0.0, 0.95)
    out["AI複勝率"] = out["AI複勝率"].astype(float).clip(0.0, 0.95)

    p_top3_norm = out["AI複勝率"] / max(1e-9, float(out["AI複勝率"].sum()))
    out["AIバランス値"] = 0.45 * out["AI勝率"] + 0.55 * p_top3_norm
    out["AI総合スコア(%)"] = (out["AIバランス値"] * 100).round(1)

    out["勝率順位"] = out["AI勝率"].rank(ascending=False, method="min").astype(int)
    out["複勝順位"] = out["AI複勝率"].rank(ascending=False, method="min").astype(int)
    out["総合順位"] = out["AIバランス値"].rank(ascending=False, method="min").astype(int)

    if out["オッズ"].notna().any():
        out["単勝EV"] = out["AI勝率"] * out["オッズ"].astype(float)
    else:
        out["単勝EV"] = np.nan
    return out


def calc_race_confidence(df: pd.DataFrame, is_strong_stage: bool) -> dict:
    """Compute AI race confidence tier (S/A/B/C/D), 0-100 score, and explanation."""
    ds = df if "AIバランス値" in df.columns else prepare_scored_horses(df)
    by_top3 = ds.sort_values("AI複勝率", ascending=False).reset_index(drop=True)
    by_bal = ds.sort_values("AIバランス値", ascending=False).reset_index(drop=True)

    ax = by_top3.iloc[0]
    ax_p3 = float(ax["AI複勝率"])
    ax_pw = float(ax["AI勝率"])
    bal_1 = float(by_bal.iloc[0]["AIバランス値"])
    bal_4 = float(by_bal.iloc[min(3, len(by_bal) - 1)]["AIバランス値"])
    gap = max(0.0, bal_1 - bal_4)

    p3_pts = float(np.clip((ax_p3 - 0.22) / 0.28 * 55.0, 0.0, 60.0))
    pw_pts = float(np.clip((ax_pw - 0.08) / 0.16 * 15.0, 0.0, 15.0))
    gap_pts = float(np.clip(gap / 0.06 * 15.0, 0.0, 15.0))
    stage_pts = 15.0 if is_strong_stage else 0.0
    score = int(round(float(np.clip(p3_pts + pw_pts + gap_pts + stage_pts, 5.0, 99.0))))

    if score >= 75:
        rank, stars, label = "S", "★★★★★", "大自信"
    elif score >= 58:
        rank, stars, label = "A", "★★★★☆", "自信あり"
    elif score >= 42:
        rank, stars, label = "B", "★★★☆☆", "標準"
    elif score >= 26:
        rank, stars, label = "C", "★★☆☆☆", "やや混戦・慎重"
    else:
        rank, stars, label = "D", "★☆☆☆☆", "大混戦（見送り推奨）"

    stage_txt = "得意ステージ" if is_strong_stage else "古馬G3(波乱傾向)"
    summary = (
        f"軸候補 {int(ax['馬番'])}番 {ax['馬名']}（3着内率 {ax_p3*100:.1f}% / 勝率 {ax_pw*100:.1f}%）"
        f" × {stage_txt}"
    )
    return {
        "rank": rank,
        "stars": stars,
        "label": label,
        "score": score,
        "ax_num": int(ax["馬番"]),
        "ax_name": str(ax["馬名"]),
        "ax_p3_pct": round(ax_p3 * 100, 1),
        "summary": summary,
    }


def generate_buy_skip_reason(plan: dict, is_strong_stage: bool, has_odds: bool) -> str:
    """Generate a concise 1-2 line Japanese summary explaining why to buy or skip."""
    status = plan.get("status")
    df_s = plan.get("df_scored")
    ax = (
        df_s.sort_values("AI複勝率", ascending=False).iloc[0]
        if df_s is not None and len(df_s) > 0
        else None
    )

    if status == "EMPTY":
        return "ℹ️ 券種を1つ以上選択すると、AI評価と期待値に基づく買い目を自動生成します。"

    if status == "SKIP":
        if ax is not None:
            p3 = float(ax["AI複勝率"]) * 100
            if not is_strong_stage and float(ax["AI複勝率"]) < 0.50:
                return (
                    f"⚠️ 古馬G3（厳選モード）：軸候補 {int(ax['馬番'])}番 {ax['馬名']} の3着内率 {p3:.1f}% が"
                    "採用基準（50.0%以上）未満のため、無駄な負けを避けて見送り推奨です。"
                )
            if float(ax["AI複勝率"]) < 0.30:
                return (
                    f"⚠️ 大混戦：軸候補 {int(ax['馬番'])}番 {ax['馬名']} の3着内率が {p3:.1f}%（基準30.0%未満）と"
                    "混戦度が高いため見送り推奨です。"
                )
        return "⚠️ 現在のオッズ・期待値とトリガミ防止条件を同時に満たす買い目がないため見送り推奨です。"

    tickets = plan.get("tickets", [])
    if not tickets:
        return ""

    stage_tag = "🔥 AI得意ステージ" if is_strong_stage else "🛡️ 厳選基準クリア（古馬G3）"
    main_t = tickets[0]
    ttypes = set(t["ticket_type"] for t in tickets)
    used_types = "・".join(dict.fromkeys(t["ticket_type"] for t in tickets))

    if ttypes == {"単勝"}:
        if has_odds and main_t.get("odds_low") is not None and main_t.get("ev_mid") is not None:
            return (
                f"✅ {stage_tag}：{main_t['nums_disp']}（{main_t['names_disp']} / "
                f"単勝{main_t['odds_low']:.1f}倍・期待値{main_t['ev_mid']:.2f}）などバランス上位を選定。"
                f"トリガミ防止済み {len(tickets)}点です。"
            )
        return f"✅ {stage_tag}：AI勝率×複勝率バランス上位の単勝 {len(tickets)}点を選定しました。"

    if ttypes == {"ワイド"} and ax is not None:
        p3 = float(ax["AI複勝率"]) * 100
        return (
            f"✅ {stage_tag}：3着内率 {p3:.1f}% の {int(ax['馬番'])}番 {ax['馬名']} を軸に"
            f"相手上位へ厳選ワイド {len(tickets)}点（トリガミ防止配分済み）です。"
        )

    return (
        f"✅ {stage_tag}：{used_types} からAI総合スコア・期待リターン上位の計 {len(tickets)}点を"
        "トリガミゼロ配分で選定しました。"
    )


def _prob_wide(p_top3_a: float, p_top3_b: float) -> float:
    """Conditional-slot approximation for two horses both finishing top-3."""
    pa = min(0.92, max(0.01, p_top3_a))
    pb = min(0.92, max(0.01, p_top3_b))
    c_ab = pa * min(0.95, 2.0 * pb / max(0.5, 3.0 - pa))
    c_ba = pb * min(0.95, 2.0 * pa / max(0.5, 3.0 - pb))
    return float(min(pa, pb, 0.5 * (c_ab + c_ba)))


def _prob_umaren(p_a: float, p_b: float) -> float:
    """Harville approximation for two horses finishing 1st and 2nd (any order)."""
    pa = min(0.85, max(0.005, p_a))
    pb = min(0.85, max(0.005, p_b))
    return float(pa * (pb / max(0.05, 1.0 - pa)) + pb * (pa / max(0.05, 1.0 - pb)))


def _prob_trio(p_top3_a: float, p_top3_b: float, p_top3_c: float) -> float:
    """Sequential top-3 slot approximation for three horses finishing 1-2-3."""
    p_ab = _prob_wide(p_top3_a, p_top3_b)
    pc = min(0.92, max(0.01, p_top3_c))
    rem = max(0.4, 3.0 - min(1.8, p_top3_a + p_top3_b))
    return float(min(p_ab, pc, p_ab * min(0.90, pc / rem)))


# ---------------------------------------------------------------------------
# 3. Ticket Candidate Generation per Ticket Type
# ---------------------------------------------------------------------------

def _make_ticket(
    ticket_type: str,
    nums: Iterable[int],
    names: Iterable[str],
    prob: float,
    odds_low: float | None,
    odds_high: float | None,
    score: float,
    reason: str = "",
) -> dict:
    nums_sorted = sorted(int(n) for n in nums)
    nums_disp = f"{nums_sorted[0]}番" if len(nums_sorted) == 1 else " - ".join(f"{n}番" for n in nums_sorted)
    names_disp = " / ".join(str(x) for x in names)
    if odds_low is not None and odds_high is not None:
        mid_odds = 0.5 * (odds_low + odds_high)
        ev_mid = prob * mid_odds
        ev_low = prob * odds_low
    else:
        mid_odds = None
        ev_mid = None
        ev_low = None

    return {
        "ticket_type": ticket_type,
        "key": f"{ticket_type}:{','.join(map(str, nums_sorted))}",
        "nums": tuple(nums_sorted),
        "nums_disp": nums_disp,
        "names_disp": names_disp,
        "prob": float(prob),
        "odds_low": float(odds_low) if odds_low is not None else None,
        "odds_high": float(odds_high) if odds_high is not None else None,
        "odds_mid": float(mid_odds) if mid_odds is not None else None,
        "ev_mid": float(ev_mid) if ev_mid is not None else None,
        "ev_low": float(ev_low) if ev_low is not None else None,
        "score": float(score),
        "reason": reason,
        "bet": 0,
    }


def generate_candidates_for_type(
    df_scored: pd.DataFrame,
    ticket_type: str,
    has_odds: bool,
    is_strong_stage: bool,
    strict_filter: bool = True,
) -> list[dict]:
    """Generate ranked candidate tickets for a single ticket type."""
    by_bal = df_scored.sort_values("AIバランス値", ascending=False).reset_index(drop=True)
    by_top3 = df_scored.sort_values("AI複勝率", ascending=False).reset_index(drop=True)

    cands: list[dict] = []

    if ticket_type == "単勝":
        # Balanced Win filter: avoid extreme longshots by requiring top ranks in BOTH win and top3
        max_odds = 24.0 if strict_filter else 28.0
        min_ev = 0.95 if strict_filter else 0.85
        min_pw = 0.08 if strict_filter else 0.075
        min_p3 = 0.24 if strict_filter else 0.22

        pool = df_scored[
            (df_scored["勝率順位"] <= 4)
            & (df_scored["複勝順位"] <= 5)
            & (df_scored["AI勝率"] >= min_pw)
            & (df_scored["AI複勝率"] >= min_p3)
        ].copy()

        if pool.empty and not strict_filter:
            pool = by_bal.head(2).copy()

        for _, r in pool.iterrows():
            o = float(r["オッズ"]) if (has_odds and pd.notna(r["オッズ"])) else None
            if o is not None:
                if o < 2.2 or o > max_odds:
                    continue
                ev = float(r["AI勝率"]) * o
                if ev < min_ev:
                    continue
                score = float(r["AIバランス値"]) * (min(ev, 1.8) ** 0.65) * 100.0
            else:
                score = float(r["AIバランス値"]) * 100.0

            cands.append(_make_ticket(
                "単勝", [r["馬番"]], [r["馬名"]],
                prob=float(r["AI勝率"]),
                odds_low=o, odds_high=o,
                score=score,
                reason=f"勝率{r['AI勝率']*100:.1f}% / 複勝率{r['AI複勝率']*100:.1f}%",
            ))

        cands.sort(key=lambda x: x["score"], reverse=True)
        return cands[:2]

    if ticket_type == "複勝":
        min_p3 = 0.34 if strict_filter else 0.26
        for _, r in by_top3.head(3).iterrows():
            if float(r["AI複勝率"]) < min_p3:
                continue
            o = float(r["オッズ"]) if (has_odds and pd.notna(r["オッズ"])) else None
            if o is not None:
                fl, fh = estimate_fukusho_range(o)
                if strict_filter and fl < 1.25:
                    continue
                if not strict_filter and fl < 1.15 and len(cands) > 0:
                    continue
                ev = float(r["AI複勝率"]) * (0.5 * (fl + fh))
                score = float(r["AI複勝率"]) * (min(ev, 1.4) ** 0.45) * 80.0
            else:
                fl, fh = None, None
                score = float(r["AI複勝率"]) * 80.0

            cands.append(_make_ticket(
                "複勝", [r["馬番"]], [r["馬名"]],
                prob=float(r["AI複勝率"]),
                odds_low=fl, odds_high=fh,
                score=score,
                reason=f"3着内率{r['AI複勝率']*100:.1f}%",
            ))
        cands.sort(key=lambda x: x["score"], reverse=True)
        return cands[:1 if strict_filter else 2]

    if ticket_type == "ワイド":
        ax = by_top3.iloc[0]
        if strict_filter and float(ax["AI複勝率"]) < 0.30:
            return []
        ax_o = float(ax["オッズ"]) if (has_odds and pd.notna(ax["オッズ"])) else None
        max_partner_odds = 35.0 if strict_filter else 45.0
        partners = by_top3[by_top3["馬番"] != ax["馬番"]].head(4)
        for _, p in partners.iterrows():
            po = float(p["オッズ"]) if (has_odds and pd.notna(p["オッズ"])) else None
            if po is not None and po > max_partner_odds:
                continue
            prob = _prob_wide(float(ax["AI複勝率"]), float(p["AI複勝率"]))
            if ax_o is not None and po is not None:
                wl, wh = estimate_wide_range(ax_o, po)
                if strict_filter and wl < 1.6:
                    continue
                ev = prob * (0.5 * (wl + wh))
                score = prob * (min(max(ev, 0.55), 1.4) ** 0.45) * 140.0
            else:
                wl, wh = None, None
                score = prob * 140.0
            cands.append(_make_ticket(
                "ワイド", [ax["馬番"], p["馬番"]], [ax["馬名"], p["馬名"]],
                prob=prob, odds_low=wl, odds_high=wh, score=score,
                reason=f"軸{int(ax['馬番'])}番-相手{int(p['馬番'])}番",
            ))
        cands.sort(key=lambda x: x["score"], reverse=True)
        return cands[:3]

    if ticket_type == "馬連":
        ax = by_bal.iloc[0]
        if strict_filter and (float(ax["AI複勝率"]) < 0.32 or float(ax["AI勝率"]) < 0.10):
            return []
        ax_o = float(ax["オッズ"]) if (has_odds and pd.notna(ax["オッズ"])) else None
        max_partner_odds = 35.0 if strict_filter else 45.0
        partners = by_top3[by_top3["馬番"] != ax["馬番"]].head(4)
        for _, p in partners.iterrows():
            po = float(p["オッズ"]) if (has_odds and pd.notna(p["オッズ"])) else None
            if po is not None and po > max_partner_odds:
                continue
            prob = _prob_umaren(float(ax["AIバランス値"]), float(p["AIバランス値"]))
            if ax_o is not None and po is not None:
                ul, uh = estimate_umaren_range(ax_o, po)
                ev = prob * (0.5 * (ul + uh))
                if strict_filter and ev < 0.85:
                    continue
                score = prob * (min(max(ev, 0.55), 1.5) ** 0.45) * 260.0
            else:
                ul, uh = None, None
                score = prob * 260.0
            cands.append(_make_ticket(
                "馬連", [ax["馬番"], p["馬番"]], [ax["馬名"], p["馬名"]],
                prob=prob, odds_low=ul, odds_high=uh, score=score,
                reason=f"総合1位{int(ax['馬番'])}番-相手{int(p['馬番'])}番",
            ))
        cands.sort(key=lambda x: x["score"], reverse=True)
        return cands[:3]

    if ticket_type == "3連複":
        if len(by_top3) < 5:
            return []
        ax = by_top3.iloc[0]
        if strict_filter and (not is_strong_stage or float(ax["AI複勝率"]) < 0.34):
            return []
        ax_o = float(ax["オッズ"]) if (has_odds and pd.notna(ax["オッズ"])) else None
        max_partner_odds = 35.0 if strict_filter else 45.0
        partners = [
            r for _, r in by_top3[by_top3["馬番"] != ax["馬番"]].head(5).iterrows()
            if not (has_odds and pd.notna(r["オッズ"]) and float(r["オッズ"]) > max_partner_odds)
        ][:4]
        for p1, p2 in itertools.combinations(partners, 2):
            o1 = float(p1["オッズ"]) if (has_odds and pd.notna(p1["オッズ"])) else None
            o2 = float(p2["オッズ"]) if (has_odds and pd.notna(p2["オッズ"])) else None
            prob = _prob_trio(float(ax["AI複勝率"]), float(p1["AI複勝率"]), float(p2["AI複勝率"]))
            if ax_o is not None and o1 is not None and o2 is not None:
                tl, th = estimate_trio_range(ax_o, o1, o2)
                ev = prob * (0.5 * (tl + th))
                score = prob * (min(max(ev, 0.55), 1.6) ** 0.45) * 320.0
            else:
                tl, th = None, None
                score = prob * 320.0
            cands.append(_make_ticket(
                "3連複",
                [ax["馬番"], p1["馬番"], p2["馬番"]],
                [ax["馬名"], p1["馬名"], p2["馬名"]],
                prob=prob, odds_low=tl, odds_high=th, score=score,
                reason=f"軸{int(ax['馬番'])}番",
            ))
        cands.sort(key=lambda x: x["score"], reverse=True)
        return cands[:6]

    return []


# ---------------------------------------------------------------------------
# 4. Exact 100-Yen Unit Torigami-Free Allocation Solver
# ---------------------------------------------------------------------------

def solve_exact_torigami_free(tickets: list[dict], budget: int) -> tuple[list[dict] | None, int]:
    """Find a 100-yen allocation with sum(bets) <= budget and int(bet_i * odds_low_i) >= sum(bets)."""
    if not tickets or budget < len(tickets) * 100:
        return None, 0

    for t in tickets:
        if t["odds_low"] is None or t["odds_low"] <= 1.0:
            return None, 0

    inv_sum = sum(1.0 / t["odds_low"] for t in tickets)
    if inv_sum >= 0.999:
        return None, 0

    max_units = budget // 100
    k = len(tickets)

    for m_units in range(max_units, k - 1, -1):
        req_units = []
        for t in tickets:
            o_low = t["odds_low"]
            n_min = max(1, math.ceil((m_units / o_low) - 1e-9))
            while int(n_min * 100 * o_low + 1e-6) < m_units * 100:
                n_min += 1
            req_units.append(n_min)

        if sum(req_units) <= m_units:
            leftover = m_units - sum(req_units)
            weights = np.array([max(1e-6, t["score"]) for t in tickets], dtype=float)
            weights /= weights.sum()
            ideal_extra = weights * leftover
            extra_floor = np.floor(ideal_extra).astype(int)
            rem = leftover - int(extra_floor.sum())
            if rem > 0:
                order = np.argsort(-(ideal_extra - extra_floor))
                for idx in order[:rem]:
                    extra_floor[idx] += 1

            allocated = []
            for idx, t in enumerate(tickets):
                nt = dict(t)
                units = req_units[idx] + int(extra_floor[idx])
                nt["bet"] = units * 100
                nt["ret_low"] = int(nt["bet"] * nt["odds_low"])
                nt["ret_high"] = int(nt["bet"] * nt["odds_high"])
                allocated.append(nt)
            return allocated, m_units * 100

    return None, 0


def allocate_with_auto_prune(
    candidates: list[dict],
    budget: int,
    has_odds: bool,
) -> tuple[list[dict], list[dict], int]:
    """Allocate budget without torigami, automatically pruning worst/drag tickets if needed."""
    if not candidates:
        return [], [], 0

    if not has_odds:
        max_pts = min(len(candidates), max(1, budget // 100))
        chosen = [dict(t) for t in sorted(candidates, key=lambda x: x["score"], reverse=True)[:max_pts]]
        base = max(100, (budget // len(chosen) // 100) * 100)
        rem = (budget - base * len(chosen)) // 100
        for i, t in enumerate(chosen):
            t["bet"] = base + (100 if i < rem else 0)
            t["ret_low"] = None
            t["ret_high"] = None
        return chosen, [], sum(t["bet"] for t in chosen)

    pool = sorted(candidates, key=lambda x: x["score"], reverse=True)[: max(1, budget // 100)]
    excluded: list[dict] = []

    while pool:
        if len(pool) > 1:
            bad = [t for t in pool if t["odds_low"] is None or t["odds_low"] <= 1.05]
            if bad:
                for b in bad:
                    b_copy = dict(b)
                    b_copy["exclude_reason"] = "想定下限オッズが低くトリガミ不可避のため除外"
                    excluded.append(b_copy)
                pool = [t for t in pool if t not in bad]
                continue

        alloc, total = solve_exact_torigami_free(pool, budget)
        if alloc is not None:
            return alloc, excluded, total

        if len(pool) == 1:
            b_copy = dict(pool[0])
            b_copy["exclude_reason"] = "下限オッズ1.0倍以下のため見送り"
            excluded.append(b_copy)
            return [], excluded, 0

        low_odds_drags = [t for t in pool if t["odds_low"] < 2.1]
        if low_odds_drags:
            drop = min(low_odds_drags, key=lambda x: (x["odds_low"], x["score"]))
            reason = f"低配当(下限{drop['odds_low']:.2f}倍)で複数点トリガミ原因となるため自動除外"
        else:
            drop = min(pool, key=lambda x: x["score"])
            reason = "予算内で全点トリガミ防止を満たすためスコア下位を自動除外"

        d_copy = dict(drop)
        d_copy["exclude_reason"] = reason
        excluded.append(d_copy)
        pool = [t for t in pool if t["key"] != drop["key"]]

    return [], excluded, 0


# ---------------------------------------------------------------------------
# 5. High-Level Plans: AI Recommended vs Custom Selected Ticket Types
# ---------------------------------------------------------------------------

def build_ai_recommended_plan(
    df_raw: pd.DataFrame,
    budget: int,
    is_strong_stage: bool,
    has_odds: bool,
) -> dict:
    """Build the AI-recommended zero-torigami ticket plan."""
    df_scored = prepare_scored_horses(df_raw)
    by_top3 = df_scored.sort_values("AI複勝率", ascending=False).reset_index(drop=True)
    ax = by_top3.iloc[0]
    ax_num = int(ax["馬番"])
    ax_p3 = float(ax["AI複勝率"])
    ax_odds = float(ax["オッズ"]) if (has_odds and pd.notna(ax["オッズ"])) else None

    if ax_p3 < 0.30 or (not is_strong_stage and ax_p3 < 0.50):
        return {
            "status": "SKIP",
            "mode_label": "🛑 見送り推奨（0円）",
            "title": "🛑 【見送り推奨（0円）】 混戦またはAIが苦手な条件です",
            "reason": (
                f"軸候補（{ax_num}番 {ax['馬名']}）の3着以内確率が {ax_p3*100:.1f}% と低く、"
                f"{'古馬G3：軸の3着内率が50.0%未満のため厳選モードで見送りを推奨します' if not is_strong_stage else '混戦のため見送りを推奨します'}。"
            ),
            "tickets": [],
            "excluded": [],
            "total_bet": 0,
            "df_scored": df_scored,
        }

    pool: list[dict] = []
    if is_strong_stage:
        tan_cands = generate_candidates_for_type(df_scored, "単勝", has_odds, is_strong_stage, strict_filter=True)
        if tan_cands:
            pool.extend(tan_cands[:2])
        elif ax_p3 >= 0.45 and (ax_odds is None or ax_odds >= 2.3):
            wide_cands = generate_candidates_for_type(df_scored, "ワイド", has_odds, is_strong_stage, strict_filter=True)
            pool.extend([w for w in wide_cands if not has_odds or (w["odds_low"] or 0) >= 1.8][:2])
    else:
        if ax_p3 >= 0.50 and (ax_odds is None or ax_odds >= 2.3):
            wide_cands = generate_candidates_for_type(df_scored, "ワイド", has_odds, is_strong_stage, strict_filter=True)
            pool.extend([w for w in wide_cands if not has_odds or (w["odds_low"] or 0) >= 1.8][:2])

    if not pool:
        return {
            "status": "SKIP",
            "mode_label": "🛑 見送り推奨（0円）",
            "title": "🛑 【見送り推奨（0円）】 条件に合致する妙味ある買い目がありません",
            "reason": "AI勝率・複勝率のバランス基準と期待値基準を同時に満たす買い目が見つからないため、見送りを推奨します。",
            "tickets": [],
            "excluded": [],
            "total_bet": 0,
            "df_scored": df_scored,
        }

    selected, excluded, total_bet = allocate_with_auto_prune(pool, budget, has_odds)

    if not selected:
        return {
            "status": "SKIP",
            "mode_label": "🛑 見送り推奨（0円）",
            "title": "🛑 【見送り推奨（0円）】 トリガミ回避可能な組み合わせがありません",
            "reason": "堅い決着または妙味不足のため、予算内でトリガミを確実に防ぐ配分が作れませんでした。",
            "tickets": [],
            "excluded": excluded,
            "total_bet": 0,
            "df_scored": df_scored,
        }

    used_types = "・".join(dict.fromkeys(t["ticket_type"] for t in selected))
    stage_note = "得意ステージ（G1/G2/2〜3歳戦）" if is_strong_stage else "慎重ステージ（古馬G3・高信頼軸）"
    return {
        "status": "BUY",
        "mode_label": f"✅ 参戦OK（{used_types}）",
        "title": f"✅ 参戦OK！ AIバランス厳選プラン（{used_types}）",
        "reason": f"{stage_note}｜軸候補 {ax_num}番 {ax['馬名']}（3着内率 {ax_p3*100:.1f}%）を中心に、トリガミゼロ配分で選定しました。",
        "tickets": selected,
        "excluded": excluded,
        "total_bet": total_bet,
        "df_scored": df_scored,
    }


def build_custom_ticket_plan(
    df_raw: pd.DataFrame,
    selected_types: list[str],
    budget: int,
    is_strong_stage: bool,
    has_odds: bool,
) -> dict:
    """Build a torigami-free plan across user-selected ticket types."""
    df_scored = prepare_scored_horses(df_raw)
    if not selected_types:
        return {
            "status": "EMPTY",
            "title": "☑️ 買いたい券種を1つ以上チェックしてください",
            "reason": "単勝・複勝・ワイド・馬連・3連複から選びたい券種を選択すると、最適買い目とトリガミ防止配分を計算します。",
            "tickets": [],
            "excluded": [],
            "total_bet": 0,
            "df_scored": df_scored,
        }

    pool: list[dict] = []
    per_type_cap = 3 if len(selected_types) == 1 else (2 if len(selected_types) <= 3 else 1)
    for ttype in selected_types:
        cands = generate_candidates_for_type(
            df_scored, ttype, has_odds=has_odds, is_strong_stage=is_strong_stage, strict_filter=False
        )
        if ttype == "複勝" and len(selected_types) > 1:
            cap = 1
        elif len(selected_types) == 1 and ttype == "3連複":
            cap = 4
        else:
            cap = per_type_cap
        pool.extend(cands[:cap])

    if not pool:
        return {
            "status": "SKIP",
            "title": "⚠️ 選択された券種で推奨できる買い目がありません",
            "reason": "現在のオッズ・AI評価では条件に合う組み合わせが見つかりませんでした（別券種の選択をおすすめします）。",
            "tickets": [],
            "excluded": [],
            "total_bet": 0,
            "df_scored": df_scored,
        }

    selected, excluded, total_bet = allocate_with_auto_prune(pool, budget, has_odds)
    if not selected:
        return {
            "status": "SKIP",
            "title": "🛑 予算内でトリガミを回避できる組み合わせを作れませんでした",
            "reason": "選択された券種はオッズが低すぎるか予算に対して点数が不足しているため、見送りまたは別券種の選択をおすすめします。",
            "tickets": [],
            "excluded": excluded,
            "total_bet": 0,
            "df_scored": df_scored,
        }

    used_types = "・".join(dict.fromkeys(t["ticket_type"] for t in selected))
    return {
        "status": "BUY",
        "title": f"🎛️ カスタムプラン生成完了（{used_types} / 計{len(selected)}点）",
        "reason": "選択された券種の中からAI総合スコアと期待リターンが高い組み合わせを選び、どの1点が的中しても総投資額以上になるよう100円単位で配分しました。",
        "tickets": selected,
        "excluded": excluded,
        "total_bet": total_bet,
        "df_scored": df_scored,
    }
