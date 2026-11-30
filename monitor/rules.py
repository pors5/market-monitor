"""하락 단계 규칙 판정 (config/rules.yaml).

보유 수량을 모르므로 '지금 몇 단계인지, 매도 조건에 닿았는지'만 계산한다.
가격 이력만으로 계산하므로 상태 파일 없이 언제 돌려도 같은 답이 나온다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def episode_status(price: pd.Series, tiers: list[dict]) -> dict:
    """마지막 고점 이후 하락 구간의 상태.

    hits: 이번 구간에서 처음 닿은 단계와 날짜. deployed: 지금까지 투입했어야 할 대기자금 %.
    """
    p = price.dropna()
    peak = p.cummax()
    dd = p / peak - 1
    ath_pos = np.flatnonzero(p.values >= peak.values)
    last = ath_pos[-1]
    ep = dd.iloc[last:]
    eps = 1e-9  # 90/100-1 이 -0.0999… 로 계산되는 부동소수점 오차 흡수
    hits = []
    for t in tiers:
        reached = ep[ep <= -t["drawdown"] + eps]
        if len(reached):
            hits.append({"drawdown": t["drawdown"], "deploy": t["deploy"], "date": reached.index[0]})
    nxt = next((t for t in tiers if ep.min() > -t["drawdown"] + eps), None)
    # 오늘이 새 고점이면 직전 구간이 얼마나 깊었는지 (고점 회복 판정용)
    prev_min = None
    if last == len(p) - 1 and len(ath_pos) >= 2:
        prev_min = float(dd.iloc[ath_pos[-2]:last].min())
    return {
        "peak_date": p.index[last],
        "peak": float(peak.iloc[-1]),
        "price": float(p.iloc[-1]),
        "date": p.index[-1],
        "dd": float(dd.iloc[-1]),
        "min_dd": float(ep.min()),
        "hits": hits,
        "deployed": sum(h["deploy"] for h in hits),
        "next": nxt,
        "next_price": float(peak.iloc[-1] * (1 - nxt["drawdown"])) if nxt else None,
        "prev_episode_min": prev_min,
        "pct_days_deeper": float((dd <= dd.iloc[-1]).mean()) if dd.iloc[-1] < 0 else 0.0,
    }


def lot_returns(lev: pd.Series, hits: list[dict]) -> list[dict]:
    """각 단계에서 산 2배 ETF의 지금까지 수익 (단계에 닿은 날 종가에 샀다고 본다)."""
    lev = lev.dropna()
    out = []
    for h in hits:
        base = lev.loc[:h["date"]]
        if base.empty:
            continue
        out.append({**h, "ret": float(lev.iloc[-1] / base.iloc[-1] - 1)})
    return out


def evaluate(ctx, rules: dict) -> list[dict]:
    res = []
    for idx, lev in rules["indexes"].items():
        st = episode_status(ctx.level(idx), rules["tiers"])
        lots = lot_returns(ctx.level(lev), st["hits"])
        gain = rules["exit_gain"]
        st.update(
            index=idx,
            lev=lev,
            lots=lots,
            exit_gain_hit=[l for l in lots if l["ret"] >= gain],
            recovered_today=st["prev_episode_min"] is not None
            and st["prev_episode_min"] <= -rules["tiers"][0]["drawdown"],
        )
        res.append(st)
    return res
