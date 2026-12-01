"""'위에서 팔고 아래에서 사기' 전략 검증 (매달 말 판단, 매달 비중 맞춤).

기본 비중: 주식 80% + 안전자산 20%.
  과열(월말 가격이 200일선보다 X% 넘게 위) → 주식을 줄여 안전자산으로
  급락(고점 대비 −Y% 이하) → 안전자산을 써서 주식을 늘리거나 2배를 넣음
비교: 주식 100% 보유, 80/20 고정, 새 판정(20%를 상승 국면엔 2배·하락 국면엔 현금).
자료: S&P500 배당 포함(1989~), 나스닥100(1987~, 배당 근사), 현금=기준금리, 채권=10년 국채 수익 지수,
     SCHD 갈아타기는 ETF 실제 가격(2012~).
실행: .venv\\Scripts\\python.exe tools\\meanrev_study.py → docs/meanrev.md
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from redesign_study import daily_parts, load  # noqa: E402

CACHE = ROOT / "data/cache"
OUT: list[str] = []


def p(s=""):
    OUT.append(s)


def monthly_parts(D: pd.DataFrame) -> pd.DataFrame:
    g = (1 + D[["stk", "lev", "cash", "bond"]]).groupby(D.index.to_period("M")).prod() - 1
    px = D.px.groupby(D.index.to_period("M")).last()
    ma = D.px.rolling(200).mean().groupby(D.index.to_period("M")).last()
    peak = D.px.cummax().groupby(D.index.to_period("M")).last()
    st = pd.Series(np.nan, index=D.index)
    st[D.px > D.px.rolling(200).mean() * 1.02] = 1
    st[D.px < D.px.rolling(200).mean() * 0.98] = 0
    up = st.ffill().fillna(0).groupby(D.index.to_period("M")).last()
    out = g.copy()
    out["dist"] = px / ma - 1          # 월말 200일선 대비
    out["dd"] = px / peak - 1          # 월말 고점 대비
    out["up"] = up.astype(bool)        # 월말 상승 국면(±2% 띠)
    out.index = out.index.to_timestamp("M")
    return out


def run(M: pd.DataFrame, rule) -> pd.Series:
    """rule(지난달 말 상태) → {자산: 비중}. 이번 달 수익 = 비중 × 각 자산 수익."""
    rets = []
    prev = None
    for d, row in M.iterrows():
        w = rule(prev) if prev is not None else rule(None)
        rets.append(sum(w.get(k, 0) * row[k] for k in ("stk", "lev", "cash", "bond", "schd") if k in row))
        prev = row
    return pd.Series(rets, index=M.index)


def stats(r: pd.Series, rf: pd.Series, base: pd.Series | None, years: int = 10) -> dict:
    eq = (1 + r).cumprod()
    n = len(r) / 12
    cagr = eq.iloc[-1] ** (1 / n) - 1
    vol = r.std() * np.sqrt(12)
    sh = (r - rf).mean() * 12 / vol if vol else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    win = None
    if base is not None:
        eb = (1 + base).cumprod()
        k, w, tot = years * 12, 0, 0
        for i in range(0, len(eq) - k):
            tot += 1
            w += eq.iloc[i + k] / eq.iloc[i] > eb.iloc[i + k] / eb.iloc[i]
        win = w / tot * 100 if tot else None
    return {"cagr": cagr * 100, "vol": vol * 100, "sh": sh, "mdd": mdd * 100, "win": win}


def rules_for(hi: float, lo: float, safe: str, low_action: str, sell_high=True, buy_low=True):
    def rule(s):
        if s is None:
            return {"stk": 0.8, safe: 0.2}
        if buy_low and s["dd"] <= -lo:
            return {"stk": 0.8, "lev": 0.2} if low_action == "lev" else {"stk": 1.0}
        if sell_high and s["dist"] >= hi:
            return {"stk": 0.6, safe: 0.4}
        return {"stk": 0.8, safe: 0.2}
    return rule


def table(title: str, M: pd.DataFrame, strategies: dict, base_key: str):
    p(f"### {title}")
    p()
    p("| 전략 | 연복리 | 변동성 | 샤프 | 최대 낙폭 | 10년 구간에서 '80/20 고정'을 이긴 비율 |")
    p("|---|---|---|---|---|---|")
    base = run(M, strategies[base_key][1])
    res = {}
    for k, (lab, rule) in strategies.items():
        r = run(M, rule)
        s = stats(r, M.cash, None if k == base_key else base)
        res[k] = s
        p(f"| {lab} | {s['cagr']:.1f}% | {s['vol']:.0f}% | {s['sh']:.2f} | {s['mdd']:.0f}% | {'기준' if k == base_key else f'{s['win']:.0f}%'} |")
    p()
    return res


def main():
    sp, nd, rf, bond, y10, cpi = load()
    p("# '위에서 팔고 아래에서 사기' 전략 검증")
    p()
    p("매달 말 상태로 다음 달 비중을 정하고, 매달 비중을 다시 맞춘다. 기본은 주식 80% + 안전자산 20%.")
    p("과열 = 월말 가격이 200일선보다 X% 넘게 위 → 주식 60%·안전자산 40%. 급락 = 고점 대비 −Y% 이하 → 안전자산을 모두 주식(또는 2배)에.")
    p()
    for nm, lvl, div in (("S&P500 (1989~)", sp, 0.0), ("나스닥100 (1987~)", nd, 0.008)):
        M = monthly_parts(daily_parts(lvl, rf, bond, div)).iloc[10:]
        S = {
            "fix": ("80/20 고정 (현금)", lambda s: {"stk": 0.8, "cash": 0.2}),
            "all": ("주식 100%", lambda s: {"stk": 1.0}),
            "fixb": ("80/20 고정 (채권)", lambda s: {"stk": 0.8, "bond": 0.2}),
            "mr": ("과열 +10%에 팔고 · 고점 −20%에 사기 (현금)", rules_for(0.10, 0.20, "cash", "stk")),
            "mrb": ("과열 +10%에 팔고 · 고점 −20%에 사기 (채권)", rules_for(0.10, 0.20, "bond", "stk")),
            "mr15": ("과열 +15%에 팔고 · 고점 −15%에 사기 (현금)", rules_for(0.15, 0.15, "cash", "stk")),
            "mrl": ("과열 +10%에 팔고 · 고점 −20%에 2배 넣기 (현금)", rules_for(0.10, 0.20, "cash", "lev")),
            "buy": ("파는 것 없이 · 고점 −20%에만 사기 (현금)", rules_for(0.10, 0.20, "cash", "stk", sell_high=False)),
            "sell": ("사는 것 없이 · 과열 +10%에만 팔기 (현금)", rules_for(0.10, 0.20, "cash", "stk", buy_low=False)),
            "new": ("새 판정: 20%를 상승 국면엔 2배, 하락 국면엔 현금", lambda s: {"stk": 0.8, "cash": 0.2} if s is None or not s["up"] else {"stk": 0.8, "lev": 0.2}),
        }
        p(f"## {nm}")
        p()
        table("전략 비교", M, S, "fix")
        hi = (M.dist.shift(1) >= 0.10).mean() * 100
        lo = (M.dd.shift(1) <= -0.20).mean() * 100
        p(f"과열(+10%) 상태였던 달 {hi:.0f}%, 급락(−20%) 상태였던 달 {lo:.0f}%.")
        # 과열·급락 뒤 실제 수익 (1·3·12개월)
        f1, f3, f12 = M.stk.shift(-1), (1 + M.stk).rolling(3).apply(np.prod, raw=True).shift(-3) - 1, (1 + M.stk).rolling(12).apply(np.prod, raw=True).shift(-12) - 1
        for lab, mk in (("과열(+10% 이상)", M.dist >= 0.10), ("급락(−20% 이하)", M.dd <= -0.20), ("그 외", (M.dist < 0.10) & (M.dd > -0.20))):
            p(f"- {lab} 뒤: 1개월 {f1[mk].mean() * 100:+.1f}% · 3개월 {f3[mk].mean() * 100:+.1f}% · 12개월 {f12[mk].mean() * 100:+.1f}% (오른 비율 {(f12[mk].dropna() > 0).mean() * 100:.0f}%)")
        p()

    # SCHD 갈아타기 (ETF 실제 가격)
    P = pd.read_csv(CACHE / "prices.csv", index_col=0, parse_dates=True)
    d = P[["QQQ", "SCHD", "SPY"]].dropna()
    rfd = rf.reindex(d.index, method="ffill").fillna(0) / 100 / 252
    D = pd.DataFrame({"stk": d.QQQ.pct_change().fillna(0), "schd": d.SCHD.pct_change().fillna(0), "cash": rfd, "px": d.QQQ})
    g = (1 + D[["stk", "schd", "cash"]]).groupby(D.index.to_period("M")).prod() - 1
    px = D.px.groupby(D.index.to_period("M")).last()
    ma = D.px.rolling(200).mean().groupby(D.index.to_period("M")).last()
    peak = D.px.cummax().groupby(D.index.to_period("M")).last()
    M = g.assign(dist=px / ma - 1, dd=px / peak - 1, lev=0.0, bond=0.0)
    M.index = M.index.to_timestamp("M")
    M = M.iloc[10:]
    S = {
        "fix": ("QQQ 80 + 현금 20 고정", lambda s: {"stk": 0.8, "cash": 0.2}),
        "mix": ("QQQ 60 + SCHD 20 + 현금 20 고정", lambda s: {"stk": 0.6, "schd": 0.2, "cash": 0.2}),
        "all": ("QQQ 100%", lambda s: {"stk": 1.0}),
        "rot": ("QQQ 과열(+10%)이면 QQQ 20%를 SCHD로 · −20%면 전부 QQQ", lambda s: {"stk": 0.8, "cash": 0.2} if s is None else
                ({"stk": 1.0} if s["dd"] <= -0.20 else {"stk": 0.6, "schd": 0.2, "cash": 0.2} if s["dist"] >= 0.10 else {"stk": 0.8, "cash": 0.2})),
    }
    p(f"## SCHD로 갈아타기 (ETF 실제 가격, {M.index[0]:%Y-%m}~)")
    p()
    table("QQQ 과열 때 SCHD로", M, S, "fix")
    (ROOT / "docs/meanrev.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
