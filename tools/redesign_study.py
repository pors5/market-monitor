"""판정 방식 다시 설계: '언제 살까'가 아니라 '무엇을 얼마나 들고 있을까'를 정하는 규칙들을 검증한다.

자료: S&P500 배당 포함 지수(1988~), 나스닥100(1986~, 가격 + 배당 연 0.8% 근사),
     현금 = 기준금리, 채권 = 10년 국채 수익 지수(금리로 계산), 2배 = 매일 2배 − 차입비용(기준금리+0.4%) − 보수 0.95%.
신호는 그날 종가로 정하고 다음 날부터 적용한다(미래 정보 없음). 월간 신호는 월말 종가로 정한다.
지표: 연복리 수익, 변동성, 샤프(현금 초과 수익 ÷ 변동성), 최대 낙폭, 최악 1년, 10년 구간(매달 시작)에서 기준을 이긴 비율.

실행: .venv\\Scripts\\python.exe tools\\redesign_study.py  →  docs/redesign.md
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
from review_signals import bond_index, fred  # noqa: E402

CACHE = ROOT / "data/cache"
OUT: list[str] = []
FEE, SPREAD = 0.0095, 0.004


def p(s=""):
    OUT.append(s)


def load():
    sp = pd.read_csv(CACHE / "long_sp500tr.csv", index_col=0, parse_dates=True).Close
    nd = pd.read_csv(CACHE / "long_ndx.csv", index_col=0, parse_dates=True).Close
    rf = fred("DFF")
    y10 = fred("DGS10")
    cpi = fred("CPIAUCSL")
    bond = bond_index(y10[y10.index >= "1962-01-01"])
    return sp, nd, rf, bond, y10, cpi


def daily_parts(level: pd.Series, rf: pd.Series, bond: pd.Series, div: float = 0.0):
    idx = level.index
    r = level.pct_change().fillna(0) + div / 252
    rfd = (rf.reindex(idx, method="ffill").fillna(0) / 100 / 252)
    b = bond.reindex(idx, method="ffill").pct_change().fillna(0)
    lev = 2 * r - (rfd + SPREAD / 252) - FEE / 252
    return pd.DataFrame({"stk": r, "lev": lev, "cash": rfd, "bond": b, "px": level})


def month_end_flag(idx) -> pd.Series:
    s = pd.Series(idx, index=idx)
    return s.groupby(idx.to_period("M")).transform("max") == s


def monthly_signal(px: pd.Series, cond_fn) -> pd.Series:
    """월말 값으로 정한 신호를 다음 거래일부터 그 달 말까지 유지."""
    me = px.resample("ME").last()
    sig = cond_fn(me)
    d = sig.reindex(px.index.union(sig.index)).ffill().reindex(px.index)
    return d.shift(1).fillna(False).astype(bool)


def metrics(ret: pd.Series, rf: pd.Series) -> dict:
    ret = ret.dropna()
    eq = (1 + ret).cumprod()
    yrs = len(ret) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = ret.std() * np.sqrt(252)
    ex = (ret - rf.reindex(ret.index).fillna(0)).mean() * 252
    dd = (eq / eq.cummax() - 1).min()
    y1 = (eq / eq.shift(252) - 1).min()
    return {"cagr": cagr * 100, "vol": vol * 100, "sharpe": ex / vol if vol else np.nan, "mdd": dd * 100, "y1": y1 * 100}


def roll_win(ret: pd.Series, base: pd.Series, years: int = 10) -> tuple[float, float]:
    """매달 시작하는 years년 구간: (기준보다 수익이 높았던 비율, 낙폭이 작았던 비율)."""
    eq, eb = (1 + ret).cumprod(), (1 + base).cumprod()
    starts = eq.resample("ME").last().index
    n = years * 252
    w = d = tot = 0
    pos = {dt: i for i, dt in enumerate(eq.index)}
    idx = eq.index
    for s in starts:
        i = idx.searchsorted(s)
        if i + n >= len(idx):
            break
        a, b = eq.iloc[i:i + n], eb.iloc[i:i + n]
        w += (a.iloc[-1] / a.iloc[0]) > (b.iloc[-1] / b.iloc[0])
        d += (a / a.cummax() - 1).min() > (b / b.cummax() - 1).min()
        tot += 1
    return (w / tot * 100 if tot else np.nan), (d / tot * 100 if tot else np.nan)


def table(name: str, strats: dict, rf: pd.Series, base_key: str, split: str):
    p(f"### {name}")
    p()
    p("| 규칙 | 연복리 | 변동성 | 샤프 | 최대 낙폭 | 최악 1년 | 앞 시기 / 뒤 시기 연복리 | 10년 구간 수익 이김 | 10년 구간 낙폭 작음 |")
    p("|---|---|---|---|---|---|---|---|---|")
    base = strats[base_key][1]
    res = {}
    for k, (label, r) in strats.items():
        m = metrics(r, rf)
        h1 = metrics(r[r.index < split], rf)["cagr"]
        h2 = metrics(r[r.index >= split], rf)["cagr"]
        w, d = roll_win(r, base) if k != base_key else (np.nan, np.nan)
        res[k] = {**m, "h1": h1, "h2": h2, "win": w, "ddwin": d}
        p(f"| {label} | {m['cagr']:.1f}% | {m['vol']:.0f}% | {m['sharpe']:.2f} | {m['mdd']:.0f}% | {m['y1']:.0f}% | {h1:.1f}% / {h2:.1f}% | "
          f"{'기준' if k == base_key else f'{w:.0f}%'} | {'기준' if k == base_key else f'{d:.0f}%'} |")
    p()
    return res


def lev_family(D: pd.DataFrame) -> dict:
    px = D.px
    ma200 = px.rolling(200).mean()
    vol20 = D.stk.rolling(20).std() * np.sqrt(252)
    up = (px > ma200).shift(1).fillna(False)
    up_buf_on = px > ma200 * 1.02
    up_buf_off = px < ma200 * 0.98
    st = pd.Series(np.nan, index=px.index)
    st[up_buf_on] = 1
    st[up_buf_off] = 0
    up_buf = st.ffill().fillna(0).astype(bool).shift(1).fillna(False)  # ±2% 띠: 자주 바뀌지 않게
    lowvol = (vol20 < 0.20).shift(1).fillna(False)
    m10 = monthly_signal(px, lambda me: me > me.rolling(10).mean())
    dd = px / px.cummax() - 1
    tier = pd.Series(np.nan, index=px.index)
    tier[dd <= -0.10] = 1
    tier[dd >= -0.0001] = 0
    tier = tier.ffill().fillna(0).astype(bool).shift(1).fillna(False)
    return {
        "x1": ("1배 계속 보유 (기준)", D.stk),
        "x2": ("2배 계속 보유", D.lev),
        "t200": ("200일선 위면 2배, 아래면 1배", np.where(up, D.lev, D.stk)),
        "t200b": ("200일선 ±2% 띠로 2배/1배 (덜 바뀜)", np.where(up_buf, D.lev, D.stk)),
        "m10": ("월말 10개월선 위면 2배, 아래면 1배", np.where(m10, D.lev, D.stk)),
        "tv": ("200일선 위 + 변동성 20% 미만이면 2배", np.where(up & lowvol, D.lev, D.stk)),
        "tier": ("고점 −10%부터 새 고점까지 2배 (하락 단계 규칙 단순화)", np.where(tier, D.lev, D.stk)),
    }


def risk_family(D: pd.DataFrame, macro_bad: pd.Series) -> dict:
    px = D.px
    m10 = monthly_signal(px, lambda me: me > me.rolling(10).mean())
    vol_m = D.stk.rolling(21).std().resample("ME").last() * np.sqrt(252)
    w = (0.15 / vol_m).clip(upper=1.0)
    wd = w.reindex(px.index.union(w.index)).ffill().reindex(px.index).shift(1).fillna(1.0)
    sbc = D.stk.rolling(60).corr(D.bond).resample("ME").last()
    neg_corr = (sbc < 0).reindex(px.index.union(sbc.index)).ffill().reindex(px.index).shift(1).fillna(False).astype(bool)
    mb = macro_bad.reindex(px.index, method="ffill").fillna(False).astype(bool).shift(1).fillna(False).astype(bool)
    return {
        "bh": ("주식 계속 보유 (기준)", D.stk),
        "m10c": ("월말 10개월선 아래면 현금", np.where(m10, D.stk, D.cash)),
        "m10b": ("월말 10개월선 아래면 채권", np.where(m10, D.stk, D.bond)),
        "m10h": ("월말 10개월선 아래면 절반만 주식(나머지 현금)", np.where(m10, D.stk, 0.5 * D.stk + 0.5 * D.cash)),
        "vt": ("변동성 맞춤 (연 15%에 맞춰 비중, 최대 100%)", wd * D.stk + (1 - wd) * D.cash),
        "mac": ("물가·금리 나쁨이면서 10개월선 아래면 현금", np.where(m10 | ~mb, D.stk, D.cash)),
        "m10x": ("10개월선 아래면 채권(주식·채권 상관 마이너스일 때) 또는 현금", np.where(m10, D.stk, np.where(neg_corr, D.bond, D.cash))),
    }


def tier_rule(D: pd.DataFrame, reserve: float = 0.20, tiers=((0.10, 0.15), (0.20, 0.25), (0.30, 0.30), (0.40, 0.30)), exit_gain=0.5):
    """80% 1배 + 20% 대기자금(현금). 고점 대비 단계마다 대기자금의 정해 둔 비율을 2배에 넣고,
    그 몫은 이전 고점 회복 또는 +50% 중 먼저 오는 때 1배로 바꾼다. 새 고점이 나면 다시 80/20으로 맞춘다."""
    px = D.px.values
    r1, r2, rc = D.stk.values, D.lev.values, D.cash.values
    core, cash, lots = 1 - reserve, reserve, []  # lots: [금액, 산 가격 기준 가치배수]
    peak, hit = px[0], set()
    out = np.zeros(len(px))
    for i in range(1, len(px)):
        v0 = core + cash + sum(l[0] for l in lots)
        core *= 1 + r1[i]
        cash *= 1 + rc[i]
        for l in lots:
            l[0] *= 1 + r2[i]
            l[1] *= 1 + r2[i]
        v1 = core + cash + sum(l[0] for l in lots)
        out[i] = v1 / v0 - 1
        if px[i] >= peak:
            peak = px[i]
            if hit or lots:  # 구간 끝: 2배 몫은 1배로, 다시 80/20
                core += sum(l[0] for l in lots)
                lots, hit = [], set()
                tot = core + cash
                core, cash = tot * (1 - reserve), tot * reserve
            continue
        dd = px[i] / peak - 1
        for k, (th, pct) in enumerate(tiers):
            if dd <= -th and k not in hit:
                hit.add(k)
                amt = min(cash, (core + cash + sum(l[0] for l in lots)) * reserve * pct)
                cash -= amt
                lots.append([amt, 1.0])
        keep = []
        for l in lots:
            if l[1] >= 1 + exit_gain:
                core += l[0]
            else:
                keep.append(l)
        lots = keep
    return pd.Series(out, index=D.index)


def static_mix(D: pd.DataFrame, w: float = 0.8) -> pd.Series:
    return w * D.stk + (1 - w) * D.cash  # 매일 비중 유지(근사)


def main():
    sp, nd, rf, bond, y10, cpi = load()
    rfd_all = rf / 100 / 252
    # 물가·금리 나쁨(−1 이상 나쁜 쪽): 물가 4% 초과 또는 6개월 전보다 높음, 그리고 금리 큰 하락 없음
    c = cpi.resample("MS").last().interpolate(limit_area="inside")
    yoy = c / c.shift(12) - 1
    infl_bad = ((yoy > 0.04) | (yoy > yoy.shift(6)))
    infl_bad.index = infl_bad.index + pd.DateOffset(months=1, days=14)
    y = y10.reindex(pd.date_range(y10.index[0], y10.index[-1], freq="D")).ffill()
    rate_fall = (y - y.shift(182)) < -0.5
    macro_bad = (infl_bad.reindex(y.index, method="ffill").fillna(False) & ~rate_fall)

    p("# 판정 방식 다시 설계: 규칙 검증")
    p()
    p("모든 규칙은 그날(또는 월말) 종가로 신호를 정하고 다음 거래일부터 적용. 2배는 매일 2배 수익에서 차입비용(기준금리+0.4%)과 보수 0.95%를 뺀 값.")
    p("10년 구간: 매달 시작하는 모든 10년 구간에서 기준보다 수익이 높았던 비율과 최대 낙폭이 작았던 비율.")
    p()
    # 2배 시뮬레이션 확인
    P = pd.read_csv(CACHE / "prices.csv", index_col=0, parse_dates=True)
    chk = []
    for lev, base, lvl in (("SSO", "SPY", sp), ("QLD", "QQQ", nd)):
        s = P[lev].dropna()
        D = daily_parts(lvl, rf, bond, 0.0 if lvl is sp else 0.008).loc[s.index[0]:s.index[-1]]
        sim = (1 + D.lev).prod() ** (252 / len(D)) - 1
        real = (s.iloc[-1] / s.iloc[0]) ** (252 / len(s)) - 1
        chk.append(f"{lev} 실제 연 {real * 100:.1f}% vs 시뮬레이션 {sim * 100:.1f}%")
    p("2배 시뮬레이션 확인 (2006~): " + " · ".join(chk))
    p()
    res = {}
    for nm, lvl, div, split in (("S&P500 (1989~)", sp, 0.0, "2007-01-01"), ("나스닥100 (1987~)", nd, 0.008, "2007-01-01")):
        Df = daily_parts(lvl, rf, bond, div)
        D = Df.iloc[260:]
        p(f"## {nm}")
        p()
        lf = {k: (lab, pd.Series(np.asarray(r, dtype=float), index=Df.index).loc[D.index]) for k, (lab, r) in lev_family(Df).items()}
        res[(nm, "lev")] = table("2배 보유 규칙", lf, rfd_all, "x1", split)
        rk = {k: (lab, pd.Series(np.asarray(r, dtype=float), index=Df.index).loc[D.index]) for k, (lab, r) in risk_family(Df, macro_bad).items()}
        res[(nm, "risk")] = table("주식 비중 규칙 (1배)", rk, rfd_all, "bh", split)
        px = Df.px
        ma = px.rolling(200).mean()
        st = pd.Series(np.nan, index=px.index)
        st[px > ma * 1.02] = 1
        st[px < ma * 0.98] = 0
        ub = st.ffill().fillna(0).astype(bool).shift(1).fillna(False).astype(bool)
        tr = {
            "mix": ("80% 주식 + 20% 현금 (대기자금 그대로)", static_mix(Df)),
            "tier": ("80% 주식 + 20% 대기자금을 하락 단계 규칙대로", tier_rule(Df)),
            "all1": ("100% 주식 (대기자금도 바로 투자)", Df.stk),
            "sleeve": ("80% 주식 + 20%는 200일선 띠 위면 2배·아래면 현금", 0.8 * Df.stk + 0.2 * np.where(ub, Df.lev, Df.cash)),
        }
        tr = {k: (lab, pd.Series(np.asarray(r, dtype=float), index=Df.index).loc[D.index]) for k, (lab, r) in tr.items()}
        res[(nm, "tier")] = table("대기자금 20%를 어떻게 쓸까 (하락 단계 규칙 실제에 가깝게)", tr, rfd_all, "mix", split)
    # 판정이 바뀌는 횟수
    p("## 신호가 바뀌는 횟수 (S&P500, 연평균)")
    px = sp
    ma200 = px.rolling(200).mean()
    up = px > ma200
    st = pd.Series(np.nan, index=px.index)
    st[px > ma200 * 1.02] = 1
    st[px < ma200 * 0.98] = 0
    ub = st.ffill()
    m10 = monthly_signal(px, lambda me: me > me.rolling(10).mean())
    yrs = len(px) / 252
    p(f"- 200일선: {up.astype(int).diff().abs().sum() / yrs:.1f}번 · ±2% 띠: {ub.diff().abs().sum() / yrs:.1f}번 · 월말 10개월선: {m10.astype(int).diff().abs().sum() / yrs:.1f}번")
    (ROOT / "docs/redesign.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
