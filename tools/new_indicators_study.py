"""새 지표 3개 검증: 장단기 금리차, 실업률 상승(삼의 법칙), 신용 스프레드.

1) 하나씩: 1962~ 월말 상태 → 이후 3·12개월 수익 (Newey-West t, 1962~1993 / 1994~ 두 시기). review_signals.py 와 같은 기준.
2) 규칙 안에서: 지금 판정의 방어 구간(1배)과 2배 규칙에 더했을 때 나아지나 (S&P500 배당 포함 1989~, 나스닥100 1987~).
실행: .venv\\Scripts\\python.exe tools\\new_indicators_study.py → docs/new_indicators.md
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
import review_signals as RV  # noqa: E402
from redesign_study import daily_parts, load, metrics, monthly_signal, roll_win  # noqa: E402

CACHE = ROOT / "data/cache"
OUT: list[str] = []


def p(s=""):
    OUT.append(s)


def rd(name):
    df = pd.read_csv(CACHE / f"{name}.csv", index_col=0, parse_dates=True)
    return (df["Close"] if "Close" in df else df.iloc[:, -1]).dropna()


def sahm(un: pd.Series) -> pd.Series:
    """삼의 법칙: 실업률 3개월 평균 − 지난 12개월 동안의 3개월 평균 최저값."""
    u3 = un.resample("MS").last().rolling(3).mean()
    return u3 - u3.shift(1).rolling(12).min()


def part1():
    g = RV.long_index("^GSPC", "gspc")
    g = g[g.index >= "1962-01-01"]
    nd = RV.long_index("^NDX", "ndx")
    y10, un = RV.fred("DGS10"), RV.fred("UNRATE")
    bond = RV.bond_index(y10[y10.index >= "1962-01-01"])
    M = pd.DataFrame({"spx": g.Close.resample("ME").last(), "bond": bond.resample("ME").last()})
    M["ndx"] = nd.Close.resample("ME").last()
    M = M[M.index >= "1962-06-30"]
    fw = {}
    for h in (3, 12):
        for a in ("spx", "ndx", "bond"):
            fw[(a, h)] = M[a].shift(-h) / M[a] - 1
        fw[("spx-bond", h)] = fw[("spx", h)] - fw[("bond", h)]
    y10m = y10.resample("ME").mean().reindex(M.index)
    tb = rd("long_TB3MS").resample("ME").last().reindex(M.index, method="ffill")
    term = y10m - tb
    baa = rd("long_BAA").resample("ME").last().reindex(M.index, method="ffill")
    cs = baa - y10m
    lag = lambda s: s.set_axis(s.index + pd.offsets.MonthEnd(2)).reindex(M.index, method="ffill")
    sm = lag(sahm(un))
    S = {
        "장단기 역전 (10년 < 3개월)": term < 0,
        "역전이 풀린 직후 (지금 +, 지난 12개월 중 − 있었음)": (term > 0) & (term.rolling(12).min() < 0),
        "실업률 상승 신호 (삼의 법칙 0.5%p 이상)": sm >= 0.5,
        "실업률 조금 상승 (0.3%p 이상)": sm >= 0.3,
        "신용 스프레드 확대 (6개월 +0.5%p 넘게)": (cs - cs.shift(6)) > 0.5,
        "신용 스프레드 높음 (지난 10년 중 상위 20%)": cs > cs.rolling(120, min_periods=60).quantile(0.8),
    }
    p("## 1. 하나씩 (월말 상태 → 이후 수익, 1962~)")
    p()
    p("판단 기준: |t| ≥ 2, 두 시기 같은 방향, 차이가 3개월 1%p · 12개월 3%p 이상 → '쓸 만함'. |t| ≥ 1.5 + 같은 방향 → '약함'.")
    p()
    OUT.extend(RV.HDR)
    summary = []
    for name, st in S.items():
        st = st.where(st.notna()).astype(float)
        for a, lab in (("spx", "S&P500"), ("ndx", "나스닥100"), ("spx-bond", "주식−채권")):
            for h in (3, 12):
                r = RV.test(st, fw[(a, h)], h, "2006-01-01" if a == "ndx" else "1994-01-01")
                OUT.append(RV.row(name, lab, r, h))
                if r is not None:
                    summary.append((name, lab, h, RV.verdict(r, h), r))
    p()
    p("**요약 (쓸 만함·약함만)**")
    for name, lab, h, v, r in summary:
        if v in ("쓸 만함", "약함"):
            p(f"- [{v}] {name} → {lab} {h}개월: 차이 {r['diff']:+.1f}%p (t {r['t']:+.1f}, 앞 {r['h1']:+.1f} / 뒤 {r['h2']:+.1f}, 해당 달 {r['n']})")
    p()


def part2():
    sp, nd, rf, bond, y10, cpi = load()
    # 지금 판정의 '물가·금리 나쁨'
    c = cpi.resample("MS").last().interpolate(limit_area="inside")
    yoy = c / c.shift(12) - 1
    ib = ((yoy > 0.04) | (yoy > yoy.shift(6)))
    ib.index = ib.index + pd.DateOffset(months=1, days=14)
    yd = y10.reindex(pd.date_range(y10.index[0], y10.index[-1], freq="D")).ffill()
    macro_bad = ib.reindex(yd.index, method="ffill").fillna(False) & ~((yd - yd.shift(182)) < -0.5)
    baa10 = rd("long_BAA10Y")
    t3 = rd("long_T10Y3M")
    sm = sahm(RV.fred("UNRATE"))
    sm.index = sm.index + pd.offsets.MonthEnd(2)
    p("## 2. 규칙 안에서 (매일, 신호는 다음 날부터)")
    p()
    for nm, lvl, div in (("S&P500 (1989~)", sp, 0.0), ("나스닥100 (1987~)", nd, 0.008)):
        Df = daily_parts(lvl, rf, bond, div)
        idx = Df.index
        sh = lambda s: s.reindex(idx, method="ffill").fillna(False).astype(bool).shift(1).fillna(False).astype(bool)
        mb = sh(macro_bad)
        cw = sh((baa10 - baa10.shift(126)) > 0.5)
        sa = sh(sm >= 0.5)
        di = sh((t3 > 0) & (t3.rolling(252).min() < 0))
        m10 = monthly_signal(Df.px, lambda me: me > me.rolling(10).mean())
        ma = Df.px.rolling(200).mean()
        st = pd.Series(np.nan, index=idx)
        st[Df.px > ma * 1.02] = 1
        st[Df.px < ma * 0.98] = 0
        band = st.ffill().fillna(0).astype(bool).shift(1).fillna(False).astype(bool)
        D = Df.iloc[260:]
        cut = lambda x: pd.Series(np.asarray(x, dtype=float), index=idx).loc[D.index]
        rfd = rf / 100 / 252
        defense = {
            "hold": ("계속 보유", Df.stk),
            "cur": ("지금 규칙: 10개월선 아래 + 물가·금리 나쁨 → 현금", np.where(~m10 & mb, Df.cash, Df.stk)),
            "cw": ("10개월선 아래 + 신용 스프레드 확대 → 현금", np.where(~m10 & cw, Df.cash, Df.stk)),
            "sa": ("10개월선 아래 + 실업률 상승 신호 → 현금", np.where(~m10 & sa, Df.cash, Df.stk)),
            "di": ("10개월선 아래 + 역전 풀린 직후 → 현금", np.where(~m10 & di, Df.cash, Df.stk)),
            "any": ("10개월선 아래 + (물가·금리 나쁨 또는 신용 확대 또는 실업률 신호) → 현금", np.where(~m10 & (mb | cw | sa), Df.cash, Df.stk)),
            "cur_cw": ("지금 규칙 또는 (10개월선 아래 + 신용 확대) → 현금", np.where(~m10 & (mb | cw), Df.cash, Df.stk)),
        }
        lev = {
            "band": ("지금 규칙: 띠 상승 국면이면 2배", 0.8 * Df.stk + 0.2 * np.where(band, Df.lev, Df.cash)),
            "band_cw": ("띠 상승 + 신용 확대 아님", 0.8 * Df.stk + 0.2 * np.where(band & ~cw, Df.lev, Df.cash)),
            "band_sa": ("띠 상승 + 실업률 신호 아님", 0.8 * Df.stk + 0.2 * np.where(band & ~sa, Df.lev, Df.cash)),
            "band_all": ("띠 상승 + 신용 확대·실업률 신호 둘 다 아님", 0.8 * Df.stk + 0.2 * np.where(band & ~cw & ~sa, Df.lev, Df.cash)),
        }
        for title, fam, base_key, cur_key in (("1배 방어 규칙", defense, "hold", "cur"), ("대기자금 20% 2배 규칙", lev, "band", "band")):
            p(f"### {nm} · {title}")
            p()
            p("| 규칙 | 연복리 | 샤프 | 최대 낙폭 | 최악 1년 | 앞/뒤 시기 연복리 | 10년 구간 기준 이김 | 10년 구간 지금 규칙 이김 | 켜진 날 |")
            p("|---|---|---|---|---|---|---|---|---|")
            base = cut(fam[base_key][1])
            curr = cut(fam[cur_key][1])
            for k, (lab, r) in fam.items():
                r = cut(r)
                m = metrics(r, rfd)
                h1 = metrics(r[r.index < "2007-01-01"], rfd)["cagr"]
                h2 = metrics(r[r.index >= "2007-01-01"], rfd)["cagr"]
                wb = "기준" if k == base_key else f"{roll_win(r, base)[0]:.0f}%"
                wc = "-" if k in (base_key, cur_key) else f"{roll_win(r, curr)[0]:.0f}%"
                on = {"cur": (~m10 & mb), "cw": (~m10 & cw), "sa": (~m10 & sa), "di": (~m10 & di), "any": (~m10 & (mb | cw | sa)),
                      "cur_cw": (~m10 & (mb | cw)), "band": band, "band_cw": band & ~cw, "band_sa": band & ~sa, "band_all": band & ~cw & ~sa}.get(k)
                onp = f"{on.loc[D.index].mean() * 100:.0f}%" if on is not None else "-"
                p(f"| {lab} | {m['cagr']:.1f}% | {m['sharpe']:.2f} | {m['mdd']:.0f}% | {m['y1']:.0f}% | {h1:.1f}% / {h2:.1f}% | {wb} | {wc} | {onp} |")
            p()


def main():
    p("# 새 지표 3개 검증: 장단기 금리차 · 실업률 상승 · 신용 스프레드")
    p()
    part1()
    part2()
    (ROOT / "docs/new_indicators.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
