"""판정에서 뺀 지표(기술적 분석 점수, 물가, 금리)를 긴 자료로 다시 검증한다.

자료: S&P500 지수(1962~), 나스닥100 지수(1985~), 미국 10년 국채금리로 만든 채권 수익률(1962~),
     CPI(1947~), 2년 금리(1976~), 기준금리(1954~), ETF(1999~). 지수는 배당 미포함 가격.
방법: 매달 말 그때 알 수 있던 정보로 상태를 정하고(물가는 발표 지연 1개월 반영), 이후 3·6·12개월 수익을
     '그 상태일 때'와 '아닐 때'로 나눠 비교한다. 겹치는 기간 때문에 t값은 Newey-West로 보정한다.
     같은 방향이 앞·뒤 두 시기(1962~1993, 1994~)에 모두 나오는지도 본다.
기준: |t| ≥ 2 이고, 두 시기 모두 같은 방향이며, 차이가 3개월 1%p(또는 12개월 3%p) 이상이면 '판정에 쓸 만함'.

실행: .venv\\Scripts\\python.exe tools\\review_signals.py  (긴 지수 자료는 data/cache/long_*.csv 로 저장)
결과: docs/review.md
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from monitor import technical as T  # noqa: E402

CACHE = ROOT / "data/cache"
OUT = []


def p(s=""):
    OUT.append(s)


def long_index(sym: str, name: str) -> pd.DataFrame:
    f = CACHE / f"long_{name}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True)
    import yfinance as yf
    d = yf.download(sym, start="1950-01-01", auto_adjust=False, progress=False, threads=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    d.index = pd.to_datetime(d.index).tz_localize(None)
    d.to_csv(f)
    return d


def fred(sid: str) -> pd.Series:
    return pd.read_csv(CACHE / f"fred_{sid}.csv", index_col=0, parse_dates=True).iloc[:, 0].dropna()


def bond_index(y10: pd.Series) -> pd.Series:
    """10년 국채(만기 고정) 수익 지수: 이자 + 금리 변화 × 수정 듀레이션."""
    y = y10 / 100
    yp = y.shift(1)
    dmac = (1 + yp / 2) / yp * (1 - 1 / (1 + yp / 2) ** 20)
    dmod = dmac / (1 + yp / 2)
    gap = y.index.to_series().diff().dt.days.fillna(1)
    r = yp * gap / 365 - dmod * (y - yp)
    return (1 + r.fillna(0)).cumprod()


def nw_t(y: np.ndarray, x: np.ndarray, lag: int) -> tuple[float, float]:
    """y = a + b·x 의 b와 Newey-West t값."""
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        G = Xu[L:].T @ Xu[:-L]
        S += w * (G + G.T)
    XtX = np.linalg.inv(X.T @ X)
    V = XtX @ S @ XtX
    return float(b[1]), float(b[1] / np.sqrt(V[1, 1]))


def test(state: pd.Series, fwd: pd.Series, h: int, split: str = "1994-01-01"):
    df = pd.concat([state.astype(float), fwd], axis=1).dropna()
    if df.iloc[:, 0].sum() < 12 or (1 - df.iloc[:, 0]).sum() < 12:
        return None
    b, t = nw_t(df.iloc[:, 1].values * 100, df.iloc[:, 0].values, max(h - 1, 1))
    halves = []
    for part in (df[df.index < split], df[df.index >= split]):
        s = part.iloc[:, 0] == 1
        halves.append(part.iloc[:, 1][s].mean() * 100 - part.iloc[:, 1][~s].mean() * 100 if s.sum() >= 6 and (~s).sum() >= 6 else np.nan)
    on = df.iloc[:, 1][df.iloc[:, 0] == 1]
    return {"n": int((df.iloc[:, 0] == 1).sum()), "diff": b, "t": t, "h1": halves[0], "h2": halves[1],
            "on": on.mean() * 100, "win_on": (on > 0).mean() * 100, "win_off": (df.iloc[:, 1][df.iloc[:, 0] == 0] > 0).mean() * 100}


def verdict(r, h):
    if r is None:
        return "자료 부족"
    big = abs(r["diff"]) >= (1.0 if h == 3 else 2.0 if h == 6 else 3.0)
    same = np.sign(r["h1"]) == np.sign(r["h2"]) == np.sign(r["diff"]) if not (np.isnan(r["h1"]) or np.isnan(r["h2"])) else False
    if abs(r["t"]) >= 2 and same and big:
        return "쓸 만함"
    if abs(r["t"]) >= 1.5 and same:
        return "약함"
    return "근거 없음"


def row(name, asset, r, h):
    if r is None:
        return f"| {name} | {asset} | {h}개월 | - | - | - | - | - | 자료 부족 |"
    return (f"| {name} | {asset} | {h}개월 | {r['n']} | {r['diff']:+.1f}%p | {r['t']:+.1f} | {r['h1']:+.1f} / {r['h2']:+.1f} | "
            f"{r['win_on']:.0f}% vs {r['win_off']:.0f}% | **{verdict(r, h)}** |")


HDR = ["| 조건 | 대상 | 기간 | 해당 달 수 | 차이(그때−아닐 때) | t값 | 앞 시기 / 뒤 시기 차이 | 오른 비율 그때 vs 아닐 때 | 판단 |",
       "|---|---|---|---|---|---|---|---|---|"]


def main():
    gspc = long_index("^GSPC", "gspc")
    gspc = gspc[gspc.index >= "1962-01-01"]
    ndx = long_index("^NDX", "ndx")
    y10, y2, dff, cpi = fred("DGS10"), fred("DGS2"), fred("DFF"), fred("CPIAUCSL")
    bond = bond_index(y10[y10.index >= "1962-01-01"])

    # 채권 대용 지수 확인: TLT·IEF 월간 수익과의 상관
    P = pd.read_csv(CACHE / "prices.csv", index_col=0, parse_dates=True)
    bm = bond.resample("ME").last().pct_change()
    chk = {k: round(float(pd.concat([bm, P[k].resample("ME").last().pct_change()], axis=1).dropna().corr().iloc[0, 1]), 2) for k in ("IEF", "TLT")}

    # 월말 자료
    M = pd.DataFrame({"spx": gspc.Close.resample("ME").last(), "bond": bond.resample("ME").last()})
    M["ndx"] = ndx.Close.resample("ME").last()
    M = M[M.index >= "1962-06-30"]
    fw = {}
    for h in (3, 6, 12):
        for a in ("spx", "ndx", "bond"):
            fw[(a, h)] = M[a].shift(-h) / M[a] - 1
        fw[("spx-bond", h)] = fw[("spx", h)] - fw[("bond", h)]

    # 상태 (그 달 말에 알 수 있던 것)
    c = cpi.resample("MS").last()
    yoy = c / c.shift(12) - 1
    ann3 = (c / c.shift(3)) ** 4 - 1
    known = lambda s: s.shift(1).resample("ME").last().reindex(M.index, method="ffill")  # 발표 지연 1개월
    y10m, y2m, dffm = y10.resample("ME").last().reindex(M.index), y2.resample("ME").last().reindex(M.index), dff.resample("ME").mean().reindex(M.index)
    S = {
        "물가 가속 (3개월 연율 > 1년)": known(ann3 > yoy),
        "물가 높음 (1년 상승률 4% 초과)": known(yoy > 0.04),
        "물가 오르는 중 (1년 상승률이 6개월 전보다 높음)": known(yoy > yoy.shift(6)),
        "10년 금리 6개월 +0.5%p 넘게 상승": (y10m - y10m.shift(6)) > 0.5,
        "10년 금리 6개월 −0.5%p 넘게 하락": (y10m - y10m.shift(6)) < -0.5,
        "10년 금리가 12개월 평균 위 (오름 추세)": y10m > y10m.rolling(12).mean(),
        "장단기 금리 역전 (10년 < 2년)": (y10m - y2m).where(y2m.notna()) < 0,
        "기준금리 인상 중 (6개월 +0.25%p 초과)": (dffm - dffm.shift(6)) > 0.25,
        "기준금리 인하 중 (6개월 −0.25%p 초과)": (dffm - dffm.shift(6)) < -0.25,
    }
    S = {k: v.where(v.notna()).astype("float") if v.dtype != float else v for k, v in S.items()}

    p("# 판정에서 뺀 지표 다시 검증")
    p()
    p(f"자료: S&P500 지수 {M.index[0]:%Y-%m}~{M.index[-1]:%Y-%m} (배당 미포함), 나스닥100 1985~, 채권은 10년 국채금리로 만든 수익 지수"
      f" (TLT 월간 수익과 상관 {chk['TLT']}, IEF와 {chk['IEF']}).")
    p("t값은 Newey-West 보정. 앞 시기 1962~1993, 뒤 시기 1994~. 판단 기준: |t| ≥ 2, 두 시기 같은 방향, 차이가 3개월 1%p · 6개월 2%p · 12개월 3%p 이상 → '쓸 만함'. |t| ≥ 1.5 이고 같은 방향 → '약함'.")
    p()
    p("## 1. 물가·금리 (월말 기준)")
    p()
    OUT.extend(HDR)
    summary = []
    for name, st in S.items():
        for a, lab in (("spx", "S&P500"), ("ndx", "나스닥100"), ("bond", "10년 국채"), ("spx-bond", "주식−채권")):
            for h in (3, 12):
                split = "2006-01-01" if a == "ndx" else ("2001-01-01" if "역전" in name else "1994-01-01")
                r = test(st, fw[(a, h)], h, split)
                OUT.append(row(name, lab, r, h))
                if r is not None:
                    summary.append((name, lab, h, verdict(r, h), r))
    p()

    # 2. 기술적 분석 점수 (일별, 월봉×2 + 주봉×1.5 + 일봉×1, 모양 항목 제외)
    p("## 2. 기술적 분석 점수 (월봉×2 + 주봉×1.5 + 일봉×1, 모양 항목 제외)")
    p()
    p("월말마다 점수를 보고 이후 수익을 잰다. 위험은 이후 3개월 안에 가장 많이 빠진 폭(중앙값).")
    p()
    p("| 대상 | 점수 구간 | 달 수 | 3개월 평균 | 3개월 오른 비율 | 12개월 평균 | 3개월 중 최악(중앙값) |")
    p("|---|---|---|---|---|---|---|")
    ta_tests = []
    series = {"S&P500 (1963~)": gspc[gspc.index >= "1963-01-01"], "나스닥100 (1986~)": ndx}
    for t in ("SPY", "QQQ", "TLT", "SCHD"):
        f = CACHE / f"ohlc_{t}.csv"
        if f.exists():
            series[t] = pd.read_csv(f, index_col=0, parse_dates=True)
    for lab, d in series.items():
        sc = T.ta_score_history(d)
        close = d.Close
        lo = close[::-1].rolling(63, min_periods=1).min()[::-1].shift(-1)
        dfm = pd.DataFrame({"sc": sc, "c": close, "lo": lo}).resample("ME").last().dropna(subset=["sc"])
        dfm["f3"] = dfm.c.shift(-3) / dfm.c - 1
        dfm["f12"] = dfm.c.shift(-12) / dfm.c - 1
        dfm["w3"] = dfm.lo / dfm.c - 1
        for name, m in (("+2.5 이상 (상승 우위)", dfm.sc >= 2.5), ("−2.5 ~ +2.5 (혼조)", (dfm.sc > -2.5) & (dfm.sc < 2.5)), ("−2.5 이하 (하락 우위)", dfm.sc <= -2.5)):
            x = dfm[m]
            if len(x) < 6:
                continue
            p(f"| {lab} | {name} | {len(x)} | {x.f3.mean() * 100:+.1f}% | {(x.f3.dropna() > 0).mean() * 100:.0f}% | {x.f12.mean() * 100:+.1f}% | {x.w3.median() * 100:.1f}% |")
        mid = dfm.index[len(dfm) // 2]
        for h, col in ((3, "f3"), (12, "f12")):
            r = test(dfm.sc >= 2.5, dfm[col], h, str(mid.date()))
            ta_tests.append((lab, "상승 우위(+2.5↑) vs 나머지", h, verdict(r, h), r))
            r2 = test(dfm.sc <= -2.5, dfm[col], h, str(mid.date()))
            ta_tests.append((lab, "하락 우위(−2.5↓) vs 나머지", h, verdict(r2, h), r2))
        rw = test(dfm.sc <= -2.5, dfm.w3, 3, str(mid.date()))
        ta_tests.append((lab, "하락 우위일 때 3개월 최악 낙폭", 3, verdict(rw, 3), rw))
    p()
    OUT.extend(HDR)
    for lab, name, h, v, r in ta_tests:
        OUT.append(row(name, lab, r, h))
    p()

    # 요약
    p("## 요약")
    p()
    good = [s for s in summary + ta_tests if s[3] == "쓸 만함"]
    weak = [s for s in summary + ta_tests if s[3] == "약함"]
    p("**쓸 만함 (판정에 넣을 후보)**")
    for name, lab, h, v, r in good:
        p(f"- {name} → {lab} {h}개월: 차이 {r['diff']:+.1f}%p (t {r['t']:+.1f}, 앞 {r['h1']:+.1f} / 뒤 {r['h2']:+.1f})")
    if not good:
        p("- 없음")
    p()
    p("**약함 (참고)**")
    for name, lab, h, v, r in weak:
        p(f"- {name} → {lab} {h}개월: 차이 {r['diff']:+.1f}%p (t {r['t']:+.1f}, 앞 {r['h1']:+.1f} / 뒤 {r['h2']:+.1f})")
    (ROOT / "docs/review.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT[OUT.index("## 요약"):]))


if __name__ == "__main__":
    main()
