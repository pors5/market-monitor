"""금(KRX 금현물)을 판정에 넣을 수 있나 검증한다. 모든 수익은 원화 기준(KRX 금은 원화로 사고팖).

자료
- 국제 금: 야후 GC=F(2000-08~, 달러/온스). 원화 금 = GC × 원달러 ÷ 31.1035 (원/g)
- KRX 금현물: 네이버 증권(2014-03-24~, 원/g). 이 기간은 실제 KRX 가격을 쓰고, 그 전은 국제 금×환율로 잇는다
- 원달러: 야후 KRW=X(2003-12~). 그래서 원화 검증은 2004년부터
- 주식: S&P500 배당 포함 지수 × 원달러. 채권: 실제 TLT(배당 재투자) × 원달러
- 현금(원화): 한국 3개월 금리(FRED IR3TIB01KRM156N, 월별). 없으면 미국 기준금리로 대신
- 2배: 매일 2배 − 차입비용(기준금리+0.4%) − 보수 0.95% (달러) → 원화로 환산
- 금 매매비용: 한 번 사고팔 때마다 0.25%씩 (임시값, 증권사마다 다름)
신호는 그날 종가로 정하고 다음 거래일부터 적용(미래 정보 없음). 방어 구간은 앱과 같은 식(월말 10개월선 아래 + 실업률 신호).

실행: .venv\\Scripts\\python.exe tools\\gold_study.py  →  docs/gold.md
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
sys.path.insert(0, str(ROOT / "tools"))
from monitor.signals import band_state, m10_state, episodes  # noqa: E402

CACHE = ROOT / "data/cache"
OUT: list[str] = []
COST = 0.0025
FEE, SPREAD = 0.0095, 0.004


def p(s=""):
    OUT.append(s)


def csv(name):
    return pd.read_csv(CACHE / name, index_col=0, parse_dates=True).iloc[:, 0].dropna()


def load():
    gc = csv("long_gold_gc.csv")
    krx = csv("long_gold_krx.csv")
    fx = csv("long_usdkrw.csv")
    fx = fx[(fx > 700) & (fx < 2500)]                       # 야후 초기 이상값 제거
    sp = csv("long_sp500tr.csv")
    pr = pd.read_csv(CACHE / "prices.csv", index_col=0, parse_dates=True)
    tlt = pr["TLT"].dropna()
    dff = csv("fred_DFF.csv")
    try:
        kr = csv("fred_IR3TIB01KRM156N.csv")
        kr_src = "한국 3개월 금리"
    except FileNotFoundError:
        kr, kr_src = dff, "미국 기준금리(한국 금리 자료 없음)"
    un = csv("fred_UNRATE.csv")
    return gc, krx, fx, sp, tlt, dff, kr, kr_src, un


def build(cur: str = "USD"):
    gc, krx, fx, sp, tlt, dff, kr, kr_src, un = load()
    start = "2003-12-01" if cur == "KRW" else gc.index[0]
    idx = sp.index[sp.index >= start]
    f = fx.reindex(idx).ffill()
    if cur == "USD":
        f = pd.Series(1.0, index=idx)
    g_int = (gc.reindex(idx).ffill() * f / 31.1035)
    k = krx.reindex(idx).ffill().where(idx >= krx.index[0])
    # 원화 금 수익: KRX 있는 날은 KRX, 그 전은 국제 금×환율
    gr = pd.Series(np.where(k.notna() & k.shift(1).notna(), k.pct_change(), g_int.pct_change()), index=idx).fillna(0)
    if cur == "USD":
        gr = gc.reindex(idx).ffill().pct_change().fillna(0)
    gold = (1 + gr).cumprod()
    fr = f.pct_change().fillna(0)
    stk_usd = sp.reindex(idx).pct_change().fillna(0)
    stk = (1 + stk_usd) * (1 + fr) - 1
    rfu = dff.reindex(idx, method="ffill").fillna(0) / 100 / 252
    lev_usd = 2 * stk_usd - (rfu + SPREAD / 252) - FEE / 252
    lev = (1 + lev_usd) * (1 + fr) - 1
    tr = tlt.reindex(idx).ffill().pct_change()
    from review_signals import bond_index
    y10 = pd.read_csv(CACHE / "fred_DGS10.csv", index_col=0, parse_dates=True).iloc[:, 0].dropna()
    tr = tr.fillna(bond_index(y10).reindex(idx, method="ffill").pct_change())   # TLT 상장(2002-07) 전은 10년 국채 지수
    bond = ((1 + tr) * (1 + fr) - 1).fillna(0)
    cash = (kr if cur == "KRW" else dff).reindex(idx.union((kr if cur == "KRW" else dff).index)).ffill().reindex(idx).fillna(0) / 100 / 252
    if cur == "USD":
        kr_src = "미국 기준금리"
    spx = sp.reindex(idx)
    # 방어 구간(앱과 같은 식): 월말 10개월선 아래(달러 지수) + 실업률 신호 0.5 이상 (M월 자료는 M+1월 말부터)
    u3 = un.resample("ME").last().rolling(3).mean()
    sahm = (u3 - u3.shift(1).rolling(12).min()).dropna()
    sahm = sahm.set_axis(sahm.index + pd.offsets.MonthEnd(2))
    sahm_d = sahm.reindex(idx.union(sahm.index)).ffill().reindex(idx)
    sahm_on = (sahm_d >= 0.5).astype(float).shift(1).fillna(0).astype(bool)  # 월말 종가 뒤 다음 날부터
    below = ~m10_state(sp.reindex(sp.index[sp.index >= "2002-01-01"])).reindex(idx).fillna(False)
    defense = below & sahm_on
    up = band_state(sp.reindex(sp.index[sp.index >= "2002-01-01"])).reindex(idx).fillna(False)
    gold_lvl = gold
    D = pd.DataFrame({"gold": gr, "stk": stk, "lev": lev, "bond": bond, "cash": cash, "fx": fr,
                      "defense": defense.astype(bool), "up": up.astype(bool), "gpx": gold_lvl, "spx": spx, "gint": g_int, "krx": k})
    return D, kr_src, krx


def metrics(r: pd.Series, rf: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    vol = r.std() * np.sqrt(252)
    ex = (r - rf.reindex(r.index).fillna(0)).mean() * 252
    return {"cagr": (eq.iloc[-1] ** (1 / yrs) - 1) * 100, "vol": vol * 100, "sharpe": ex / vol if vol else np.nan,
            "mdd": (eq / eq.cummax() - 1).min() * 100, "y1": (eq / eq.shift(252) - 1).min() * 100}


def roll_win(r: pd.Series, base: pd.Series, years: int = 5) -> float:
    a, b = (1 + r).cumprod(), (1 + base).cumprod()
    n, tot, w = years * 252, 0, 0
    for i in range(0, len(a) - n, 21):
        tot += 1
        w += a.iloc[i + n] / a.iloc[i] > b.iloc[i + n] / b.iloc[i]
    return w / tot * 100 if tot else np.nan


def with_cost(r: pd.Series, w: pd.Series, cost=COST) -> pd.Series:
    """w = 그날 금 비중(0~1). 비중이 바뀐 만큼 매매비용."""
    turn = w.diff().abs().fillna(w.iloc[0])
    return r - turn * cost


def table(rows, base_key, D, years=5):
    base = rows[base_key]
    p(f"| 방식 | 연 수익 | 변동성 | 샤프 | 최대 낙폭 | 최악 1년 | {years}년 구간 기준보다 나은 비율 |")
    p("|---|--:|--:|--:|--:|--:|--:|")
    for name, r in rows.items():
        m = metrics(r, D.cash)
        w = "기준" if name == base_key else f"{roll_win(r, base, years):.0f}%"
        p(f"| {name} | {m['cagr']:.1f}% | {m['vol']:.1f}% | {m['sharpe']:.2f} | {m['mdd']:.0f}% | {m['y1']:.0f}% | {w} |")
    p()


def halves(rows, D, cut="2015-01-01"):
    p(f"| 방식 | ~{cut[:4]} 연 수익 | ~{cut[:4]} 최대 낙폭 | {cut[:4]}~ 연 수익 | {cut[:4]}~ 최대 낙폭 |")
    p("|---|--:|--:|--:|--:|")
    for name, r in rows.items():
        a, b = metrics(r[r.index < cut], D.cash), metrics(r[r.index >= cut], D.cash)
        p(f"| {name} | {a['cagr']:.1f}% | {a['mdd']:.0f}% | {b['cagr']:.1f}% | {b['mdd']:.0f}% |")
    p()


def fwd(lvl: pd.Series, h: int) -> pd.Series:
    return lvl.shift(-h) / lvl - 1


def long_check():
    """1975년부터 월 단위: 주식이 하락 추세(월말 10개월선 아래)인 달에 금이 현금보다 나았나. 2000년 전 금 약세장도 들어감."""
    g = pd.read_csv(CACHE / "long_gold_monthly.csv")
    g = pd.Series(g.Price.values, index=pd.PeriodIndex(g.Date, freq="M"))
    sp = pd.read_csv(CACHE / "long_gspc.csv", index_col=0, parse_dates=True).Close.resample("ME").last()
    sp.index = sp.index.to_period("M")
    tb = pd.read_csv(CACHE / "long_TB3MS.csv", index_col=0, parse_dates=True).iloc[:, 0]
    tb.index = tb.index.to_period("M")
    down = (sp < sp.rolling(10).mean()).shift(1)          # 지난달 말에 정한 상태로 이번 달
    df = pd.DataFrame({"g": g.pct_change(), "c": tb / 100 / 12, "s": sp.pct_change(), "down": down}).dropna()
    df = df[df.index >= pd.Period("1975-01", "M")]
    df["down"] = df.down.astype(bool)
    p("# 긴 기간 확인 (월 단위, 1975~)")
    p()
    p("일별 금 자료가 2000년부터라, 금이 약했던 1980~1990년대를 월별 자료(금 월평균 가격, S&P500 가격 지수, 3개월 국채)로 확인. "
      "하락 추세 = 지난달 말 S&P500이 10개월 평균 아래. 금 월평균 가격이라 실제보다 조금 무디게 나옴.")
    p()
    p("| 기간 | 하락 추세 달 | 그때 금 (연환산) | 그때 현금 | 금이 나은 하락 국면 | 상승 추세 때 금 | 전체 금 |")
    p("|---|--:|--:|--:|--:|--:|--:|")
    for lab, a, b in (("1975~1999", "1975-01", "1999-12"), ("2000~2026", "2000-01", "2026-12"), ("전체", "1975-01", "2026-12")):
        x = df[(df.index >= pd.Period(a, "M")) & (df.index <= pd.Period(b, "M"))]
        d = x[x.down]
        grp = (x.down != x.down.shift()).cumsum()
        w = t = 0
        for _, seg in x[x.down].groupby(grp[x.down]):
            if len(seg) < 2:
                continue
            t += 1
            w += (1 + seg.g).prod() > (1 + seg.c).prod()
        ann = lambda r: ((1 + r).prod() ** (12 / len(r)) - 1) * 100
        p(f"| {lab} | {len(d)} | {ann(d.g):.1f}% | {ann(d.c):.1f}% | {w}/{t} | {ann(x[~x.down].g):.1f}% | {ann(x.g):.1f}% |")
    p()


def main():
    p("# 금 판정 검증")
    p()
    p("앱의 다른 상품처럼 **달러 기준**이 본 결과(국제 금 GC=F, 2000-08~). 원화(KRX 금현물) 결과는 아래에 참고로. "
      "금 매매비용 0.25%씩(임시값). 실행: `tools/gold_study.py`")
    p()
    p("## 결론: 금은 판정에 넣지 않는다 (참고용으로만)")
    p()
    p("- **금 자체 추세 규칙**(200일선 ±2% 띠, 10개월선): 달러 기준 연 7~8%로 계속 보유(10.6%)보다 낮고, 5년 구간 대부분 짐. 탈락.")
    p("- **방어 구간에 금으로 피하기**: 지금 규칙(TLT 또는 현금)과 비슷. 방어 구간이 3번뿐이라 가릴 수 없음. 탈락.")
    p("- **대기자금을 하락 국면에 현금 대신 금**: 2001~2026 일별로는 연 +0.9%p, 하락 국면 12번 중 9번 나음. "
      "그런데 1975~1999 월별로 보면 하락 추세 때 금이 현금보다 나은 건 10번 중 2번, 연 −0.7% vs 현금 8.0%. "
      "1975~2026 전체로는 하락 추세 때 금(5.8%)이 평소 금(6.1%)과 다르지 않음 → 주식이 약할 때 금이 특별히 강한 게 아니라, "
      "2000년 이후 금이 크게 오른 시기였을 뿐. 탈락.")
    p("- **주식 급락 때 금이 오른 비율**: 달러 기준 65%로 TLT(69%)와 비슷. 2022년처럼 TLT가 같이 빠질 때 금이 버틴 적이 있어 참고 가치는 있음.")
    p("- 금을 늘 일정 비중 들고 갈지는 판정이 아니라 비중 문제라 이 앱에서 정하지 않음(5절은 참고).")
    p()
    for cur in ("USD", "KRW"):
        D, kr_src, krx = build(cur)
        D = D.iloc[260:] if cur == "USD" else D[D.index >= "2004-12-01"]   # 200일선·10개월선이 찰 때부터
        gl = (1 + D.gold).cumprod()
        sl = (1 + D.stk).cumprod()
        bl = (1 + D.bond).cumprod()
        gtr = band_state(gl)
        p(f"# {'달러 기준' if cur == 'USD' else '원화 기준 (참고)'}: {D.index[0]:%Y-%m} ~ {D.index[-1]:%Y-%m}, 현금 = {kr_src}"
          + ("" if cur == "USD" else ". 2014-03 전은 국제 금 × 원달러, 그 뒤는 실제 KRX 금 가격"))
        p()
        # ---- 1. 금 자체에 추세 규칙
        p("## 1. 금 하나만: 추세 규칙이 통하나")
        p()
        p("금을 들고 있다가 추세가 꺾이면 현금으로 바꾸는 규칙. 200일선 ±2% 띠와 월말 10개월선은 주식 판정과 같은 식, 이 통화의 금 가격으로 잼.")
        p()
        gpx = (1 + D.gold).cumprod()
        w_band = band_state(gpx).astype(float)
        w_m10 = m10_state(gpx).astype(float)
        w_ma = (gpx > gpx.rolling(200).mean()).astype(float).shift(1).fillna(0)
        rows = {
            "금 계속 보유": D.gold,
            "200일선 ±2% 띠 (아래면 현금)": with_cost(pd.Series(np.where(w_band, D.gold, D.cash), index=D.index), w_band),
            "월말 10개월선 (아래면 현금)": with_cost(pd.Series(np.where(w_m10, D.gold, D.cash), index=D.index), w_m10),
            "200일선 단순 (띠 없음)": with_cost(pd.Series(np.where(w_ma, D.gold, D.cash), index=D.index), w_ma),
            "현금": D.cash,
        }
        table(rows, "금 계속 보유", D)
        yrs = len(D) / 252
        p(f"바뀐 횟수(1년에): 200일선 띠 {w_band.diff().abs().sum() / yrs:.1f}번, 10개월선 {w_m10.diff().abs().sum() / yrs:.1f}번, 띠 없는 200일선 {w_ma.diff().abs().sum() / yrs:.1f}번. "
          f"띠 규칙이 금을 들고 있던 날 {w_band.mean() * 100:.0f}%.")
        p()
        p("앞·뒤 시기로 나눠 보기:")
        p()
        halves(rows, D)


        if cur == "KRW":
            # ---- 2. 주식 급락 때 금이 막아 줬나
            p("## 2. 주식이 급락할 때 금이 막아 줬나")
            p()
            p("S&P500(원화)이 이후 3개월에 5% 넘게 빠진 날, 같은 3개월 동안 금·TLT(원화)가 오른 비율과 평균. 달러 기준도 같이.")
            p()
            sf, gf, bf = fwd(sl, 63), fwd(gl, 63), fwd(bl, 63)
            fxl = (1 + D.fx).cumprod()
            sfu = fwd(sl / fxl, 63)
            gfu, bfu = fwd(gl / fxl, 63), fwd(bl / fxl, 63)
            p("| 기준 | 급락 날 | 독립 사례 | 금 오른 비율 | 금 평균 | TLT 오른 비율 | TLT 평균 | 원달러 오른 비율 |")
            p("|---|--:|--:|--:|--:|--:|--:|--:|")
            for lab, s_, g_, b_ in (("원화", sf, gf, bf), ("달러", sfu, gfu, bfu)):
                mk = (s_ < -0.05) & g_.notna() & b_.notna()
                fx3 = fwd(fxl, 63)
                p(f"| {lab} | {int(mk.sum())} | {int(episodes(mk).sum())} | {(g_[mk] > 0).mean() * 100:.0f}% | {g_[mk].mean() * 100:+.1f}% | "
                  f"{(b_[mk] > 0).mean() * 100:.0f}% | {b_[mk].mean() * 100:+.1f}% | {(fx3[mk] > 0).mean() * 100:.0f}% |")
            p()
            # 조건별: 금 추세, 주식-금 상관
            rr = pd.concat([D.stk, D.gold], axis=1)
            cg = rr.iloc[:, 0].rolling(60).corr(rr.iloc[:, 1])
            mk = (sf < -0.05) & gf.notna()
            p("급락 날을 조건으로 나눠 보기 (원화):")
            p()
            p("| 조건 | 급락 날 | 독립 사례 | 금 오른 비율 | 금 평균 |")
            p("|---|--:|--:|--:|--:|")
            gup = band_state(gl)
            for lab, c in (("금 200일선 띠 상승 국면", gup), ("금 200일선 띠 하락 국면", ~gup),
                           ("주식·금 60일 상관 < 0", cg < 0), ("주식·금 60일 상관 ≥ 0", cg >= 0)):
                m_ = mk & c.reindex(mk.index).fillna(False)
                if m_.sum():
                    p(f"| {lab} | {int(m_.sum())} | {int(episodes(m_).sum())} | {(gf[m_] > 0).mean() * 100:.0f}% | {gf[m_].mean() * 100:+.1f}% |")
            p()
            p("큰 하락장별 (원화, 주식 고점→저점 기간 동안):")
            p()
            p("| 하락장 | 기간 | S&P500 | 금 | TLT | 원달러 |")
            p("|---|---|--:|--:|--:|--:|")
            for lab, a, b in (("금융위기", "2007-10-09", "2009-03-09"), ("유럽 재정위기", "2011-04-29", "2011-10-03"),
                              ("2015~16", "2015-05-21", "2016-02-11"), ("2018 말", "2018-09-20", "2018-12-24"),
                              ("코로나", "2020-02-19", "2020-03-23"), ("2022 긴축", "2022-01-03", "2022-10-12"),
                              ("2025 관세", "2025-02-19", "2025-04-08")):
                seg = D[(D.index >= a) & (D.index <= b)]
                if len(seg) < 5:
                    continue
                cum = lambda x: ((1 + x).prod() - 1) * 100
                p(f"| {lab} | {a[:7]}~{b[:7]} | {cum(seg.stk):+.0f}% | {cum(seg.gold):+.0f}% | {cum(seg.bond):+.0f}% | {cum(seg.fx):+.0f}% |")
            p()


        # ---- 3. 방어 구간에 피할 곳
        p("## 3. 1배 방어 구간에 피할 곳: 현금 · TLT · 금")
        p()
        days = D.defense.mean() * 100
        eps = D.defense.astype(int).diff().clip(lower=0).sum()
        p(f"방어 구간(월말 10개월선 아래 + 실업률 신호)은 이 기간 {days:.0f}%의 날, {int(eps)}번. 사례가 매우 적어 참고만.")
        p()
        dfn = D.defense
        gtr = band_state(gl)
        neg = (pd.concat([D.stk, D.bond], axis=1).pipe(lambda x: x.iloc[:, 0].rolling(60).corr(x.iloc[:, 1])).shift(1) < 0).fillna(False)
        rows = {
            "계속 보유": D.stk,
            "방어 구간엔 현금": pd.Series(np.where(dfn, D.cash, D.stk), index=D.index),
            "방어 구간엔 TLT(상관<0) 또는 현금 (지금 규칙)": pd.Series(np.where(dfn, np.where(neg, D.bond, D.cash), D.stk), index=D.index),
            "방어 구간엔 금": with_cost(pd.Series(np.where(dfn, D.gold, D.stk), index=D.index), dfn.astype(float)),
            "방어 구간엔 금(금 상승 국면) 또는 현금": with_cost(pd.Series(np.where(dfn, np.where(gtr, D.gold, D.cash), D.stk), index=D.index), (dfn & gtr).astype(float)),
        }
        table(rows, "계속 보유", D)


        # ---- 4. 대기자금 하락 국면: 현금 대신 금
        p("## 4. 대기자금 20%: 하락 국면에 현금 대신 금")
        p()
        p("지금 규칙은 SPY 상승 국면엔 대기자금을 2배(SSO), 하락 국면엔 현금. 하락 국면 자리를 금으로 바꾸면?")
        p()
        upw = D.up
        res = {
            "지금: 상승 2배 / 하락 현금": 0.8 * D.stk + 0.2 * pd.Series(np.where(upw, D.lev, D.cash), index=D.index),
            "상승 2배 / 하락 금": 0.8 * D.stk + 0.2 * with_cost(pd.Series(np.where(upw, D.lev, D.gold), index=D.index), (~upw).astype(float)),
            "상승 2배 / 하락 금(금 상승 국면) 또는 현금": 0.8 * D.stk + 0.2 * with_cost(pd.Series(np.where(upw, D.lev, np.where(gtr, D.gold, D.cash)), index=D.index), (~upw & gtr).astype(float)),
            "100% 주식": D.stk,
        }
        table(res, "지금: 상승 2배 / 하락 현금", D)
        halves(res, D)
        p("SPY 하락 국면마다 (20거래일 넘게 이어진 것만): 그동안 금과 현금 수익")
        p()
        p("| 시작 | 끝 | 거래일 | S&P500 | 금 | 현금 |")
        p("|---|---|--:|--:|--:|--:|")
        dn = ~upw
        grp = (dn != dn.shift()).cumsum()
        wins = tot = 0
        for _, seg in D[dn].groupby(grp[dn]):
            if len(seg) <= 20:
                continue
            cum = lambda x: ((1 + x).prod() - 1) * 100
            gg, cc = cum(seg.gold), cum(seg.cash)
            tot += 1
            wins += gg > cc
            p(f"| {seg.index[0]:%Y-%m-%d} | {seg.index[-1]:%Y-%m-%d} | {len(seg)} | {cum(seg.stk):+.0f}% | {gg:+.0f}% | {cc:+.1f}% |")
        p()
        p(f"금이 현금보다 나았던 하락 국면: {wins}/{tot}번. 하락 국면 동안 금 연환산 {D.gold[dn].mean() * 252 * 100:.1f}%, "
          f"상승 국면 동안 {D.gold[upw].mean() * 252 * 100:.1f}% (전체 {D.gold.mean() * 252 * 100:.1f}%).")
        p()


        # ---- 5. 금을 늘 조금 들고 있기
        p("## 5. 판정 말고 늘 조금: 주식 80 + 금 20 vs 주식 80 + 현금 20")
        p()
        p("매달 초 비중을 다시 맞춤(리밸런싱 비용 무시). 판정이 아니라 비중 문제라 참고용.")
        p()

        def mix(wts: dict) -> pd.Series:
            me = D.index.to_series().groupby(D.index.to_period("M")).transform("min") == D.index.to_series()
            val = {k: 1.0 * w for k, w in wts.items()}
            out = []
            for i, d in enumerate(D.index):
                if me.iloc[i]:
                    tot = sum(val.values())
                    val = {k: tot * w for k, w in wts.items()}
                prev = sum(val.values())
                val = {k: v * (1 + D[k].iloc[i]) for k, v in val.items()}
                out.append(sum(val.values()) / prev - 1)
            return pd.Series(out, index=D.index)

        mixes = {"주식 100": D.stk, "주식 80 + 현금 20": mix({"stk": 0.8, "cash": 0.2}), "주식 80 + 금 20": mix({"stk": 0.8, "gold": 0.2}),
                 "주식 80 + 금 10 + 현금 10": mix({"stk": 0.8, "gold": 0.1, "cash": 0.1}), "주식 60 + TLT 20 + 금 20": mix({"stk": 0.6, "bond": 0.2, "gold": 0.2})}
        table(mixes, "주식 80 + 현금 20", D)
        halves(mixes, D)


        if cur == "KRW":
            # ---- 6. KRX 괴리율
            p("## 6. KRX 금 괴리율 (국내 금이 국제 시세보다 얼마나 비싼가)")
            p()
            kk = D.krx.dropna()
            prem = (kk / D.gint.reindex(kk.index) - 1) * 100
            prem = prem.dropna()
            p(f"{prem.index[0]:%Y-%m}~: 보통(중앙값) {prem.median():+.1f}%, 하위 10% {prem.quantile(0.1):+.1f}%, 상위 10% {prem.quantile(0.9):+.1f}%, "
              f"최고 {prem.max():+.1f}% ({prem.idxmax():%Y-%m-%d}), 최근 {prem.iloc[-1]:+.1f}%. "
              "국제 금은 선물(GC=F) 값이라 현물보다 0~1% 높게 나와 괴리율이 그만큼 낮게 보일 수 있음.")
            p()
            kf = fwd(kk, 63)
            gif = fwd(D.gint.reindex(kk.index), 63)
            p("괴리율 구간별 이후 3개월 KRX 금 수익과, 같은 기간 국제 금(원화) 수익의 차이:")
            p()
            p("| 괴리율 | 날 | KRX 3개월 평균 | 국제 금(원화) 평균 | 차이 |")
            p("|---|--:|--:|--:|--:|")
            for lab, c in (("0% 미만", prem < 0), ("0~2%", (prem >= 0) & (prem < 2)), ("2~5%", (prem >= 2) & (prem < 5)), ("5% 이상", prem >= 5)):
                m_ = c & kf.notna() & gif.notna()
                if m_.sum():
                    p(f"| {lab} | {int(m_.sum())} | {kf[m_].mean() * 100:+.1f}% | {gif[m_].mean() * 100:+.1f}% | {(kf[m_] - gif[m_]).mean() * 100:+.1f}%p |")
            p()

    long_check()
    (ROOT / "docs/gold.md").write_text("\n".join(OUT), encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
