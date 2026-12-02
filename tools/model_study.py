"""여러 지표를 한 모델로: '다음 3개월 주식이 현금보다 나을 확률'을 매달 예측하고, 미래 정보 없이 검증한다.

지표(월말, 그때 알 수 있던 값만):
  추세      log(가격 / 10개월 평균)
  모멘텀    12개월 수익 − 같은 기간 현금 수익
  변동성    최근 1개월 일간 변동성(연율, log)
  공포      log(VIX / 지난 12개월 평균)  (공포탐욕 대신: 1990년부터 있음)
  물가      CPI 1년 상승률, 6개월 전 대비 변화 (발표 지연: 다음 달 말부터 앎)
  금리      10년 금리 6개월 변화
  장단기    10년 − 3개월 금리
  실업      실업률 3개월 평균 − 지난 12개월 최저 (발표 지연 1개월)
  신용      회사채(BAA) − 10년 국채 스프레드, 6개월 변화
뺀 것: 공포탐욕(2011~라 학습 자료 부족), MACD(추세·모멘텀과 같은 정보), RSI(사용자 결정), 패턴·상대강도(근거 없음).

모델: 로지스틱 회귀(L2 규제 2.0, 미리 고정). 매달 그 시점까지 결과가 나온 달만으로 다시 학습(3개월 결과가 겹치지 않게 3달 띄움).
검증 기간: 2000-01 ~ (학습은 1991년부터). 비교: 추세 하나만 쓴 모델, 지금 규칙(200일선 ±2% 띠).
실행: .venv\\Scripts\\python.exe tools\\model_study.py → docs/model.md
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
LAM, H, START_OOS = 2.0, 3, "2000-01-31"
FEATS = ["추세", "모멘텀", "변동성", "공포(VIX 급등)", "물가 수준", "물가 방향", "10년 금리 변화", "장단기 금리차", "실업률 상승", "신용 스프레드 변화"]


def p(s=""):
    OUT.append(s)


def rd(name):
    df = pd.read_csv(CACHE / f"{name}.csv", index_col=0, parse_dates=True)
    return (df["Close"] if "Close" in df else df.iloc[:, -1]).dropna()


def features(level: pd.Series, rf: pd.Series) -> pd.DataFrame:
    me = level.resample("ME").last()
    rf_m = (rf.resample("ME").mean() / 100 / 12).reindex(me.index).ffill()
    X = pd.DataFrame(index=me.index)
    X["추세"] = np.log(me / me.rolling(10).mean())
    X["모멘텀"] = me / me.shift(12) - 1 - ((1 + rf_m).rolling(12).apply(np.prod, raw=True) - 1)
    X["변동성"] = np.log(level.pct_change().rolling(21).std().resample("ME").last() * np.sqrt(252))
    vix = rd("long_vix")
    vm = vix.resample("ME").last()
    X["공포(VIX 급등)"] = np.log(vm / vix.rolling(252).mean().resample("ME").last())
    cpi = rd("fred_CPIAUCSL").resample("MS").last().interpolate(limit_area="inside")
    yoy = cpi / cpi.shift(12) - 1
    lag = lambda s: s.set_axis(s.index + pd.offsets.MonthEnd(2)).reindex(me.index)
    X["물가 수준"] = lag(yoy)
    X["물가 방향"] = lag(yoy - yoy.shift(6))
    y10 = rd("fred_DGS10").resample("ME").last()
    X["10년 금리 변화"] = (y10 - y10.shift(6)).reindex(me.index)
    X["장단기 금리차"] = rd("long_T10Y3M").resample("ME").last().reindex(me.index)
    un = rd("fred_UNRATE").resample("MS").last()
    X["실업률 상승"] = lag(un.rolling(3).mean() - un.rolling(12).min())
    cr = rd("long_BAA10Y").resample("ME").last()
    X["신용 스프레드 변화"] = (cr - cr.shift(6)).reindex(me.index)
    fwd = me.shift(-H) / me - 1 - ((1 + rf_m).rolling(H).apply(np.prod, raw=True).shift(-H) - 1)
    X["_y"] = (fwd > 0).astype(float).where(fwd.notna())
    X["_fwd"] = fwd
    return X


def fit_logit(X, y, lam=LAM):
    n, d = X.shape
    Xb = np.c_[np.ones(n), X]
    w = np.zeros(d + 1)
    R = lam * np.eye(d + 1)
    R[0, 0] = 0
    for _ in range(60):
        pr = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (pr - y) + R @ w
        Hm = Xb.T @ (Xb * (pr * (1 - pr))[:, None]) + R
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


def walk(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """매달 t: t−H 달까지(결과가 나온 달) 학습 → t 예측."""
    D = X.dropna(subset=cols).copy()
    idx = D.index
    out = []
    coefs = []
    for i, t in enumerate(idx):
        if t < pd.Timestamp(START_OOS):
            continue
        tr = D.iloc[: max(0, i - H + 1)].dropna(subset=["_y"])
        if len(tr) < 60:
            continue
        mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
        w = fit_logit(((tr[cols] - mu) / sd).values, tr["_y"].values)
        x = ((D.loc[t, cols] - mu) / sd).values
        pr = 1 / (1 + np.exp(-(w[0] + x @ w[1:])))
        out.append({"date": t, "p": pr, "base": tr["_y"].mean(), "y": D.loc[t, "_y"], "fwd": D.loc[t, "_fwd"]})
        coefs.append(w[1:])
    res = pd.DataFrame(out).set_index("date")
    res.attrs["coef"] = np.array(coefs)
    return res


def auc(p, y):
    m = ~np.isnan(y)
    p, y = p[m], y[m]
    r = pd.Series(p).rank().values
    n1, n0 = y.sum(), len(y) - y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


def brier_skill(p, base, y):
    m = ~np.isnan(y)
    b1 = np.mean((p[m] - y[m]) ** 2)
    b0 = np.mean((base[m] - y[m]) ** 2)
    return 1 - b1 / b0


def econ(M: pd.DataFrame, dec_lev: pd.Series, dec_eq: pd.Series | None = None) -> dict:
    """다음 달 수익: 80% 주식 + 20%는 결정에 따라 2배 또는 현금 (dec_eq 가 있으면 주식 비중도 결정대로)."""
    d = dec_lev.reindex(M.index).shift(1).fillna(False).astype(bool)
    r = 0.8 * M.stk + 0.2 * np.where(d, M.lev, M.cash)
    if dec_eq is not None:
        e = dec_eq.reindex(M.index).shift(1).fillna(True).astype(bool)
        r = np.where(e, M.stk, 0.5 * M.stk + 0.5 * M.cash)
    r = pd.Series(np.asarray(r, dtype=float), index=M.index)
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    vol = r.std() * np.sqrt(12)
    return {"cagr": (eq.iloc[-1] ** (1 / yrs) - 1) * 100, "sh": (r - M.cash).mean() * 12 / vol, "mdd": (eq / eq.cummax() - 1).min() * 100}


def month_parts(D: pd.DataFrame) -> pd.DataFrame:
    g = (1 + D[["stk", "lev", "cash"]]).groupby(D.index.to_period("M")).prod() - 1
    g.index = g.index.to_timestamp("M")
    ma = D.px.rolling(200).mean()
    st = pd.Series(np.nan, index=D.index)
    st[D.px > ma * 1.02] = 1
    st[D.px < ma * 0.98] = 0
    band = st.ffill().fillna(0).astype(bool).groupby(D.index.to_period("M")).last()
    band.index = band.index.to_timestamp("M")
    g["band"] = band
    return g


def main():
    sp, nd, rf, bond, y10, cpi = load()
    p("# 여러 지표를 한 모델로: '다음 3개월 주식이 현금보다 나을 확률'")
    p()
    p("로지스틱 회귀, 매달 그 시점까지 결과가 나온 자료로만 다시 학습해 다음 달 말까지의 확률을 냄(미래 정보 없음). 검증 2000~2026.")
    p("지표: " + ", ".join(FEATS) + ". 뺀 것: 공포탐욕(2011~라 학습 부족), MACD(추세와 같은 정보), RSI(사용자 결정), 패턴·상대강도.")
    p()
    for nm, lvl, div in (("S&P500 (배당 포함)", sp, 0.0), ("나스닥100", nd, 0.008)):
        X = features(lvl, rf)
        M = month_parts(daily_parts(lvl, rf, bond, div))
        full = walk(X, FEATS)
        trend = walk(X, ["추세"])
        mac = walk(X, ["물가 수준", "물가 방향", "10년 금리 변화", "장단기 금리차", "실업률 상승", "신용 스프레드 변화"])
        p(f"## {nm}")
        p()
        p("### 맞히는 힘 (2000~, 미래 정보 없이)")
        p()
        p("AUC: 0.5면 동전 던지기, 높을수록 '오를 달'과 '못 오를 달'을 잘 가름. 브라이어 개선: 그냥 '평소 확률'을 말했을 때보다 확률이 얼마나 정확해졌나(+면 나음, −면 오히려 나쁨).")
        p()
        p("| 모델 | AUC | 브라이어 개선 |")
        p("|---|---|---|")
        for lab, r in (("전체 지표 10개", full), ("추세 하나만", trend), ("거시 지표만 (물가·금리·실업·신용)", mac)):
            p(f"| {lab} | {auc(r.p.values, r.y.values):.2f} | {brier_skill(r.p.values, r.base.values, r.y.values) * 100:+.1f}% |")
        p()
        # 확률 구간별 실제
        p("### 확률 구간별 실제 결과 (전체 지표 모델)")
        p()
        p("| 예측 확률 | 달 수 | 실제로 주식이 나았던 비율 | 3개월 초과수익 평균 |")
        p("|---|---|---|---|")
        bins = pd.cut(full.p, [0, 0.5, 0.6, 0.7, 0.8, 1.0])
        for b, g in full.groupby(bins):
            if len(g):
                p(f"| {b} | {len(g)} | {g.y.mean() * 100:.0f}% | {g.fwd.mean() * 100:+.1f}% |")
        p(f"\n전체 평균: 주식이 나았던 비율 {full.y.mean() * 100:.0f}%, 모델이 평소보다 높은 확률을 낸 달 {(full.p >= full.base).mean() * 100:.0f}%.")
        p()
        # 계수
        cf = full.attrs["coef"]
        p("### 지표별 영향 (표준화 계수 평균, +면 주식에 유리한 쪽, 학습 시점마다 부호가 같았던 비율)")
        p()
        p("| 지표 | 평균 계수 | 부호 일관성 |")
        p("|---|---|---|")
        for j, f in enumerate(FEATS):
            c = cf[:, j]
            p(f"| {f} | {c.mean():+.2f} | {max((c > 0).mean(), (c < 0).mean()) * 100:.0f}% |")
        p()
        # 경제적 가치
        Mo = M.loc[full.index[0]:full.index[-1]]
        p("### 이 확률로 운용했다면 (2000~, 매달 판단, 80% 주식 + 20% 대기자금)")
        p()
        p("| 대기자금 20% 운용 | 연복리 | 샤프 | 최대 낙폭 |")
        p("|---|---|---|---|")
        rows = {
            "늘 1배 (대기자금도 주식)": pd.Series(False, index=Mo.index),
            "지금 규칙: 200일선 띠 상승 국면에 2배": Mo.band,
            "모델: 확률이 평소보다 높으면 2배": full.p >= full.base,
            "모델: 확률 70% 이상이면 2배": full.p >= 0.7,
            "지금 규칙과 모델이 둘 다 좋을 때만 2배": Mo.band & (full.p >= full.base).reindex(Mo.index).fillna(False),
        }
        for lab, dec in rows.items():
            if lab.startswith("늘 1배"):
                r = (Mo.stk + 1).cumprod()
                yrs = len(Mo) / 12
                vol = Mo.stk.std() * np.sqrt(12)
                e = {"cagr": (r.iloc[-1] ** (1 / yrs) - 1) * 100, "sh": (Mo.stk - Mo.cash).mean() * 12 / vol, "mdd": (r / r.cummax() - 1).min() * 100}
            else:
                e = econ(Mo, dec)
            p(f"| {lab} | {e['cagr']:.1f}% | {e['sh']:.2f} | {e['mdd']:.0f}% |")
        p()
        p("| 주식 비중 (대기자금 없이) | 연복리 | 샤프 | 최대 낙폭 |")
        p("|---|---|---|---|")
        for lab, dec in (("늘 100%", pd.Series(True, index=Mo.index)), ("모델 확률 50% 미만이면 절반만", full.p >= 0.5),
                         ("모델 확률이 평소보다 낮으면 절반만", full.p >= full.base), ("추세 모델 확률 50% 미만이면 절반만", trend.p >= 0.5)):
            e = econ(Mo, pd.Series(False, index=Mo.index), dec)
            p(f"| {lab} | {e['cagr']:.1f}% | {e['sh']:.2f} | {e['mdd']:.0f}% |")
        p()
        last = full.iloc[-1]
        p(f"지금({full.index[-1]:%Y-%m} 말 기준) 모델 확률: {last.p * 100:.0f}% (평소 {last.base * 100:.0f}%)")
        p()
    (ROOT / "docs/model.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
