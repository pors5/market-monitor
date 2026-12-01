"""신호 통계와 종합 판단.

1) 신호: RSI·이평·볼린저·하락폭·공포탐욕·VIX 같은 조건이 켜졌던 날 뒤에 실제로 어땠는지
   (1·3·12개월 평균, 오른 비율, 독립 사례 수, 그동안 가장 많이 빠진 폭)
2) 종합 판단: 지표 묶음마다 상품별로 +1(늘림 쪽) / 0 / −1(줄임 쪽)을 매기고 더한다.
   어느 묶음이 어떤 조건에서 몇 점을 주는지는 아래 함수와 '규칙·근거' 탭에 같은 내용으로 적는다.
   점수 규칙은 1999~2026 자료를 보고 정했으므로, 같은 기간으로 잰 과거 성적은 실제보다 좋게 나올 수 있다.
3) 과거 비슷한 날: 오늘과 추세·RSI·공포·하락폭 상태가 같았던 날들의 이후 수익률
통계는 실행할 때마다 다시 계산한다. 투자 권유가 아니라 정해 둔 규칙과 과거 자료의 요약이다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import monthly
from .technical import rsi

# tools/review_signals.py 로 확인한 긴 자료(S&P500 1962~2026) 결과. 다시 돌리면 docs/review.md 가 갱신된다.
# 물가·금리 점수(금리 6개월 −0.5%p 넘게 하락 +1, 물가 1년 4% 초과 또는 6개월 전보다 높음 −1) 뒤 3개월
MACRO_EVIDENCE = {-1: (1.2, 61), 0: (2.9, 70), 1: (4.8, 80)}  # 점수: (3개월 평균 %, 오른 비율 %)
TA_RISK_EVIDENCE = 3.9  # 기술적 분석 −2.5 이하일 때 이후 3개월 최악 낙폭이 나머지보다 더 깊었던 폭(%p, S&P500)

PRODUCTS = ["SPY", "QQQ", "SCHD", "TLT", "SSO", "QLD"]
BASE = {"SSO": "SPY", "QLD": "QQQ"}
H = (21, 63, 252)
HNAME = {21: "1개월", 63: "3개월", 126: "6개월", 252: "12개월"}


# ---------- 공통 계산
def fwd(c: pd.Series, h: int) -> pd.Series:
    """신호가 뜬 다음 날 종가에 사서 h 거래일 들고 있었을 때 수익률."""
    e = c.shift(-1)
    return c.shift(-1 - h) / e - 1


def worst(c: pd.Series, h: int) -> pd.Series:
    """들고 있는 h 거래일 동안 산 가격 대비 가장 많이 빠졌던 폭."""
    e = c.shift(-1)
    lo = c[::-1].rolling(h, min_periods=1).min()[::-1].shift(-2)
    return lo / e - 1


def episodes(mask: pd.Series, gap: int = 21) -> pd.Series:
    """신호가 gap 거래일 넘게 꺼졌다가 다시 켜진 첫날만 True (붙어 있는 날을 한 사례로 센다)."""
    m = mask.fillna(False).values.astype(bool)
    out = np.zeros(len(m), bool)
    last = -10 ** 9
    for i, v in enumerate(m):
        if v:
            if i - last > gap:
                out[i] = True
            last = i
    return pd.Series(out, index=mask.index)


def stats(c: pd.Series, mask: pd.Series) -> dict | None:
    c = c.dropna()
    mask = mask.reindex(c.index).fillna(False).astype(bool)
    ep = episodes(mask)
    if mask.sum() < 5:
        return None
    out = {"days": int(mask.sum()), "eps": int(ep.sum())}
    for h in H:
        f = fwd(c, h)
        base, sig, first = f.dropna(), f[mask].dropna(), f[ep].dropna()
        if len(sig) < 5:
            out[str(h)] = None
            continue
        out[str(h)] = {"mean": round(sig.mean() * 100, 1), "win": round((sig > 0).mean() * 100),
                       "bmean": round(base.mean() * 100, 1), "bwin": round((base > 0).mean() * 100),
                       "fwin": round((first > 0).mean() * 100) if len(first) else None, "fn": int(len(first))}
    w = worst(c, 63)[mask].dropna()
    out["worst"] = {"med": round(w.median() * 100, 1), "p10": round(w.quantile(0.1) * 100, 1)} if len(w) else None
    return out


def _wk_rsi(c: pd.Series) -> pd.Series:
    return rsi(c.resample("W-FRI").last()).reindex(c.index, method="ffill")


# ---------- 특징값
def market_frame(ctx) -> pd.DataFrame:
    """시장 전체에 해당하는 값 (SPY 거래일 기준)."""
    idx = ctx.level("SPY").index
    m = pd.DataFrame(index=idx)
    m["fg"] = ctx.level("FEAR_GREED").reindex(idx, method="ffill", limit=5) if ctx.has("FEAR_GREED") else np.nan
    m["vix"] = ctx.level("VIX").reindex(idx, method="ffill", limit=5) if ctx.has("VIX") else np.nan
    if ctx.has("TLT"):
        rr = pd.concat([ctx.level("SPY").pct_change(), ctx.level("TLT").pct_change()], axis=1).reindex(idx)
        m["sbc"] = rr.iloc[:, 0].rolling(60).corr(rr.iloc[:, 1])
    else:
        m["sbc"] = np.nan
    if ctx.has("QQQ"):
        q = (ctx.level("QQQ") / ctx.level("SPY")).reindex(idx)
        m["rel"] = q
        m["rel_up"] = (q > q.rolling(200).mean()) & (q / q.shift(126) > 1)
    m["spy_rsi"] = rsi(ctx.level("SPY")).reindex(idx)
    # 물가: CPI는 다음 달 중순에 발표되므로 그때부터 안다고 본다. 빠진 달(2025-10)은 앞뒤로 메운다
    if ctx.has("CPIAUCSL"):
        c = monthly(ctx.level("CPIAUCSL"))
        yoy = c / c.shift(12) - 1
        lag = lambda x: x.set_axis(x.index + pd.DateOffset(months=1, days=14)).reindex(idx, method="ffill")
        m["cpi_yoy"], m["cpi_yoy6"] = lag(yoy) * 100, lag(yoy.shift(6)) * 100
        m["cpi_month"] = lag(pd.Series(c.index, index=c.index))
    else:
        m["cpi_yoy"] = m["cpi_yoy6"] = np.nan
    m["infl_bad"] = (m.cpi_yoy > 4) | (m.cpi_yoy > m.cpi_yoy6)
    if ctx.has("DGS10"):
        y = ctx.level("DGS10").reindex(idx, method="ffill")
        m["y10"], m["y10_chg6"] = y, y - y.shift(126)
    else:
        m["y10"] = m["y10_chg6"] = np.nan
    m["rate_fall"] = m.y10_chg6 < -0.5
    m["macro"] = m.rate_fall.astype(int) - m.infl_bad.astype(int)
    m["fear"] = (m.fg < 25) | (m.vix > 30)
    m["extreme"] = (m.fg < 15) | (m.vix > 35)
    m["greed"] = (m.fg > 75) & (m.spy_rsi > 70)
    return m


def product_frame(ctx, t: str, m: pd.DataFrame) -> pd.DataFrame:
    """상품별 값. 2배 상품의 신호는 기초지수(SSO→SPY, QLD→QQQ)로 판단한다."""
    c = ctx.level(t)
    b = ctx.level(BASE.get(t, t)).reindex(c.index).ffill()
    f = pd.DataFrame(index=c.index)
    f["close"], f["base"] = c, b
    f["rsi"], f["rsi_w"] = rsi(b), _wk_rsi(b)
    f["ma50"], f["ma200"] = b.rolling(50).mean(), b.rolling(200).mean()
    f["dist200"] = b / f.ma200 - 1
    f["aligned"] = (b > f.ma200) & (f.ma50 > f.ma200)
    f["dd"] = b / b.cummax() - 1
    mid, sd = b.rolling(20).mean(), b.rolling(20).std()
    f["pb"] = (b - (mid - 2 * sd)) / (4 * sd)
    f["vol"] = b.pct_change().rolling(20).std() * np.sqrt(252)
    f["hi52"] = b >= b.rolling(252).max()
    f["gc"] = (f.ma50 > f.ma200) & (f.ma50.shift(5) <= f.ma200.shift(5))
    f["dc"] = (f.ma50 < f.ma200) & (f.ma50.shift(5) >= f.ma200.shift(5))
    return f.join(m, how="left")


# ---------- 신호 목록 (side: buy = 과거에 이후 수익이 좋았던 쪽으로 알려진 신호, caution = 주의 신호, info = 상태)
SIGNALS = [
    ("rsi30", "일봉 RSI 30 이하 (과매도)", "buy", lambda f: f.rsi < 30),
    ("rsi70", "일봉 RSI 70 이상 (과매수)", "caution", lambda f: f.rsi > 70),
    ("rsi80", "일봉 RSI 80 이상 (강한 과매수)", "caution", lambda f: f.rsi > 80),
    ("wrsi30", "주봉 RSI 30 이하", "buy", lambda f: f.rsi_w < 30),
    ("wrsi70", "주봉 RSI 70 이상", "caution", lambda f: f.rsi_w > 70),
    ("bbl", "볼린저 밴드 아래로 이탈", "buy", lambda f: f.pb < 0),
    ("bbu", "볼린저 밴드 위로 돌파", "caution", lambda f: f.pb > 1),
    ("above200", "200일선 위", "info", lambda f: f.base > f.ma200),
    ("below200", "200일선 아래", "info", lambda f: f.base < f.ma200),
    ("align", "정배열 (가격 > 50일선 > 200일선)", "info", lambda f: f.aligned),
    ("deep200", "200일선보다 10% 넘게 아래", "caution", lambda f: f.dist200 < -0.10),
    ("gc", "골든크로스 (최근 5일 안)", "buy", lambda f: f.gc),
    ("dc", "데드크로스 (최근 5일 안)", "caution", lambda f: f.dc),
    ("hi52", "52주 신고가", "info", lambda f: f.hi52),
    ("dd10", "고점 대비 −10~−20%", "buy", lambda f: (f.dd <= -0.10) & (f.dd > -0.20)),
    ("dd20", "고점 대비 −20~−30%", "buy", lambda f: (f.dd <= -0.20) & (f.dd > -0.30)),
    ("dd30", "고점 대비 −30% 이하", "buy", lambda f: f.dd <= -0.30),
    ("fg25", "공포탐욕 25 미만 (극단적 공포)", "buy", lambda f: f.fg < 25),
    ("fg15", "공포탐욕 15 미만", "buy", lambda f: f.fg < 15),
    ("fg75", "공포탐욕 75 초과 (극단적 탐욕)", "caution", lambda f: f.fg > 75),
    ("vix30", "VIX 30 초과", "buy", lambda f: f.vix > 30),
    ("fear_down", "극단적 공포 + 200일선 아래", "buy", lambda f: (f.fg < 25) & (f.base < f.ma200)),
    ("rsi_down", "RSI 30 이하 + 200일선 아래 (하락장 과매도)", "buy", lambda f: (f.rsi < 30) & (f.base < f.ma200)),
    ("rsi_up", "RSI 30 이하 + 200일선 위 (상승장 눌림)", "buy", lambda f: (f.rsi < 30) & (f.base > f.ma200)),
    ("hot", "극단적 탐욕 + RSI 70 이상", "caution", lambda f: (f.fg > 75) & (f.rsi > 70)),
]


def signal_report(ctx, frames: dict) -> dict:
    """상품별: 모든 신호의 과거 통계와 오늘 켜졌는지."""
    out = {}
    for t, f in frames.items():
        rows = []
        for sid, name, side, fn in SIGNALS:
            try:
                mask = fn(f).fillna(False).astype(bool)
            except Exception:
                continue
            st = stats(f.close, mask)
            if st is None:
                continue
            rows.append({"id": sid, "name": name, "side": side, "on": bool(mask.iloc[-1]), **st})
        out[t] = rows
    return out


def _sig(report: dict, t: str, sid: str, h: str = "63") -> str:
    """신호 통계를 한 줄로: '과거 3개월 뒤 오른 비율 80% (평소 69%)'."""
    r = next((x for x in report.get(t, []) if x["id"] == sid), None)
    if not r or not r.get(h):
        return ""
    s = r[h]
    return f"과거 이런 날 {HNAME[int(h)]} 뒤 오른 비율 {s['win']}% (평소 {s['bwin']}%), 평균 {s['mean']:+.1f}% (평소 {s['bmean']:+.1f}%)"


# ---------- 종합 판단: 묶음별 점수 (모두 과거 전체에 대해 계산 → 오늘 값 + 과거 성적)
def _z(idx) -> pd.Series:
    return pd.Series(0, index=idx, dtype=float)


def group_scores(ctx, frames: dict, m: pd.DataFrame, ta_today: dict | None = None) -> list[dict]:
    """각 묶음: id, 이름, 무엇을 보나, 근거 강도, 상품별 점수 시계열(hist)과 오늘 이유(why)."""
    idx = m.index
    F = {t: f.reindex(idx) for t, f in frames.items()}
    first_tier = ctx.rules.get("tiers", [{"drawdown": 0.10}])[0]["drawdown"] if ctx.rules else 0.10
    groups = []

    # 1) 공포·과열
    g = {t: _z(idx) for t in PRODUCTS + ["CASH"]}
    fear, ext, greed = m.fear.fillna(False), m.extreme.fillna(False), m.greed.fillna(False)
    for t in ("SPY", "SCHD"):
        if t in F:
            g[t] = fear.astype(float)
    if "QQQ" in F:
        g["QQQ"] = (fear & (F["QQQ"].dist200 > -0.10)).astype(float)
    for t in ("SSO", "QLD"):
        if t in F:
            g[t] = (fear & (F[t].base > F[t].ma200)).astype(float) - greed.astype(float)
    if "TLT" in F:
        g["TLT"] = (ext & (m.sbc < 0)).astype(float)
    g["CASH"] = greed.astype(float) - fear.astype(float)
    fg_now = m.fg.iloc[-1]
    vix_now = m.vix.iloc[-1]
    state = ("공포 구간" if fear.iloc[-1] else "과열 구간" if greed.iloc[-1] else "보통")
    groups.append({"id": "fear", "name": "공포·과열", "strength": "강함",
                   "what": "공포탐욕지수와 VIX로 시장 심리가 한쪽으로 쏠렸는지 본다. 과거엔 공포가 클 때 산 쪽이 이후 수익이 좋았고, 과열 때는 단기 수익이 평소보다 낮았다.",
                   "now": f"공포탐욕 {fg_now:.0f} · VIX {vix_now:.1f} → {state}" if fg_now == fg_now else f"VIX {vix_now:.1f} → {state}",
                   "hist": g, "why": {
                       "SPY": "공포 구간: " + _sig(REPORT, "SPY", "fg25") if fear.iloc[-1] else "공포·과열 아님",
                       "SCHD": "공포 구간: " + _sig(REPORT, "SCHD", "fg25") if fear.iloc[-1] else "공포·과열 아님",
                       "QQQ": ("공포 구간이지만 QQQ가 200일선보다 10% 넘게 아래 → 과거 이런 깊은 하락 추세에선 성과가 나빠 점수 안 줌" if fear.iloc[-1] and g["QQQ"].iloc[-1] == 0
                               else "공포 구간: " + _sig(REPORT, "QQQ", "fg25") if fear.iloc[-1] else "공포·과열 아님"),
                       "SSO": ("과열 구간에 2배 추격은 자제" if greed.iloc[-1] else "상승 추세 속 공포 = 눌림" if g["SSO"].iloc[-1] > 0
                               else "공포 구간이지만 SPY가 200일선 아래 → 2배는 하락 단계 규칙에 맡김" if fear.iloc[-1] else "공포·과열 아님"),
                       "QLD": ("과열 구간에 2배 추격은 자제" if greed.iloc[-1] else "상승 추세 속 공포 = 눌림" if g["QLD"].iloc[-1] > 0
                               else "공포 구간이지만 QQQ가 200일선 아래 → 2배는 하락 단계 규칙에 맡김" if fear.iloc[-1] else "공포·과열 아님"),
                       "TLT": "극단적 공포 + 주식·채권이 반대로 움직이는 중 → 채권으로 피신하는 돈이 몰리기 쉬움" if g["TLT"].iloc[-1] > 0 else "극단적 공포가 아니거나 채권이 주식과 같이 움직이는 중",
                       "CASH": "공포 구간 → 대기자금을 쓰는 쪽" if fear.iloc[-1] else "과열 구간 → 대기자금은 아껴 둠" if greed.iloc[-1] else "보통",
                   }})

    # 2) 추세 (200일선)
    g = {t: _z(idx) for t in PRODUCTS + ["CASH"]}
    why = {}
    for t in ("SPY", "SCHD"):
        if t in F:
            g[t] = F[t].aligned.fillna(False).astype(float)
            why[t] = "정배열(가격 > 50일선 > 200일선): 과거 이런 날은 3개월 중 최악 낙폭이 작았음" if g[t].iloc[-1] > 0 else "정배열 아님 (SPY·SCHD는 200일선 아래여도 과거 성과가 나쁘지 않아 감점은 안 함)"
    if "QQQ" in F:
        f = F["QQQ"]
        g["QQQ"] = f.aligned.fillna(False).astype(float) - (f.dist200 < -0.10).astype(float)
        why["QQQ"] = ("정배열" if g["QQQ"].iloc[-1] > 0 else "200일선보다 10% 넘게 아래: " + _sig(REPORT, "QQQ", "deep200") if g["QQQ"].iloc[-1] < 0 else "정배열 아님")
    for t, lim_up, lim_dn in (("SSO", 0.25, 0.30), ("QLD", 0.30, 0.35)):
        if t in F:
            f = F[t]
            up = f.aligned.fillna(False) & (f.vol < lim_up)
            dn = (f.base < f.ma200) & (f.vol > lim_dn)
            if t == "QLD":
                dn = dn | (f.dist200 < -0.10)
            g[t] = up.astype(float) - dn.astype(float)
            why[t] = (f"기초지수 정배열 + 변동성 {f.vol.iloc[-1] * 100:.0f}% (낮음) → 2배에 유리한 조건" if g[t].iloc[-1] > 0
                      else f"기초지수 200일선 아래 + 변동성 {f.vol.iloc[-1] * 100:.0f}% → 2배는 흔들림 손실이 커지는 조건" if g[t].iloc[-1] < 0
                      else f"변동성 {f.vol.iloc[-1] * 100:.0f}%, 뚜렷한 유불리 없음")
    why["TLT"] = "TLT는 200일선 위·아래로 이후 성과 차이가 거의 없어 반영 안 함"
    why["CASH"] = "-"
    groups.append({"id": "trend", "name": "추세 (200일선)", "strength": "중간",
                   "what": "가격이 200일 이동평균 위에서 정배열이면 상승 추세. 수익을 더 주기보다는 큰 낙폭을 피하는 데 도움이 됐다. QQQ는 200일선보다 깊게 빠졌을 때 과거 성과가 나빴다.",
                   "now": " · ".join(f"{t} {F[t].dist200.iloc[-1] * 100:+.1f}%" for t in ("SPY", "QQQ", "SCHD", "TLT") if t in F) + " (200일선 대비)",
                   "hist": g, "why": why})

    # 2-1) 물가·금리 (긴 자료로 확인됨)
    g = {t: _z(idx) for t in PRODUCTS + ["CASH"]}
    mac = m.macro.fillna(0)
    for t in ("SPY", "QQQ", "SCHD", "SSO", "QLD"):
        if t in F:
            g[t] = mac.astype(float)
    mv = int(mac.iloc[-1])
    ev = MACRO_EVIDENCE[mv]
    yoy, yoy6, chg = m.cpi_yoy.iloc[-1], m.cpi_yoy6.iloc[-1], m.y10_chg6.iloc[-1]
    parts = []
    if m.rate_fall.iloc[-1]:
        parts.append(f"10년 금리 6개월 {chg:+.2f}%p 하락(+1)")
    if m.infl_bad.iloc[-1]:
        parts.append(f"물가 1년 {yoy:.1f}%" + (" (4% 초과)" if yoy > 4 else f", 6개월 전 {yoy6:.1f}%보다 높음") + "(−1)")
    state_txt = " · ".join(parts) if parts else "금리 큰 하락 없음, 물가 4% 이하이고 오르지 않음"
    eq_why = f"물가·금리 점수 {mv:+d}: {state_txt} → 1962년 이후 이 점수 뒤 3개월 S&P500 평균 {ev[0]:+.1f}%, 오른 비율 {ev[1]}%"
    groups.append({"id": "macro", "name": "물가·금리", "strength": "강함",
                   "what": "10년 금리가 6개월 동안 0.5%p 넘게 내렸으면 +1, 물가(CPI 1년 상승률)가 4%를 넘거나 6개월 전보다 높으면 −1. 1962년 이후 S&P500에서 점수가 높을수록 이후 3개월 수익이 일관되게 좋았다(−1: +1.2%, 0: +2.9%, +1: +4.8%, 앞·뒤 시기 모두 같은 순서).",
                   "now": f"10년 금리 {m.y10.iloc[-1]:.2f}% (6개월 {chg:+.2f}%p) · 물가 1년 {yoy:.1f}% (6개월 전 {yoy6:.1f}%) → {mv:+d}",
                   "hist": g, "why": {**{t: eq_why for t in ("SPY", "QQQ", "SCHD", "SSO", "QLD")},
                                      "TLT": "주식 쪽 판정에 쓰는 묶음 (물가가 4%를 넘었던 때는 이후 1년 주식이 채권보다 평균 6.5%p 뒤처졌음)",
                                      "CASH": "-"}})

    # 3) 하락 단계 규칙 (사용자가 정한 규칙)
    g = {t: _z(idx) for t in PRODUCTS + ["CASH"]}
    why = {}
    act = pd.Series(False, index=idx)
    for t in ("SSO", "QLD"):
        if t in F:
            on = F[t].dd <= -first_tier
            g[t] = on.astype(float)
            act = act | on.fillna(False)
            why[t] = (f"{BASE[t]} 고점 대비 {F[t].dd.iloc[-1] * 100:.1f}% → 규칙상 대기자금 투입 단계 (자세한 단계는 '하락 단계 규칙' 칸)" if on.iloc[-1]
                      else f"{BASE[t]} 고점 대비 {F[t].dd.iloc[-1] * 100:.1f}% → 아직 첫 단계(−{first_tier * 100:.0f}%) 전")
    g["CASH"] = -act.astype(float)
    why["CASH"] = "투입 단계 → 대기자금을 정해 둔 비율만큼 쓰는 쪽" if act.iloc[-1] else "투입 단계 아님"
    for t in ("SPY", "QQQ", "SCHD", "TLT"):
        why[t] = "이 규칙은 2배 상품(SSO·QLD)과 대기자금에만 해당"
    groups.append({"id": "tier", "name": "하락 단계 규칙 (내가 정한 규칙)", "strength": "규칙",
                   "what": "SPY·QQQ가 고점에서 정해 둔 만큼 빠지면 대기자금을 2배 상품에 단계적으로 넣는 규칙. 과거 성적보다 미리 정한 약속을 지키는 용도.",
                   "now": " · ".join(f"{BASE[t]} {F[t].dd.iloc[-1] * 100:.1f}%" for t in ("SSO", "QLD") if t in F),
                   "hist": g, "why": why})

    # 4) 채권 방어력 (SPY–TLT 60일 상관)
    g = {t: _z(idx) for t in PRODUCTS + ["CASH"]}
    c = m.sbc
    g["TLT"] = (c < -0.3).astype(float) - (c > 0).astype(float)
    g["CASH"] = (c > 0).astype(float)
    cv = c.iloc[-1]
    groups.append({"id": "hedge", "name": "채권 방어력 (주식·채권 상관)", "strength": "강함",
                   "what": "최근 60일 SPY와 TLT가 반대로 움직였는지(상관 마이너스) 본다. 과거 상관이 −0.3보다 낮을 때 주식이 3개월에 5% 넘게 빠지면 TLT가 81% 확률로 올라 방어해 줬고, 상관이 +0.3보다 높을 때는 12%만 올랐다.",
                   "now": f"상관 {cv:+.2f}",
                   "hist": g, "why": {
                       "TLT": "주식과 반대로 움직이는 중 → 주식 하락 때 방어 기대 큼" if cv < -0.3 else "주식과 같이 움직이는 중 → 방어 기대 낮음" if cv > 0 else "상관이 약해 방어 효과 애매",
                       "CASH": "채권이 방어를 못 하는 국면 → 방어용은 현금(대기자금)이 나음" if cv > 0 else "-",
                       **{t: "-" for t in ("SPY", "QQQ", "SCHD", "SSO", "QLD")}}})

    # 5) 상대강도 (QQQ/SPY)
    g = {t: _z(idx) for t in PRODUCTS + ["CASH"]}
    if "rel_up" in m:
        ru = m.rel_up.fillna(False)
        for t in ("QQQ", "QLD"):
            g[t] = ru.astype(float)
        rnow = m.rel.iloc[-1] / m.rel.iloc[-127] - 1
        groups.append({"id": "rel", "name": "상대강도 (QQQ/SPY)", "strength": "약함",
                       "what": "QQQ가 SPY보다 강한 흐름(비율이 200일선 위 + 6개월 상승)이면 기술주 쪽에 +1. 과거 이 흐름은 약하게나마 이어졌다(3개월 뒤 QQQ 우위 +1.1%p). 배당주(SCHD)는 오히려 오른 뒤 뒤처지는 경향이라 이 방식을 쓰지 않는다.",
                       "now": f"QQQ/SPY 6개월 {rnow * 100:+.1f}%, 200일선 {'위' if m.rel.iloc[-1] > m.rel.rolling(200).mean().iloc[-1] else '아래'}",
                       "hist": g, "why": {
                           "QQQ": "QQQ가 SPY보다 강한 흐름 유지 중" if ru.iloc[-1] else "QQQ 우위 흐름 아님",
                           "QLD": "QQQ가 SPY보다 강한 흐름 유지 중" if ru.iloc[-1] else "QQQ 우위 흐름 아님",
                           "SCHD": "배당주는 상대강도 추세가 과거에 이어지지 않아 반영 안 함",
                           **{t: "-" for t in ("SPY", "TLT", "SSO", "CASH")}}})

    # 6) 기술적 분석 (월봉→주봉→일봉). 과거 성적 계산엔 추세 부분만 쓴다
    g = {t: _z(idx) for t in PRODUCTS + ["CASH"]}
    why = {}
    for t in PRODUCTS:
        if t not in F:
            continue
        b = F[t].base
        mo = b.resample("ME").last()
        wk = b.resample("W-FRI").last()
        mtr = np.sign((mo > mo.rolling(10).mean()).astype(int) * (mo.rolling(10).mean().diff(3) > 0) - (mo < mo.rolling(10).mean()).astype(int) * (mo.rolling(10).mean().diff(3) < 0))
        wtr = np.sign((wk > wk.rolling(40).mean()).astype(int) * (wk.rolling(40).mean().diff(4) > 0) - (wk < wk.rolling(40).mean()).astype(int) * (wk.rolling(40).mean().diff(4) < 0))
        dma = b.rolling(200).mean()
        dtr = np.sign((b > dma).astype(int) * (dma.diff(20) > 0) - (b < dma).astype(int) * (dma.diff(20) < 0))
        mtr = mtr.reindex(idx, method="ffill").shift(1)
        wtr = wtr.reindex(idx, method="ffill").shift(1)
        sc = 2 * mtr + 1.5 * wtr + dtr.reindex(idx)
        g[t] = (sc >= 2.5).astype(float) - (sc <= -2.5).astype(float)
        tt = (ta_today or {}).get(BASE.get(t, t))
        if tt:
            g[t].iloc[-1] = 1.0 if tt["total"] >= 2.5 else -1.0 if tt["total"] <= -2.5 else 0.0
            why[t] = f"{BASE.get(t, t)} 월·주·일봉 종합 {tt['total']:+.1f}점 ({tt['label']})"
        else:
            why[t] = "기술적 분석 없음"
    why["CASH"] = "-"
    groups.append({"id": "ta", "name": "기술적 분석 (월봉→주봉→일봉)", "strength": "중간",
                   "what": "월봉 추세에 가장 큰 무게(2), 주봉(1.5), 일봉(1)을 두고 추세·고점저점 구조·MACD·패턴 과거 성적을 더한 점수. +2.5 이상이면 +1, −2.5 이하면 −1. 자세한 내용은 '기술적 분석' 탭.",
                   "now": " · ".join(f"{t} {ta_today[t]['total']:+.1f}" for t in ("SPY", "QQQ", "SCHD", "TLT") if ta_today and t in ta_today),
                   "hist": g, "why": why})
    return groups


REPORT: dict = {}  # signal_report 결과 (이유 문장에 통계를 넣으려고 잠시 보관)


def verdict(v: float, cash: bool = False) -> str:
    if cash:
        return "아껴 둠 (유지)" if v >= 1 else "쓰는 쪽 (투입)" if v <= -1 else "그대로"
    return "늘림 우위" if v >= 2 else "조금 늘림" if v >= 1 else "줄임 우위" if v <= -2 else "조금 줄임" if v <= -1 else "유지"


def _bt_total(tot: pd.Series, c: pd.Series) -> list[dict]:
    """지표 의견 합계가 같았던 날들의 이후 성적 (참고용: 뚜렷한 예측력은 없었다)."""
    tt = tot.reindex(c.index)
    valid = tt.index >= pd.Timestamp("2003-01-01")
    out = []
    for lab, mask in (("−2 이하", tt <= -2), ("−1", tt == -1), ("0", tt == 0), ("+1", tt == 1), ("+2 이상", tt >= 2)):
        st = stats(c, mask & valid)
        if st and st.get("63"):
            out.append({"bucket": lab, "days": st["days"], "eps": st["eps"], "m3": st["63"]["mean"], "w3": st["63"]["win"],
                        "bm3": st["63"]["bmean"], "bw3": st["63"]["bwin"]})
    return out


NAMES = {"SPY": "SPY (S&P500)", "QQQ": "QQQ (나스닥100)", "SCHD": "SCHD (배당)", "TLT": "TLT (미국 장기채)",
         "SSO": "SSO (S&P500 2배)", "QLD": "QLD (나스닥100 2배)", "CASH": "대기자금 (현금)"}


EQ_LABEL = {2: ("분할 매수 우위 (강)", "buy"), 1: ("분할 매수 우위", "buy"), 0: ("평소대로", "hold"),
            -1: ("보수적으로", "caution"), -2: ("추격 매수 자제", "caution")}


def equity_score(fear: bool, macro: int, greed: bool, deep_qqq: bool) -> int:
    """주식형(SPY·QQQ·SCHD) 근거 점수: 극단적 공포 +1 (QQQ가 200일선보다 10% 넘게 아래면 0), 물가·금리 ±1, 과열 −1."""
    return int((1 if fear and not deep_qqq else 0) + macro - (1 if greed else 0))


def combine(groups: list[dict], frames: dict, m: pd.DataFrame, an: dict, ta_today: dict | None = None) -> dict:
    """상품별 판정. 판정 근거(why)에는 과거 자료로 확인된 것만 쓴다:
    극단적 공포 · 물가·금리 · 과열 (주식형 근거 점수), 200일선 아래·기술적 하락 우위 (낙폭 위험 꼬리표),
    주식·채권 상관 (TLT), 하락 단계 규칙 (2배·대기자금).
    기술적 분석 점수·상대강도·비슷한 날·지표 의견 합계는 참고(notes)로만 보여 준다."""
    G = {g["id"]: g for g in groups}

    def tv(gid, t):
        g = G.get(gid)
        return int(g["hist"][t].iloc[-1]) if g and t in g["hist"] else 0

    fear, greed = bool(m.fear.iloc[-1]), bool(m.greed.iloc[-1])
    sbc = float(m.sbc.iloc[-1])
    mac = int(np.nan_to_num(m.macro.iloc[-1]))
    rows = []
    for t in PRODUCTS:
        if t not in frames:
            continue
        f = frames[t]
        b = BASE.get(t, t)
        below = bool(f.base.iloc[-1] < f.ma200.iloc[-1])
        deep = bool(f.dist200.iloc[-1] < -0.10)
        vol = float(f.vol.iloc[-1])
        tt = (ta_today or {}).get(b)
        ta_down = bool(tt and tt["total"] <= -2.5)
        tags, why, score = [], [], None
        if t == "TLT":
            verdict, tone = (("방어용 보유 의미 큼", "buy") if sbc < -0.3 else ("방어용으론 약함", "caution") if sbc > 0
                             else ("방어 효과 애매", "hold"))
            why.append(G["hedge"]["why"]["TLT"] + f" (60일 상관 {sbc:+.2f})")
            if fear and sbc < 0:
                why.append("극단적 공포 + 반대로 움직이는 국면 → 과거 TLT로 피신하는 돈이 몰리기 쉬웠음")
        elif t in ("SSO", "QLD"):
            if tv("tier", t) > 0:
                verdict, tone = "규칙상 투입 단계", "buy"
            elif greed:
                verdict, tone = "추격 자제", "caution"
            else:
                verdict, tone = "규칙 대기", "hold"
            why.append(G["tier"]["why"][t])
            if greed:
                why.append("과열 구간: " + _sig(REPORT, t, "hot"))
            if below and vol > (0.30 if t == "SSO" else 0.35):
                tags.append("흔들림 손실 큼")
                why.append(f"{b}가 200일선 아래 + 변동성 {vol * 100:.0f}% → 2배는 오르내림만으로 손실이 쌓이기 쉬움")
            elif f.aligned.iloc[-1] and vol < 0.25:
                tags.append("2배에 좋은 조건")
        else:
            dq = t == "QQQ" and deep
            score = equity_score(fear, mac, greed, dq)
            verdict, tone = EQ_LABEL[max(-2, min(2, score))]
            if fear and not dq:
                why.append("극단적 공포(+1): " + _sig(REPORT, t, "fg25", "252"))
            elif fear:
                why.append("극단적 공포지만 QQQ가 200일선보다 10% 넘게 아래 → 0점 (깊은 하락장에선 과거 성과가 나빴음): " + _sig(REPORT, t, "deep200"))
            else:
                why.append("극단적 공포 아님 (0)")
            why.append(G["macro"]["why"][t] if "macro" in G else "물가·금리 자료 없음")
            if greed:
                why.append("과열(−1): " + _sig(REPORT, t, "hot"))
        if t != "TLT":
            if below or ta_down:
                tags.append("낙폭 위험 큼")
                r = next((x for x in REPORT.get(t, []) if x["id"] == "below200"), None)
                if below and r and r.get("worst"):
                    why.append(f"200일선 아래: 과거 이런 날 산 뒤 3개월 안에 보통 {r['worst']['med']:.1f}%, 나쁠 땐 {r['worst']['p10']:.1f}%까지 빠짐")
                if ta_down:
                    why.append(f"기술적 분석 하락 우위({tt['total']:+.1f}): 1963년 이후 S&P500에서 이런 때 이후 3개월 최악 낙폭이 평소보다 {TA_RISK_EVIDENCE}%p 더 깊었음")
            elif f.aligned.iloc[-1] and t in ("SPY", "QQQ", "SCHD"):
                tags.append("추세 양호")
        notes = [f"{g['name']}: {g['why'].get(t, '-')}" for g in groups if g["id"] in ("ta", "rel") and g["why"].get(t, "-") not in ("-", "기술적 분석 없음")]
        tilt = {g["id"]: tv(g["id"], t) for g in groups}
        tot = sum(g["hist"][t] for g in groups if t in g["hist"])
        rows.append({"id": t, "name": NAMES[t], "verdict": verdict, "tone": tone, "tags": tags, "why": why, "notes": notes,
                     "score": score, "tilt": tilt, "total": int(tot.iloc[-1]), "analog": an.get(t), "bt": _bt_total(tot, f.close)})
    tier_on = any(tv("tier", t) > 0 for t in ("SSO", "QLD"))
    cv, ct = (("쓰는 쪽 (정해 둔 비율만큼)", "buy") if tier_on else ("일부 쓰는 쪽", "buy") if fear else
              ("아껴 둠", "caution") if greed else ("그대로", "hold"))
    cwhy = [G["tier"]["why"]["CASH"]]
    if fear:
        cwhy.append("극단적 공포 구간 → 대기자금 일부를 쓰는 쪽")
    if greed:
        cwhy.append("과열 구간 → 대기자금은 아껴 둠")
    if sbc > 0:
        cwhy.append("채권이 주식과 같이 움직이는 중 → 방어 자산으로는 현금이 나음")
    rows.append({"id": "CASH", "name": NAMES["CASH"], "verdict": cv, "tone": ct, "tags": [], "why": cwhy, "notes": [],
                 "score": None, "tilt": {g["id"]: tv(g["id"], "CASH") for g in groups}, "total": None, "analog": None, "bt": []})
    return {"rows": rows}


# ---------- 과거 비슷한 날
ANALOG_COLS = ["추세", "RSI", "심리", "하락폭"]
ANALOG_STEPS = ([], ["하락폭"], ["하락폭", "RSI"])  # 같은 날이 40일 미만이면 이 순서로 조건을 뺀다
ANALOG_MIN = 40


def analog_states(f: pd.DataFrame) -> pd.DataFrame:
    st = pd.DataFrame(index=f.index)
    st["추세"] = np.where(f.base > f.ma200, "200일선 위", "200일선 아래")
    st["RSI"] = pd.cut(f.rsi, [-1, 35, 65, 101], labels=["RSI 35 이하", "RSI 35~65", "RSI 65 이상"]).astype(str)
    fear = (f.fg < 25) | (f.vix > 30)
    st["심리"] = np.where(fear, "공포", np.where(f.fg > 75, "탐욕", "보통"))
    st["하락폭"] = pd.cut(f.dd, [-1.01, -0.15, -0.05, 0.01], labels=["고점 −15% 넘게 하락", "고점 −5~−15%", "고점 근처"]).astype(str)
    return st


def judge(s: dict | None) -> str:
    """비슷한 날의 3개월 성적이 평소보다 확실히 좋으면 '유리', 확실히 나쁘면 '불리'."""
    if not s or not s.get("63") or s["eps"] < 5:
        return "자료 부족"
    x = s["63"]
    if x["win"] - x["bwin"] >= 5 and x["mean"] - x["bmean"] >= 1.0:
        return "유리"
    if x["win"] - x["bwin"] <= -5 and x["mean"] - x["bmean"] <= -1.0:
        return "불리"
    return "비슷"


def analogs(frames: dict) -> dict:
    """오늘과 같은 상태였던 날들의 이후 수익률 (최근 63거래일은 결과가 안 나와 뺀다)."""
    out = {}
    for t, f in frames.items():
        st = analog_states(f)
        today = st.iloc[-1]
        res = {"state": [f"{c}: {today[c]}" for c in ANALOG_COLS], "used": [], "stats": None, "judge": "자료 부족"}
        for drop in ANALOG_STEPS:
            use = [c for c in ANALOG_COLS if c not in drop]
            mk = pd.Series(np.logical_and.reduce([st[c] == today[c] for c in use]), index=st.index)
            mk.iloc[-63:] = False
            if mk.sum() >= ANALOG_MIN:
                s = stats(f.close, mk)
                res.update(used=use, stats=s, judge=judge(s))
                break
        out[t] = res
    return out


def analog_walkforward(f: pd.DataFrame, start: str = "2006-01-01") -> pd.DataFrame:
    """그날까지 결과가 나온 과거 자료만으로 '비슷한 날' 판정을 했다면 실제로 어땠나 (미래 정보 없이 검증)."""
    st = analog_states(f)
    y = fwd(f.close, 63)
    n = len(f)
    pos = np.arange(n)
    known_lag = 64  # s일의 63일 수익은 s+64일에야 알 수 있다
    out_edge_w = np.full(n, np.nan)
    out_edge_m = np.full(n, np.nan)
    out_eps = np.zeros(n)
    yv = y.values
    ok = ~np.isnan(yv)
    allc = np.cumsum(np.where(ok, yv, 0)); alln = np.cumsum(ok)
    allw = np.cumsum(np.where(ok, yv > 0, 0))
    done = np.zeros(n, bool)
    for drop in ANALOG_STEPS:
        use = [c for c in ANALOG_COLS if c not in drop]
        key = np.array(["|".join(map(str, r)) for r in st[use].astype(object).fillna("na").values])
        for k in np.unique(key):
            idx = pos[(key == k) & ok]
            if len(idx) == 0:
                continue
            cs, cw = np.cumsum(yv[idx]), np.cumsum(yv[idx] > 0)
            tgt = pos[(key == k) & ~done]
            j = np.searchsorted(idx, tgt - known_lag, side="right")
            cnt = j
            good = cnt >= ANALOG_MIN
            tg, jj = tgt[good], j[good]
            lim = tg - known_lag
            bm = allc[lim] / alln[lim]
            bw = allw[lim] / alln[lim]
            out_edge_m[tg] = cs[jj - 1] / jj - bm
            out_edge_w[tg] = cw[jj - 1] / jj - bw
            done[tg] = True
    df = pd.DataFrame({"edge_m": out_edge_m * 100, "edge_w": out_edge_w * 100, "y": yv * 100}, index=f.index)
    return df[(df.index >= start)].dropna()


def walkforward_report(frames: dict) -> dict:
    out = {}
    for t, f in frames.items():
        d = analog_walkforward(f)
        if len(d) < 200:
            continue
        lab = np.where((d.edge_w >= 5) & (d.edge_m >= 1), "유리", np.where((d.edge_w <= -5) & (d.edge_m <= -1), "불리", "비슷"))
        rows = []
        for k in ("유리", "비슷", "불리"):
            y = d.y[lab == k]
            if len(y):
                rows.append({"judge": k, "days": int(len(y)), "mean": round(y.mean(), 1), "win": round((y > 0).mean() * 100)})
        out[t] = {"rows": rows, "base": {"mean": round(d.y.mean(), 1), "win": round((d.y > 0).mean() * 100)},
                  "from": d.index[0].strftime("%Y-%m")}
    return out


# ---------- 비율 차트 해석
RATIO_MEANING = {
    ("QQQ", "SPY"): "오르면 기술주(나스닥100)가 시장 전체보다 강함. 기술주 쏠림 정도.",
    ("SCHD", "SPY"): "오르면 배당·가치주가 시장 전체보다 강함. 보통 시장이 불안하거나 금리가 오를 때 오른다.",
    ("TLT", "SPY"): "오르면 장기채가 주식보다 강함. 경기 걱정이 크거나 금리가 내릴 때 오른다.",
    ("QQQ", "TLT"): "오르면 위험자산(기술주)이 안전자산(장기채)보다 강함. 시장의 위험 선호.",
    ("HYG", "IEF"): "오르면 하이일드(신용 낮은 회사채)가 국채보다 강함. 돈을 빌려주는 쪽이 위험을 기꺼이 지는 중 = 신용 위험 선호.",
    ("SCHD", "QQQ"): "오르면 배당주가 기술주보다 강함. 성장주에서 가치주로 돈이 옮겨 가는지 본다.",
}


def ratio_info(ctx, a: str, b: str) -> dict | None:
    if not (ctx.has(a) and ctx.has(b)):
        return None
    df = pd.concat([ctx.level(a), ctx.level(b)], axis=1, join="inner").dropna()
    df.columns = [a, b]
    r = df[a] / df[b]
    ma = r.rolling(200).mean()
    chg = {k: round((r.iloc[-1] / r.iloc[-1 - n] - 1) * 100, 1) for k, n in (("1M", 21), ("3M", 63), ("6M", 126), ("1Y", 252)) if len(r) > n}
    r5 = r.iloc[-1260:]
    pct = round(float((r5 <= r.iloc[-1]).mean() * 100))
    above = bool(r.iloc[-1] > ma.iloc[-1])
    up6 = chg.get("6M", 0) > 0
    state = ("앞쪽 우위 흐름 (200일선 위, 6개월 상승)" if above and up6 else "뒤쪽 우위 흐름 (200일선 아래, 6개월 하락)" if not above and not up6
             else "흐름 바뀌는 중")
    # 지금과 같은 상태(200일선 위·아래 × 6개월 오름·내림)일 때 이후 3·6개월 상대수익
    cond = ((r > ma) == above) & ((r / r.shift(126) > 1) == up6)
    out_st = {}
    for h in (63, 126):
        rel = fwd(df[a], h) - fwd(df[b], h)
        s, allr = rel[cond].dropna(), rel.dropna()
        if len(s) > 20:
            out_st[str(h)] = {"mean": round(s.mean() * 100, 1), "win": round((s > 0).mean() * 100),
                              "bmean": round(allr.mean() * 100, 1), "bwin": round((allr > 0).mean() * 100)}
    return {"a": a, "b": b, "name": f"{a}/{b}", "meaning": RATIO_MEANING.get((a, b), f"오르면 {a}가 {b}보다 강하다는 뜻"),
            "chg": chg, "pct5y": pct, "above": above, "state": state, "hist": out_st}


def market_summary(m: pd.DataFrame, frames: dict, groups: list[dict], comb: dict) -> list[str]:
    """맨 위에 보여 줄 시장 요약 몇 줄."""
    out = []
    fg, vix, c = m.fg.iloc[-1], m.vix.iloc[-1], m.sbc.iloc[-1]
    if m.fear.iloc[-1]:
        out.append(f"심리: 공포 구간 (공포탐욕 {fg:.0f}, VIX {vix:.1f}). 과거엔 이런 때 1년 뒤 성과가 평소보다 좋았지만, 그 전에 더 빠지는 경우도 흔했다.")
    elif m.greed.iloc[-1]:
        out.append(f"심리: 과열 구간 (공포탐욕 {fg:.0f}, SPY RSI {m.spy_rsi.iloc[-1]:.0f}). 과거엔 이후 3개월 수익이 평소보다 낮았다.")
    else:
        out.append(f"심리: 보통 (공포탐욕 {fg:.0f}, VIX {vix:.1f}).")
    if m.cpi_yoy.notna().iloc[-1]:
        out.append(f"물가·금리: 10년 금리 6개월 {m.y10_chg6.iloc[-1]:+.2f}%p, 물가 1년 {m.cpi_yoy.iloc[-1]:.1f}% (6개월 전 {m.cpi_yoy6.iloc[-1]:.1f}%) → 점수 {int(m.macro.iloc[-1]):+d}.")
    tr = [f"{t} {'위' if frames[t].base.iloc[-1] > frames[t].ma200.iloc[-1] else '아래'}" for t in ("SPY", "QQQ") if t in frames]
    out.append("추세: 200일선 " + ", ".join(tr) + ".")
    out.append(f"채권: 주식·채권 60일 상관 {c:+.2f} → " + ("TLT가 주식 하락을 막아 줄 가능성 높음." if c < -0.3 else "TLT 방어 기대 낮음, 방어는 현금 쪽." if c > 0 else "방어 효과 애매."))
    rows = comb["rows"]
    out.append("판정: " + " · ".join(f"{r['id'] if r['id'] != 'CASH' else '대기자금'} {r['verdict']}" for r in rows) + ".")
    return out


def build_all(ctx, ta_today: dict | None) -> tuple[dict, dict, pd.DataFrame]:
    """페이지에 넣을 판단 묶음 전체."""
    global REPORT
    m = market_frame(ctx)
    frames = {t: product_frame(ctx, t, m) for t in PRODUCTS if ctx.has(t) and ctx.has(BASE.get(t, t))}
    REPORT = signal_report(ctx, frames)
    groups = group_scores(ctx, frames, m, ta_today)
    an = analogs(frames)
    comb = combine(groups, frames, m, an, ta_today)
    view = [{**{k: v for k, v in g.items() if k != "hist"}, "tilt": {t: int(s.iloc[-1]) for t, s in g["hist"].items()}} for g in groups]
    tier = ctx.rules.get("tiers", [{"drawdown": 0.10}])[0]["drawdown"] if ctx.rules else 0.10
    return {"groups": view, "combine": comb, "signals": REPORT, "walk": walkforward_report(frames),
            "vhist": (vh := verdict_history(frames, m, tier)),
            "dca": dca_backtest(frames, vh, ctx.level("DFF") if ctx.has("DFF") else (ctx.level("DGS2") if ctx.has("DGS2") else None)),
            "summary": market_summary(m, frames, groups, comb)}, frames, m


# ---------- 판정 기록: 과거 매일 같은 규칙을 적용했다면 어떤 판정이었나
TONE_CODE = {"buy": "g", "hold": "n", "caution": "y"}


def verdict_history(frames: dict, m: pd.DataFrame, tier: float = 0.10, start: str = "2003-01-01") -> dict:
    """상품별 일별 판정 색(g 초록 / n 회색 / y 노랑 / - 자료 없음)과 그 기록의 성적.
    오늘의 판단과 같은 규칙. 단 기술적 분석 꼬리표는 빼고, 그날까지의 자료만 쓴다."""
    idx = m.index[m.index >= start]
    mm = m.reindex(idx)
    fear, greed = mm.fear.fillna(False), mm.greed.fillna(False)
    mac = mm.macro.fillna(0).astype(int)
    out = {"dates": [d.strftime("%Y-%m-%d") for d in idx], "prod": {}}
    for t in PRODUCTS:
        if t not in frames:
            continue
        f = frames[t].reindex(idx)
        if t in ("SPY", "QQQ", "SCHD"):
            deep = (f.dist200 < -0.10) if t == "QQQ" else pd.Series(False, index=idx)
            sc = ((fear & ~deep).astype(int) + mac - greed.astype(int)).clip(-2, 2)
            code = np.where(sc >= 1, "g", np.where(sc <= -1, "y", "n"))
        elif t == "TLT":
            sc = None
            code = np.where(mm.sbc < -0.3, "g", np.where(mm.sbc > 0, "y", "n"))
        else:
            sc = None
            code = np.where(f.dd <= -tier, "g", np.where(greed, "y", "n"))
        code = pd.Series(code, index=idx).where(f.close.notna(), "-")
        valid = code != "-"
        c = f.close
        st = {}
        for k in ("g", "n", "y"):
            s = stats(frames[t].close, (code == k).reindex(frames[t].index).fillna(False))
            st[k] = {"share": round(float((code[valid] == k).mean() * 100)), "s": s}
        v = code[valid]
        runs = (v != v.shift()).cumsum()
        rl = v.groupby(runs).size()
        years = max((v.index[-1] - v.index[0]).days / 365.25, 0.1)
        # 적립식 비교: 매달 말 1씩 넣는다. 기본은 매달 1 전부 매수, 판정을 따르면 초록 1.5 · 회색 1 · 노랑 0.5 (남은 돈은 현금으로 들고 있다가 초록에 씀)
        dca = None
        if t != "TLT":
            me = c[valid].resample("ME").last().dropna()
            cm = code[valid].resample("ME").last().reindex(me.index)
            u_base = u_rule = cash = 0.0
            for d, p in me.items():
                u_base += 1 / p
                cash += 1
                spend = min(cash, {"g": 1.5, "n": 1.0, "y": 0.5}.get(cm[d], 1.0))
                u_rule += spend / p
                cash -= spend
            n = len(me)
            last = me.iloc[-1]
            dca = {"months": n, "base": round(u_base * last / n, 2), "rule": round((u_rule * last + cash) / n, 2),
                   "cash": round(cash / n * 100, 1), "from": me.index[0].strftime("%Y-%m")}
        out["prod"][t] = {"code": "".join(code.values), "stats": st, "changes": round(float((v != v.shift()).sum() - 1) / years, 1),
                          "run_med": int(rl.median()), "run_mean": int(round(rl.mean())), "dca": dca,
                          "score": [None if pd.isna(x) else int(x) for x in sc] if sc is not None else None}
    return out


# ---------- 판정을 따른 적립식 검증 (매달 말 실행, 남는 현금은 단기금리 이자)
STRATS = [
    ("A", "단순 적립", "매달 1씩 그냥 매수"),
    ("B", "금액 조절", "초록 1.5 · 회색 1 · 노랑 0.5 (남은 돈은 현금, 다음에 씀)"),
    ("C", "노랑이면 쉬기", "노랑 달엔 안 사고 현금으로, 노랑이 아닌 달에 모아 둔 돈까지 매수"),
    ("D0", "적립 + 여윳돈 바로 투자", "매달 1.5씩 그냥 매수 (D와 같은 돈)"),
    ("D", "적립 + 여윳돈은 초록에만", "매달 1은 그냥 매수, 0.5는 모아 두었다가 초록 달에 한꺼번에 매수"),
]


def _irr(flows: list[float]) -> float:
    """월 현금흐름(넣은 돈은 −, 마지막 평가액은 +)의 연 수익률."""
    lo, hi = -0.2, 0.2  # 월 수익률 범위
    f = lambda r: sum(c / (1 + r) ** i for i, c in enumerate(flows))
    if f(lo) * f(hi) > 0:
        return float("nan")
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(lo) * f(mid) > 0 else (lo, mid)
    return ((1 + (lo + hi) / 2) ** 12 - 1) * 100


def _sim(px: pd.Series, code: pd.Series, rate: pd.Series, key: str, irr: bool = True) -> tuple[float, float, float]:
    """한 전략: (넣은 돈 대비 배수, 연 수익률 %, 끝에 남은 현금 비율 %)."""
    units = cash = paid = 0.0
    flows = []
    for d, p in px.items():
        cash *= 1 + rate.get(d, 0.0) / 100 / 12
        c = code.get(d, "n")
        add = 1.5 if key in ("D0", "D") else 1.0
        paid += add
        flows.append(-add)
        cash += add
        if key == "A" or key == "D0":
            spend = cash
        elif key == "B":
            spend = min(cash, {"g": 1.5, "n": 1.0, "y": 0.5}.get(c, 1.0))
        elif key == "C":
            spend = 0.0 if c == "y" else cash
        else:  # D
            spend = cash if c == "g" else min(cash, 1.0)
        units += spend / p
        cash -= spend
    val = units * px.iloc[-1] + cash
    flows[-1] += val
    return val / paid, (_irr(flows) if irr else float("nan")), cash / val * 100 if val else 0.0


def dca_backtest(frames: dict, vh: dict, cash_rate: pd.Series | None, win_years: int = 5) -> dict:
    """전체 기간 결과 + 5년씩 끊은 구간(매달 시작)에서 단순 적립을 이긴 비율."""
    dates = pd.DatetimeIndex(vh["dates"])
    out = {"strats": [{"id": k, "name": n, "how": h} for k, n, h in STRATS], "prod": {},
           "rate": "기준금리" if cash_rate is not None else "없음(0%)"}
    for t in ("SPY", "QQQ", "SCHD", "SSO", "QLD"):
        if t not in vh["prod"] or t not in frames:
            continue
        code = pd.Series(list(vh["prod"][t]["code"]), index=dates)
        code = code[code != "-"]
        px = frames[t].close.reindex(code.index).resample("ME").last().dropna()
        cm = code.resample("ME").last().reindex(px.index)
        rate = (cash_rate.resample("ME").mean().reindex(px.index).ffill().fillna(0) if cash_rate is not None
                else pd.Series(0.0, index=px.index))
        full = {k: _sim(px, cm, rate, k) for k, _, _ in STRATS}
        n = win_years * 12
        wins = {"B": 0, "C": 0, "D": 0}
        tot = 0
        for s0 in range(0, len(px) - n + 1, 1):
            sl = px.iloc[s0:s0 + n]
            r = {k: _sim(sl, cm, rate, k, irr=False)[0] for k in ("A", "B", "C", "D0", "D")}
            tot += 1
            wins["B"] += r["B"] > r["A"]
            wins["C"] += r["C"] > r["A"]
            wins["D"] += r["D"] > r["D0"]
        out["prod"][t] = {"from": px.index[0].strftime("%Y-%m"), "months": len(px),
                          "full": {k: {"mult": round(v[0], 2), "irr": round(v[1], 1), "cash": round(v[2], 1)} for k, v in full.items()},
                          "win": {k: round(v / tot * 100) if tot else None for k, v in wins.items()}, "windows": tot}
    return out
