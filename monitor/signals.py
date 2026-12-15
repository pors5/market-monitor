"""신호 통계와 판정.

1) 신호: RSI·이평·볼린저·하락폭·공포탐욕·VIX 같은 조건이 켜졌던 날 뒤에 실제로 어땠는지
   (1·3·12개월 평균, 오른 비율, 독립 사례 수, 그동안 가장 많이 빠진 폭)
2) 판정(2026-12 새 설계): '무엇을 들고 있을까'. 2배는 200일선 ±2% 띠, 1배는 띠 + 방어 구간(월말 10개월선 아래 +
   실업률 상승 신호), TLT는 주식·채권 상관, 대기자금은 SPY 띠. 근거는 긴 자료(1987~)에서 이긴 규칙만 (docs/redesign.md).
   지표 묶음 점수(공포·추세·물가금리·상대강도·기술적 분석)는 참고로만 보여 준다.
   판정 상태는 두 가지로 계산한다: '_next'(그날 종가로 정해져 다음 거래일부터 적용 = 화면·알림·판정 기록)와
   그냥 이름(그날 적용 중인 상태 = 전날 종가로 정한 것, 과거 검증에서 그날 수익을 고를 때).
3) 과거 비슷한 날: 오늘과 추세·RSI·공포·하락폭 상태가 같았던 날들의 이후 수익률
통계는 실행할 때마다 다시 계산한다. 규칙의 기준은 과거 자료를 보고 골랐으므로 같은 기간으로 잰 성적은 실제보다 좋게 나올 수 있다.
투자 권유가 아니라 정해 둔 규칙과 과거 자료의 요약이다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, USMemorialDay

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
def fg_name(v) -> str:
    """CNN 공포탐욕 구간 이름: 0–24 극단적 공포, 25–44 공포, 45–55 중립, 56–75 탐욕, 76–100 극단적 탐욕."""
    if v is None or v != v:
        return "자료 없음"
    return "극단적 공포" if v < 25 else "공포" if v < 45 else "중립" if v < 56 else "탐욕" if v < 76 else "극단적 탐욕"


def mood_name(fg, vix, fear: bool, greed: bool) -> str:
    """심리 한 단어. 판정 메모의 '극단적 공포'(공포탐욕 25 미만 또는 VIX 30 초과)와 '과열'(공포탐욕 75 초과 + RSI 70 이상)이
    먼저이고, 아니면 CNN 구간 이름을 그대로 쓴다 (예: 공포탐욕 29 → '공포')."""
    if fear:
        return "극단적 공포" if fg == fg and fg is not None and fg < 25 else "공포 (VIX 30 초과)"
    if greed:
        return "과열"
    return fg_name(fg) if fg is not None and fg == fg else "자료 없음"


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


def stats(c: pd.Series, mask: pd.Series, avail: pd.Series | None = None) -> dict | None:
    """avail: 신호 재료가 있는 날 (예: 공포탐욕 2011~). 주면 '평소'도 그 기간 안에서 잰다 (다른 기간과 비교하지 않게)."""
    c = c.dropna()
    mask = mask.reindex(c.index).fillna(False).astype(bool)
    av = avail.reindex(c.index).fillna(False).astype(bool) if avail is not None else None
    ep = episodes(mask)
    if mask.sum() < 5:
        return None
    out = {"days": int(mask.sum()), "eps": int(ep.sum())}
    for h in H:
        f = fwd(c, h)
        base, sig, first = (f[av] if av is not None else f).dropna(), f[mask].dropna(), f[ep].dropna()
        if len(sig) < 5:
            out[str(h)] = None
            continue
        out[str(h)] = {"mean": round(sig.mean() * 100, 1), "win": round((sig > 0).mean() * 100),
                       "bmean": round(base.mean() * 100, 1), "bwin": round((base > 0).mean() * 100),
                       "fwin": round((first > 0).mean() * 100) if len(first) else None, "fn": int(len(first))}
    w = worst(c, 63)[mask].dropna()
    out["worst"] = {"med": round(w.median() * 100, 1), "p10": round(w.quantile(0.1) * 100, 1)} if len(w) else None
    return out


# ---------- 판정 상태: _raw = 그날 종가로 정한 상태(다음 거래일부터 적용, 화면·알림) / _state = 그날 적용 중인 상태(과거 검증)
class _MonthEndHolidays(AbstractHolidayCalendar):
    # 달의 마지막 평일이 미국 휴장일일 수 있는 휴일만 (예: 2027-05-31 메모리얼 데이, 2024-03-29 성금요일). 다른 휴일은 달 끝에 오지 않는다
    rules = [GoodFriday, USMemorialDay]


def bdays_left_in_month(d) -> int:
    """d 다음 날부터 이번 달 끝까지 남은 거래일 수. 0이면 d가 이번 달 마지막 거래일(월말 값 확정)."""
    end = d + pd.offsets.MonthEnd(0)
    days = pd.bdate_range(d + pd.Timedelta(days=1), end)
    return len(days.difference(_MonthEndHolidays().holidays(d, end)))


def month_done(d) -> bool:
    return bdays_left_in_month(d) == 0


def band_raw(px: pd.Series, n: int = 200, band: float = 0.02) -> pd.Series:
    """200일선보다 2% 넘게 위로 가면 '상승 국면', 2% 넘게 아래로 가면 '하락 국면'. 그 사이에선 앞 상태 유지(자주 안 바뀜).
    그날 종가로 정한 상태 = 다음 거래일부터 적용."""
    ma = px.rolling(n).mean()
    st = pd.Series(np.nan, index=px.index)
    st[px > ma * (1 + band)] = 1.0
    st[px < ma * (1 - band)] = 0.0
    return st.ffill().fillna(0).astype(bool)


def band_state(px: pd.Series, n: int = 200, band: float = 0.02) -> pd.Series:
    """그날 적용 중인 국면 (전날 종가로 정한 것). 과거 검증은 이것으로 그날 수익을 고른다."""
    return band_raw(px, n, band).astype(float).shift(1).fillna(0.0).astype(bool)


def m10_raw(px: pd.Series) -> pd.Series:
    """그날 종가까지 끝난 마지막 달의 '월말 종가 > 10개월 평균'. 달의 마지막 거래일 종가로 정하고 다음 거래일부터 적용
    (월말이 주말·휴장일이어도 그 달 마지막 거래일 기준). 10개월이 안 찬 초기는 위(방어 아님)로 본다."""
    me = px.resample("ME").last()
    ma = me.rolling(10).mean()
    sig = (me > ma).astype(float).where(ma.notna())
    last = px.index.to_series().resample("ME").last()      # 각 달의 마지막 거래일
    ok = last.notna() & me.notna()
    sig = pd.Series(sig[ok].values, index=pd.DatetimeIndex(last[ok].values))
    if len(sig) and not month_done(px.index[-1]):
        sig = sig.iloc[:-1]                                # 이번 달은 아직 안 끝남
    return sig.reindex(px.index).ffill().fillna(1.0).astype(bool)


def m10_state(px: pd.Series) -> pd.Series:
    """그날 적용 중인 10개월선 상태 (지난달 마지막 거래일 종가로 정한 것)."""
    return m10_raw(px).astype(float).shift(1).fillna(1.0).astype(bool)


def _after_close(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """각 날짜 종가 뒤 '다음 거래일에 적용될 값'을 찾을 기준일: 그날이 달의 마지막 거래일이면 그달 말일(월말 판정), 아니면 그날."""
    if not len(idx):
        return idx
    per = idx.to_period("M")
    last = np.r_[np.asarray(per[1:] != per[:-1]), [month_done(idx[-1])]]
    return pd.DatetimeIndex(np.where(last, (idx + pd.offsets.MonthEnd(0)).values, idx.values))


def sahm_series(ctx) -> pd.Series:
    """실업률 상승 신호(삼의 법칙) 월별 값(자료 달 기준): 실업률 3개월 평균 − 지난 12개월 동안의 3개월 평균 최저.
    0.5%p 이상이면 켜짐. 빠진 달(2025-10)은 앞뒤로 메운다."""
    u3 = monthly(ctx.level("UNRATE")).rolling(3).mean()
    return (u3 - u3.shift(1).rolling(12).min()).dropna()


def sahm_in_effect(s: pd.Series) -> pd.Series:
    """판정에 쓰는 실업률 신호: M월 자료는 M+1월 초에 발표되고, 방어 구간은 월말에만 바뀌므로 M+1월 말부터 반영
    (index = 반영 시작일). 그래서 새 발표가 판정을 바꾸는 건 그달 말 종가부터다."""
    return s.set_axis(s.index + pd.offsets.MonthEnd(2))


def chg_6m(s: pd.Series, idx) -> pd.Series:
    """각 날짜의 값 − 달력으로 6개월 전 값(그날 또는 그 전 마지막 값). 판정 표·카드·요약이 같은 식을 쓴다."""
    s = s.dropna().sort_index()
    now = s.reindex(idx, method="ffill").values
    past = s.reindex(idx - pd.DateOffset(months=6), method="ffill").values
    return pd.Series(now - past, index=idx)


def macro_frame(ctx, idx) -> pd.DataFrame:
    """물가·금리 점수 재료 (판정 표·경기 카드·요약이 같은 값을 쓰도록 한 곳에서 계산).
    - 물가: CPI는 다음 달 중순에 발표되므로 과거 날짜에는 그때부터 안다고 본다. 마지막 날(화면)은 이미 발표된 가장 최근 달.
      빠진 달(2025-10)은 앞뒤로 메운다
    - 10년 금리 변화: 달력으로 6개월 전과 비교 (검증의 '월말 6개월 변화'와 같은 뜻)"""
    out = pd.DataFrame(index=idx)
    if ctx.has("CPIAUCSL"):
        c = monthly(ctx.level("CPIAUCSL"))
        yoy = (c / c.shift(12) - 1) * 100
        lag = lambda x: x.set_axis(x.index + pd.DateOffset(months=1, days=14)).reindex(idx, method="ffill")
        out["cpi_yoy"], out["cpi_yoy6"] = lag(yoy), lag(yoy.shift(6))
        out["cpi_month"] = lag(pd.Series(c.index, index=c.index))
        if len(idx) and len(yoy.dropna()) > 6:
            out.loc[idx[-1], ["cpi_yoy", "cpi_yoy6"]] = [yoy.iloc[-1], yoy.iloc[-7]]
            out.loc[idx[-1], "cpi_month"] = c.index[-1]
    else:
        out["cpi_yoy"] = out["cpi_yoy6"] = np.nan
    out["infl_bad"] = (out.cpi_yoy > 4) | (out.cpi_yoy > out.cpi_yoy6)
    if ctx.has("DGS10"):
        y = ctx.level("DGS10")
        out["y10"], out["y10_chg6"] = y.reindex(idx, method="ffill"), chg_6m(y, idx)
    else:
        out["y10"] = out["y10_chg6"] = np.nan
    out["rate_fall"] = out.y10_chg6 < -0.5
    out["macro"] = out.rate_fall.astype(int) - out.infl_bad.astype(int)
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
    # 물가·금리 점수 (참고): 경기 카드와 같은 계산
    for k, v in macro_frame(ctx, idx).items():
        m[k] = v
    # 실업률 상승 신호(삼의 법칙). sahm = 그날 적용 중인 값(과거 검증), sahm_next = 그날 종가 뒤 다음 거래일에 적용될 값(화면·알림)
    if ctx.has("UNRATE"):
        s = sahm_series(ctx)
        av = sahm_in_effect(s)
        nxt = pd.Series(av.reindex(_after_close(idx), method="ffill").values, index=idx)
        m["sahm_next"] = nxt
        # 적용 중인 값 = 전 거래일 종가 뒤 정해진 값. 말일이 거래일인 달도 새 값은 다음 거래일부터 (10개월선과 같은 날 바뀜)
        cur = nxt.shift(1)
        if len(idx):
            cur.iloc[0] = av.reindex(idx[:1], method="ffill").iloc[0]
        m["sahm"] = cur
        m.attrs["sahm_latest"] = (float(s.iloc[-1]), s.index[-1]) if len(s) else None   # 가장 최근 발표 (아직 판정 반영 전일 수 있음)
    else:
        m["sahm"] = m["sahm_next"] = np.nan
    m["sahm_on"] = m.sahm >= 0.5
    # 참고용: 장단기 금리차(10년 − 3개월), 회사채 신용 스프레드(BAA − 10년)
    m["term"] = ((ctx.level("DGS10") - ctx.level("DGS3MO")).dropna().reindex(idx, method="ffill")
                 if ctx.has("DGS10") and ctx.has("DGS3MO") else np.nan)
    if ctx.has("BAA10Y"):
        m["credit"], m["credit_chg6"] = ctx.level("BAA10Y").reindex(idx, method="ffill"), chg_6m(ctx.level("BAA10Y"), idx)
    else:
        m["credit"] = m["credit_chg6"] = np.nan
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
    f["up"] = band_state(b)       # 상승 국면 (2배 보유 조건) — 그날 적용 중 (과거 검증)
    f["m10"] = m10_state(b)       # 월말 10개월선 위 — 그날 적용 중
    f["up_next"] = band_raw(b)    # 그날 종가로 정해져 다음 거래일부터 적용 (화면·알림·판정 기록)
    f["m10_next"] = m10_raw(b)
    f = f.join(m, how="left")
    f["defense"] = (~f.m10) & f.sahm_on.fillna(False).astype(bool)  # 월말 10개월선 아래 + 실업률 상승 신호
    f["defense_next"] = (~f.m10_next) & (f.sahm_next >= 0.5)
    return f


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


FG_SIGNALS = {"fg25", "fg15", "fg75", "fear_down", "hot"}  # 공포탐욕(2011~)이 들어간 신호: '평소'도 2011년 이후로 잰다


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
            st = stats(f.close, mask, f.fg.notna() if sid in FG_SIGNALS else None)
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
    state = ("공포 구간" if fear.iloc[-1] else "과열 구간" if greed.iloc[-1] else mood_name(fg_now, vix_now, False, False))
    groups.append({"id": "fear", "name": "공포·과열", "strength": "강함",
                   "what": "공포탐욕지수와 VIX로 시장 심리가 한쪽으로 쏠렸는지 본다. 과거엔 공포가 클 때 산 쪽이 이후 수익이 좋았고, 과열 때는 단기 수익이 평소보다 낮았다.",
                   "now": f"공포탐욕 {fg_now:.0f} · VIX {vix_now:.1f} → {state}" if fg_now == fg_now else f"VIX {vix_now:.1f} → {state}",
                   "hist": g, "why": {
                       "SPY": "공포 구간: " + _sig(REPORT, "SPY", "fg25") if fear.iloc[-1] else "공포·과열 아님",
                       "SCHD": "공포 구간: " + _sig(REPORT, "SCHD", "fg25") if fear.iloc[-1] else "공포·과열 아님",
                       "QQQ": ("공포 구간이지만 QQQ가 200일선보다 10% 넘게 아래 → 과거 이런 깊은 하락 추세에선 성과가 나빠 점수 안 줌" if fear.iloc[-1] and g["QQQ"].iloc[-1] == 0
                               else "공포 구간: " + _sig(REPORT, "QQQ", "fg25") if fear.iloc[-1] else "공포·과열 아님"),
                       "SSO": ("과열 구간" if greed.iloc[-1] else "상승 추세 속 공포 = 눌림" if g["SSO"].iloc[-1] > 0
                               else "공포 구간이지만 SPY가 200일선 아래 (2배는 띠 규칙대로)" if fear.iloc[-1] else "공포·과열 아님"),
                       "QLD": ("과열 구간" if greed.iloc[-1] else "상승 추세 속 공포 = 눌림" if g["QLD"].iloc[-1] > 0
                               else "공포 구간이지만 QQQ가 200일선 아래 (2배는 띠 규칙대로)" if fear.iloc[-1] else "공포·과열 아님"),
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
                   "what": "최근 60일 SPY와 TLT가 반대로 움직였는지(상관 마이너스) 본다. 과거(2002~) 상관이 −0.3보다 낮을 때 주식이 3개월에 5% 넘게 빠지면 TLT가 대부분(약 80%) 올라 방어해 줬고, 그 외엔 절반도 안 됐다(약 40%).",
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
        rel_note = " (과거엔 이 흐름 뒤에도 QQQ 우위가 더 커지지 않았음)"
        groups.append({"id": "rel", "name": "상대강도 (QQQ/SPY)", "strength": "근거 없음",
                       "what": "QQQ가 SPY보다 강한 흐름(비율이 200일선 위 + 6개월 상승)인지 보여 주기만 한다. 과거 이 흐름 뒤 3개월 QQQ 우위는 다른 때보다 크지 않았다(나스닥100/S&P500 1986~: +1.6%p vs +1.8%p, ETF 1999~: +0.5%p vs +1.5%p). 배당주(SCHD)는 오히려 오른 뒤 뒤처지는 경향이 있었다.",
                       "now": f"QQQ/SPY 6개월 {rnow * 100:+.1f}%, 200일선 {'위' if m.rel.iloc[-1] > m.rel.rolling(200).mean().iloc[-1] else '아래'}",
                       "hist": g, "why": {
                           "QQQ": "QQQ가 SPY보다 강한 흐름 유지 중" + rel_note if ru.iloc[-1] else "QQQ 우위 흐름 아님",
                           "QLD": "QQQ가 SPY보다 강한 흐름 유지 중" + rel_note if ru.iloc[-1] else "QQQ 우위 흐름 아님",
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
         "SSO": "SSO (S&P500 2배)", "QLD": "QLD (나스닥100 2배)", "CASH": "대기자금 (현금)", "GOLD": "금 (KRX 금현물)"}


# 긴 자료 검증 결과 (tools/redesign_study.py → docs/redesign.md). 화면 근거 문장에 쓴다.
EV = {
    "lev": "200일선 ±2% 띠로 2배/1배를 바꾸면 S&P500(1989~) 연 15.9% vs 1배 11.3%, 나스닥100(1987~) 20.1% vs 15.0%, 10년 구간 89~94%에서 1배를 이김 (단 최대 낙폭은 1배보다 큼)",
    "lev_bad": "하락 국면에 2배를 계속 들고 있으면 최대 낙폭이 S&P500 −88%, 나스닥100 −99%까지 갔음",
    "sleeve": "대기자금 20%를 상승 국면엔 2배·하락 국면엔 현금으로 두면 S&P500 연 12.2% (하락 단계 규칙 10.5%, 바로 투자 11.3%, 현금 보관 9.9%), 최대 낙폭 −49% (바로 투자 −55%)",
    "defense": "월말 10개월선 아래 + 실업률 상승 신호일 때만 현금으로 피하면 S&P500 연 12.5% vs 계속 보유 11.3%, 최대 낙폭 −34% vs −55% (나스닥100 15.9% vs 15.0%, −71% vs −83%)",
}


def hedge_dest(sbc: float) -> tuple[str, str]:
    """방어 구간에 피할 곳과 한 줄 설명. 규칙: 60일 주식·채권 상관이 0 미만이면 TLT, 아니면 현금
    (앱 안 검증표의 'TLT(상관 마이너스일 때) 또는 현금' 줄과 같음). TLT 색(−0.3 / 0 기준)과는 다른 질문이라 기준이 다르다."""
    if sbc != sbc:
        return "현금", "주식·채권 상관 자료 없음"
    if sbc < -0.3:
        return "TLT", "주식과 반대로 움직이는 중"
    if sbc < 0:
        return "TLT", "규칙상 TLT지만 상관이 약해(−0.3~0) 방어 효과는 애매"
    return "현금", "TLT가 주식과 같이 움직이는 중"


def tlt_evidence(ctx) -> dict | None:
    """주식(SPY)이 이후 3개월에 5% 넘게 빠졌던 날, 그동안 TLT가 오른 비율: 60일 상관 −0.3 미만인 날 vs 나머지.
    판정 근거 문장·채권 방어력 카드·규칙 탭이 같이 쓴다 (실행할 때마다 다시 계산)."""
    if not (ctx.has("SPY") and ctx.has("TLT")):
        return None
    s = ctx.level("SPY")
    rr = pd.concat([s.pct_change(), ctx.level("TLT").pct_change()], axis=1).reindex(s.index)
    sbc = rr.iloc[:, 0].rolling(60).corr(rr.iloc[:, 1])
    sf, tf = fwd(s, 63), fwd(ctx.level("TLT").reindex(s.index), 63)
    crash = (sf < -0.05) & tf.notna() & sbc.notna()
    out = {}
    for k, mk in (("lo", crash & (sbc < -0.3)), ("rest", crash & (sbc >= -0.3))):
        out[k] = {"win": round(float((tf[mk] > 0).mean() * 100)) if mk.any() else None,
                  "eps": int(episodes(mk).sum()), "days": int(mk.sum())}
    if out["lo"]["win"] is None or out["rest"]["win"] is None:
        return None
    out["from"], out["to"] = int(sbc.dropna().index[0].year), int(s.index[-1].year)
    return out


def tlt_ev_text(ev: dict | None) -> str:
    if not ev:
        return "TLT 방어력 근거: 자료 부족"
    lo, rest = ev["lo"], ev["rest"]
    return (f"주식(SPY)이 3개월에 5% 넘게 빠졌을 때 TLT가 오른 비율: 60일 상관 −0.3 미만이면 {lo['win']}% (독립 사례 {lo['eps']}번), "
            f"그 외엔 {rest['win']}% ({rest['eps']}번) · {ev['from']}~{ev['to']}")


def verdict_codes(f: pd.DataFrame, m: pd.DataFrame, t: str, ref_up: pd.Series | None = None, nxt: bool = False) -> pd.Series:
    """하루하루의 판정 색. g 초록(들고 있기 좋은 구간) / n 회색(보유하되 주의) / y 노랑(줄이거나 바꾸는 구간).
    nxt=True: 그날 종가로 정해져 다음 거래일부터 적용되는 판정 (화면·알림·판정 기록).
    nxt=False: 그날 적용 중이던 판정 (전날 종가로 정한 것). TLT는 그날 종가까지의 상관을 그대로 쓴다."""
    if t in ("SSO", "QLD"):
        code = np.where(f.up_next if nxt else f.up, "g", "y")
    elif t == "TLT":
        sbc = m.sbc.reindex(f.index)
        code = np.where(sbc < -0.3, "g", np.where(sbc > 0, "y", "n"))
    elif t == "CASH":
        code = np.where(ref_up, "g", "y")
    elif t == "GOLD":
        up = f.up_next if nxt else f.up
        code = np.where(f.prem >= GOLD_PREM_HIGH, "y", np.where(up, "g", "n"))
    else:
        dfn, up = (f.defense_next, f.up_next) if nxt else (f.defense, f.up)
        code = np.where(dfn, "y", np.where(up, "g", "n"))
    return pd.Series(code, index=f.index).where(f.close.notna(), "-")


V_LABEL = {
    "eq": {"g": ("보유 (상승 국면)", "buy"), "n": ("보유하되 주의 (하락 국면)", "hold"), "y": ("방어 구간", "caution")},
    "lev": {"g": ("2배 보유 구간", "buy"), "y": ("2배 쉬는 구간", "caution")},
    "tlt": {"g": ("방어처로 적합", "buy"), "n": ("방어 효과 애매", "hold"), "y": ("방어처로 부적합", "caution")},
    "cash": {"g": ("2배(SSO)로 운용하는 구간", "buy"), "y": ("현금으로 보관하는 구간", "caution")},
    "gold": {"g": ("보유 (상승 국면)", "buy"), "n": ("보유하되 주의 (하락 국면)", "hold"), "y": ("새로 사기엔 비쌈 (괴리율 5% 이상)", "caution")},
}
GOLD_PREM_HIGH = 5.0  # KRX 괴리율(%) 이 이상이면 노랑: 과거 이후 3개월 국제 금보다 평균 8%p 넘게 덜 벌었음 (docs/gold.md 6절)


def gold_frame(ctx, m: pd.DataFrame) -> pd.DataFrame | None:
    """금 줄: 국제 금(GC=F, 달러) 200일선 ±2% 띠 국면 + KRX 괴리율. 다른 상품처럼 달러 가격으로 국면을 잰다.
    prem 은 미국 날짜 D 에 그날까지 나온 마지막 KRX 괴리율(KRX 는 한국 시간 15:30 마감이라 같은 날짜가 먼저 끝남)."""
    from .indicators import gold_premium
    if not (ctx.has("GOLD") and ctx.has("KRX_GOLD") and ctx.has("USDKRW")):
        return None
    f = product_frame(ctx, "GOLD", m)
    pr = gold_premium(ctx).round(1)
    f["prem"] = pr.reindex(f.index.union(pr.index)).ffill(limit=5).reindex(f.index)
    return f


def _flip_note(f: pd.DataFrame, col: str) -> str:
    """마지막 종가로 상태가 바뀌었으면 '(11/20 종가로 바뀜, 다음 거래일부터)'."""
    if bool(f[col + "_next"].iloc[-1]) == bool(f[col].iloc[-1]):
        return ""
    return f" ({f.index[-1]:%m/%d} 종가로 바뀜, 다음 거래일부터)"


def _flip_short(f: pd.DataFrame, *cols: str) -> str:
    """카드 한 줄 요약용: 마지막 종가로 바뀐 게 있으면 ' · 11/30 종가로 바뀜'."""
    return f" · {f.index[-1]:%m/%d} 종가로 바뀜" if any(bool(f[c + "_next"].iloc[-1]) != bool(f[c].iloc[-1]) for c in cols) else ""


def _brief(t: str, code: str, f: pd.DataFrame, dist: float, sbc: float) -> str:
    """판정 카드 맨 위 한 줄 (자세한 근거는 접어 둠)."""
    if t == "TLT":
        return f"주식·채권 상관 {sbc:+.2f} (−0.3 아래면 초록, 0 위면 노랑)"
    reg = f"200일선 {dist * 100:+.1f}% · {'상승' if f.up_next.iloc[-1] else '하락'} 국면"
    if t in ("SSO", "QLD"):
        return f"{BASE.get(t, t)} {reg}" + _flip_short(f, "up")
    tail = " · 방어 조건 둘 다 켜짐" if code == "y" else (" · 방어 조건은 아님" if code == "n" else "")
    return reg + tail + _flip_short(f, "up", "m10")


def _gold_row(f: pd.DataFrame) -> dict:
    """오늘의 판단 금 줄. 괴리율은 가장 최근 KRX 종가 기준(카드와 같은 값)."""
    gs = GOLD_CTX["stats"]
    pv = gs["pv"]
    up = bool(f.up_next.iloc[-1])
    code = "y" if pv >= GOLD_PREM_HIGH else ("g" if up else "n")
    verdict, tone = V_LABEL["gold"][code]
    dist = f.base.iloc[-1] / f.ma200.iloc[-1] - 1
    why = [f"국제 금 200일선 대비 {dist * 100:+.1f}% → " + ("상승 국면" if up else "하락 국면") + _flip_note(f, "up"),
           f"KRX 괴리율 {pv:+.1f}% (국제 시세보다 비싼 정도, 평소 {gs['lo']:+.1f}~{gs['hi']:+.1f}%) → "
           + (f"5% 이상: 과거 이럴 때 산 KRX 금은 이후 3개월 국제 금보다 평균 {abs(gs['gap'] or 0):.1f}%p 덜 벌었음. 새로 사기는 기다리고, 팔 생각이면 유리한 때"
              if code == "y" else "2% 이상: 평소보다 비쌈. 새로 살 때 주의" if pv >= 2 else "평소 수준")]
    if code != "y":
        why.append("상승 국면 → 계속 보유" if up else
                   "하락 국면이지만 금에 추세 규칙(하락 때 현금)을 쓰면 계속 보유보다 나빴음 (1975년 이후 검증, 규칙·근거 탭) → 회색은 흐름 표시")
    tags = [f"괴리율 {pv:+.1f}%"] if 2 <= pv < GOLD_PREM_HIGH else []
    notes = []
    ev = GOLD_CTX.get("crash")
    if ev:
        notes.append(f"주식이 3개월에 5% 넘게 빠졌을 때 금이 오른 비율 {ev['gold']}% (TLT {ev.get('tlt', '-')}%, {ev['from']}~)")
    notes.append("세금: KRX 금현물 매매차익 비과세 · 실물로 찾으면 부가세 10%")
    brief = f"국제 금 200일선 {dist * 100:+.1f}% · {'상승' if up else '하락'} 국면 · 괴리율 {pv:+.1f}%" + _flip_short(f, "up")
    return {"id": "GOLD", "name": NAMES["GOLD"], "verdict": verdict, "tone": tone, "tags": tags, "why": why, "notes": notes,
            "brief": brief, "score": None, "tilt": {}, "total": None, "analog": None, "bt": []}


GOLD_CTX: dict = {}


def _sahm_pending(m: pd.DataFrame) -> str:
    """가장 최근 발표가 판정에 쓰는 값과 켜짐·꺼짐이 다르면 한 줄 (방어 구간은 월말에만 바뀌므로 그달 말부터 반영)."""
    lat = m.attrs.get("sahm_latest")
    cur = m.sahm_next.iloc[-1] if "sahm_next" in m else float("nan")
    if not lat or cur != cur or (lat[0] >= 0.5) == (cur >= 0.5):
        return ""
    v, mon = lat
    return (f"실업률 상승 신호 최신 발표({mon:%Y-%m}분) {v:+.2f}%p → {'켜짐' if v >= 0.5 else '꺼짐'}. "
            "방어 구간은 월말에만 바뀌므로 이번 달 말 종가부터 판정에 반영")


def combine(groups: list[dict], frames: dict, m: pd.DataFrame, an: dict, ta_today: dict | None = None,
            tev: dict | None = None) -> dict:
    """새 판정: '언제 살까'가 아니라 '무엇을 들고 있을까'. 근거는 긴 자료(1987~)에서 이긴 규칙만.
    - 2배(SSO·QLD): 기초지수 200일선 ±2% 띠 상승 국면이면 보유, 하락 국면이면 쉼
    - 1배(SPY·QQQ·SCHD): 상승 국면 보유 / 하락 국면 보유하되 주의 / 월말 10개월선 아래 + 실업률 상승 신호면 방어 구간
    - TLT: 주식·채권 상관으로 방어처 적합 여부
    - 대기자금: SPY 상승 국면이면 2배(SSO)로, 하락 국면이면 현금으로
    판정은 마지막 종가로 정한 것(다음 거래일부터 적용)이다. 공포탐욕·물가·금리 점수·기술적 분석·하락 단계 규칙은 참고로 보여 준다."""
    G = {g["id"]: g for g in groups}
    fear, greed = bool(m.fear.iloc[-1]), bool(m.greed.iloc[-1])
    sbc = float(m.sbc.iloc[-1])
    mac = int(np.nan_to_num(m.macro.iloc[-1]))
    pending = _sahm_pending(m)
    rows = []

    def ref_common(t):
        r = []
        mood = mood_name(m.fg.iloc[-1], m.vix.iloc[-1], fear, greed)
        r.append("심리: " + (mood + " (과거엔 이후 3개월 성과가 평소보다 좋았음)" if fear else "과열 (과거엔 이후 3개월이 평소보다 약했음)" if greed
                            else mood)
                 + f" · 물가·금리 점수 {mac:+d}")
        tv_, cv_, cchg = m.term.iloc[-1], m.credit.iloc[-1], m.credit_chg6.iloc[-1]
        r.append("경기: " + (f"장단기 금리차 {tv_:+.2f}%p" + (" (역전)" if tv_ < 0 else "") if tv_ == tv_ else "장단기 금리차 자료 없음")
                 + (f" · 신용 스프레드 {cv_:.2f}%p (6개월 {cchg:+.2f}%p)" if cv_ == cv_ else " · 신용 스프레드 자료 없음 (FRED_API_KEY 필요)"))
        for gid in ("ta", "rel"):
            g = G.get(gid)
            if g and g["why"].get(t, "-") not in ("-", "기술적 분석 없음"):
                r.append(f"{g['name']}: {g['why'][t]}")
        return r

    for t in PRODUCTS:
        if t not in frames:
            continue
        f = frames[t]
        b = BASE.get(t, t)
        code = verdict_codes(f, m, t, nxt=True).iloc[-1]
        dist = f.base.iloc[-1] / f.ma200.iloc[-1] - 1
        flip = _flip_note(f, "up")
        why, notes, tags = [], ref_common(t), []
        if t in ("SSO", "QLD"):
            verdict, tone = V_LABEL["lev"][code]
            why.append(f"{b}가 200일선 대비 {dist * 100:+.1f}% → " + ("상승 국면 (2% 넘게 위로 올라선 뒤 아직 2% 넘게 내려가지 않음)" if code == "g" else "하락 국면 (2% 넘게 내려간 뒤 아직 2% 넘게 회복하지 않음)") + flip)
            why.append(EV["lev"] if code == "g" else EV["lev_bad"] + ". 이 구간엔 1배로 바꾸거나 현금으로 쉬는 쪽이 나았음")
            notes.append("내 하락 단계 규칙: " + G["tier"]["why"][t] + " (과거 비교: " + EV["sleeve"] + ")")
            if f.vol.iloc[-1] > 0.35:
                tags.append(f"변동성 {f.vol.iloc[-1] * 100:.0f}%")
        elif t == "TLT":
            verdict, tone = V_LABEL["tlt"][code]
            why.append(f"60일 주식·채권 상관 {sbc:+.2f} → " + ("반대로 움직이는 중" if code == "g" else "같이 움직이는 중" if code == "y" else "관계 약함"))
            why.append(tlt_ev_text(tev))
            dfn = [x for x in ("SPY", "QQQ", "SCHD") if x in frames and frames[x].defense_next.iloc[-1]]
            if dfn:
                dest, note = hedge_dest(sbc)
                why.append(f"{', '.join(dfn)} 방어 구간 → 피할 곳: {dest} ({note}, 규칙: 상관 0 미만이면 TLT)")
        else:
            verdict, tone = V_LABEL["eq"][code]
            m10 = bool(f.m10_next.iloc[-1])
            sv = f.sahm_next.iloc[-1]
            why.append(f"200일선 대비 {dist * 100:+.1f}% → " + ("상승 국면" if f.up_next.iloc[-1] else "하락 국면") + flip
                       + f" · 월말 10개월선 {'위' if m10 else '아래'}" + _flip_note(f, "m10") + " · 실업률 상승 신호 "
                       + (f"{sv:+.2f}%p ({'켜짐' if sv >= 0.5 else '꺼짐'}, 0.5 이상이면 켜짐)" if sv == sv else "자료 없음"))
            if code == "y":
                dest, note = hedge_dest(sbc)
                why.append(EV["defense"] + f". 피할 곳: {dest} ({note})")
            elif code == "n":
                why.append("하락 국면이지만 방어 조건(월말 10개월선 아래 + 실업률 상승 신호)은 아님 → 계속 보유가 과거엔 나았음 (시장을 떠나 있는 비용이 컸음)")
            else:
                why.append("상승 국면 → 계속 보유")
            if pending:
                why.append(pending)
            if code == "y":   # 방어 구간만: 회색(하락 국면)은 실제 ETF에서 이후 3개월 최악 낙폭이 초록과 비슷했음 (판정 기록 표)
                tags.append("낙폭 위험 큼")
        rows.append({"id": t, "name": NAMES[t], "verdict": verdict, "tone": tone, "tags": tags, "why": why, "notes": notes,
                     "brief": _brief(t, code, f, dist, sbc),
                     "score": None, "tilt": {g["id"]: int(g["hist"][t].iloc[-1]) for g in groups if t in g["hist"]},
                     "total": None, "analog": an.get(t), "bt": []})
    if frames.get("GOLD") is not None:
        rows.insert(next((i + 1 for i, x in enumerate(rows) if x["id"] == "TLT"), len(rows)), _gold_row(frames["GOLD"]))
    if "SPY" in frames:
        f = frames["SPY"]
        code = "g" if f.up_next.iloc[-1] else "y"
        verdict, tone = V_LABEL["cash"][code]
        why = [("SPY 상승 국면 → 대기자금을 2배(SSO)로 운용" if code == "g" else "SPY 하락 국면 → 대기자금은 현금으로 보관 (기준금리 이자)") + _flip_note(f, "up"), EV["sleeve"]]
        notes = ["내 하락 단계 규칙: " + G["tier"]["why"]["CASH"], "QQQ 쪽으로 운용하고 싶으면 QLD 판정(QQQ 국면)을 보면 됨"]
        rows.append({"id": "CASH", "name": NAMES["CASH"], "verdict": verdict, "tone": tone, "tags": [], "why": why, "notes": notes,
                     "brief": f"SPY {'상승' if code == 'g' else '하락'} 국면 (200일선 {f.base.iloc[-1] / f.ma200.iloc[-1] * 100 - 100:+.1f}%)" + _flip_short(f, "up"),
                     "score": None, "tilt": {g["id"]: int(g["hist"]["CASH"].iloc[-1]) for g in groups}, "total": None, "analog": None, "bt": []})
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
    ("GOLD", "SPY"): "오르면 금이 주식보다 강함. 불안하거나 달러가 약할 때 오르는 편 (금은 국제 금, 달러 기준).",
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
    reg = []
    for t in ("SPY", "QQQ"):
        if t in frames:
            f = frames[t]
            reg.append(f"{t} {'상승' if f.up_next.iloc[-1] else '하락'} 국면 (200일선 {f.base.iloc[-1] / f.ma200.iloc[-1] * 100 - 100:+.1f}%)")
    out.append("추세: " + " · ".join(reg))
    sv = m.sahm_next.iloc[-1]
    if sv == sv:
        out.append(f"경기: 실업률 신호 {sv:+.2f} " + ("켜짐 → 월말에 10개월선 아래인 주식은 방어 구간" if sv >= 0.5 else "꺼짐 (0.5부터 켜짐)")
                   + (" · " + _sahm_pending(m) if _sahm_pending(m) else ""))
    dest, _ = hedge_dest(c)
    out.append(f"채권: 주식·채권 상관 {c:+.2f} → " + ("TLT가 주식 하락을 막아 줄 가능성 높음" if c < -0.3 else "TLT도 같이 빠지기 쉬움" if c > 0 else "TLT 방어 효과 애매")
               + f" · 방어 구간이 오면 피할 곳은 {dest}")
    mood = mood_name(fg, vix, bool(m.fear.iloc[-1]), bool(m.greed.iloc[-1]))
    out.append(f"심리: {mood} (" + ", ".join(x for x in (f"공포탐욕 {fg:.0f}" if fg == fg else "", f"VIX {vix:.1f}" if vix == vix else "") if x) + ")"
               + (" · 과거엔 이런 때 3개월 뒤가 평소보다 좋았음" if m.fear.iloc[-1] else " · 과거엔 이런 때 3개월 뒤가 평소보다 약했음" if m.greed.iloc[-1] else "")
               + " · 판정엔 안 씀")
    return out


def build_all(ctx, ta_today: dict | None) -> tuple[dict, dict, pd.DataFrame]:
    """페이지에 넣을 판단 묶음 전체."""
    global REPORT
    m = market_frame(ctx)
    frames = {t: product_frame(ctx, t, m) for t in PRODUCTS if ctx.has(t) and ctx.has(BASE.get(t, t))}
    REPORT = signal_report(ctx, frames)
    groups = group_scores(ctx, frames, m, ta_today)
    an = analogs(frames)
    tev = tlt_evidence(ctx)
    gf = gold_frame(ctx, m)
    if gf is not None:
        from .indicators import gold_crash_evidence, gold_stats
        GOLD_CTX.clear()
        GOLD_CTX.update(stats=gold_stats(ctx), crash=gold_crash_evidence(ctx))
    fx = {**frames, "GOLD": gf} if gf is not None else frames
    comb = combine(groups, fx, m, an, ta_today, tev)
    view = [{**{k: v for k, v in g.items() if k != "hist"}, "tilt": {t: int(s.iloc[-1]) for t, s in g["hist"].items()}} for g in groups]
    tier = ctx.rules.get("tiers", [{"drawdown": 0.10}])[0]["drawdown"] if ctx.rules else 0.10
    return {"groups": view, "combine": comb, "signals": REPORT, "walk": walkforward_report(frames), "tlt_ev": tev,
            "vhist": (vh := verdict_history(fx, m, tier)),
            "bt": verdict_backtest(ctx, frames, m, ctx.level("DFF") if ctx.has("DFF") else (ctx.level("DGS2") if ctx.has("DGS2") else None)),
            "summary": market_summary(m, frames, groups, comb)}, frames, m


# ---------- 판정 기록: 과거 매일 같은 규칙을 적용했다면 어떤 판정이었나
TONE_CODE = {"buy": "g", "hold": "n", "caution": "y"}


def verdict_history(frames: dict, m: pd.DataFrame, tier: float = 0.10, start: str = "2003-01-01") -> dict:
    """상품별 일별 판정 색(g / n / y / -)과 색별 이후 성적·바뀌는 빈도. 오늘의 판단과 같은 규칙, 그날까지의 자료만.
    날짜마다 그날 종가 뒤 화면에 보였을 판정(다음 거래일부터 적용)을 찍는다. 성적은 다음 날 종가에 산 것으로 잰다."""
    idx = m.index[m.index >= start]
    mm = m.reindex(idx)
    out = {"dates": [d.strftime("%Y-%m-%d") for d in idx], "prod": {}}
    for t in PRODUCTS + ["GOLD", "CASH"]:
        src = "SPY" if t == "CASH" else t
        if frames.get(src) is None:
            continue
        f = frames[src].reindex(idx)
        code = verdict_codes(f, mm, t, f.up_next if t == "CASH" else None, nxt=True)
        valid = code != "-"
        px = frames["SSO" if t == "CASH" and "SSO" in frames else src].close
        st = {}
        for k in ("g", "n", "y"):
            mk = (code == k).reindex(px.index).fillna(False)
            st[k] = {"share": round(float((code[valid] == k).mean() * 100)), "s": stats(px, mk) if mk.any() else None}
        v = code[valid]
        runs = (v != v.shift()).cumsum()
        rl = v.groupby(runs).size()
        years = max((v.index[-1] - v.index[0]).days / 365.25, 0.1)
        out["prod"][t] = {"code": "".join(code.values), "stats": st, "changes": round(float((v != v.shift()).sum() - 1) / years, 1),
                          "run_med": int(rl.median()), "run_mean": int(round(rl.mean())), "dca": None, "score": None}
        if t == "GOLD":   # 겹쳐보기에 국제 금 가격이 없어서 판정 기록 그림용으로 따로 넣음
            out["prod"][t]["px"] = [None if x != x else round(float(x), 1) for x in f.close.values]
    return out


# ---------- 새 판정 검증 (ETF 실제 가격)
def _perf(r: pd.Series, rf: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    vol = r.std() * np.sqrt(252)
    ex = (r - rf.reindex(r.index).fillna(0)).mean() * 252
    return {"cagr": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1), "mdd": round(float((eq / eq.cummax() - 1).min() * 100)),
            "sharpe": round(ex / vol, 2) if vol else None, "y1": round(float((eq / eq.shift(252) - 1).min() * 100))}


def _win(r: pd.Series, base: pd.Series, years: int = 5) -> int | None:
    a, b = (1 + r).cumprod(), (1 + base).cumprod()
    n, tot, w = years * 252, 0, 0
    for i in range(0, len(a) - n, 21):
        tot += 1
        w += a.iloc[i + n] / a.iloc[i] > b.iloc[i + n] / b.iloc[i]
    return round(w / tot * 100) if tot else None


def _tier(core_r, lev_r, cash_r, px, reserve=0.2, tiers=((0.10, 0.15), (0.20, 0.25), (0.30, 0.30), (0.40, 0.30)), exit_gain=0.5):
    """80% 1배 + 20% 대기자금을 하락 단계 규칙대로 (tools/redesign_study.py 의 tier_rule 과 같음)."""
    core, cash, lots, peak, hit = 1 - reserve, reserve, [], px.iloc[0], set()
    out = np.zeros(len(px))
    cr, lr, rr, pv = core_r.values, lev_r.values, cash_r.values, px.values
    for i in range(1, len(pv)):
        v0 = core + cash + sum(l[0] for l in lots)
        core *= 1 + cr[i]
        cash *= 1 + rr[i]
        for l in lots:
            l[0] *= 1 + lr[i]
            l[1] *= 1 + lr[i]
        out[i] = (core + cash + sum(l[0] for l in lots)) / v0 - 1
        if pv[i] >= peak:
            peak = pv[i]
            if hit or lots:
                core += sum(l[0] for l in lots)
                lots, hit = [], set()
                tot = core + cash
                core, cash = tot * (1 - reserve), tot * reserve
            continue
        dd = pv[i] / peak - 1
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
    return pd.Series(out, index=px.index)


def verdict_backtest(ctx, frames: dict, m: pd.DataFrame, cash_rate: pd.Series | None) -> dict:
    out = {"reserve": {}, "defense": {}, "rate": "기준금리" if cash_rate is not None else "0%"}
    for base, lev in (("SPY", "SSO"), ("QQQ", "QLD")):
        if base not in frames or lev not in frames:
            continue
        idx = frames[lev].close.dropna().index
        idx = idx[200:]
        b = frames[base].close.reindex(idx).pct_change().fillna(0)
        l2 = frames[lev].close.reindex(idx).pct_change().fillna(0)
        rf = (cash_rate.reindex(idx, method="ffill").fillna(0) / 100 / 252) if cash_rate is not None else pd.Series(0.0, index=idx)
        up = frames[base].up.reindex(idx).fillna(False).astype(bool)
        px = frames[base].base.reindex(idx)
        S = {
            "keep": ("80% 주식 + 20% 현금 보관", 0.8 * b + 0.2 * rf),
            "tier": ("80% + 20%를 하락 단계 규칙대로 (내 규칙)", _tier(b, l2, rf, px)),
            "all": ("100% 주식 (대기자금도 바로 투자)", b),
            "new": (f"80% + 20%는 새 판정대로 (상승 국면 {lev}, 하락 국면 현금)", 0.8 * b + 0.2 * np.where(up, l2, rf)),
        }
        rows = []
        for k, (lab, r) in S.items():
            r = pd.Series(np.asarray(r, dtype=float), index=idx)
            rows.append({"id": k, "name": lab, **_perf(r, rf), "win_keep": _win(r, S["keep"][1]) if k != "keep" else None,
                         "win_all": _win(r, pd.Series(np.asarray(S["all"][1], dtype=float), index=idx)) if k != "all" else None})
        out["reserve"][base] = {"from": idx[0].strftime("%Y-%m"), "rows": rows}
    tl = frames.get("TLT")
    for t in ("SPY", "QQQ", "SCHD"):
        if t not in frames:
            continue
        f = frames[t]
        idx = f.close.dropna().index[252:]
        r = f.close.reindex(idx).pct_change().fillna(0)
        rf = (cash_rate.reindex(idx, method="ffill").fillna(0) / 100 / 252) if cash_rate is not None else pd.Series(0.0, index=idx)
        dfn = f.defense.reindex(idx).fillna(False).astype(bool)
        tr = tl.close.reindex(idx).pct_change().fillna(0) if tl is not None else rf
        neg = (m.sbc.reindex(idx).shift(1) < 0).fillna(False)
        S = {"hold": ("계속 보유", r), "cash": ("방어 구간엔 현금", np.where(dfn, rf, r)),
             "smart": ("방어 구간엔 TLT(상관 마이너스일 때) 또는 현금", np.where(dfn, np.where(neg, tr, rf), r))}
        rows = []
        for k, (lab, x) in S.items():
            x = pd.Series(np.asarray(x, dtype=float), index=idx)
            rows.append({"id": k, "name": lab, **_perf(x, rf), "win": _win(x, r) if k != "hold" else None})
        out["defense"][t] = {"from": idx[0].strftime("%Y-%m"), "rows": rows, "days": round(float(dfn.mean() * 100))}
    return out


