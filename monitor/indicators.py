"""나만의 보조지표 (config/indicators.yaml 의 cards).

각 함수는 (ctx, cfg) 를 받아 카드 하나(dict)를 돌려준다.
카드: title, value(큰 글씨), status(짧은 판정), tone(ok|warn|hot|na), detail(작은 글씨), spark(최근 값 목록)
새 type 을 만들려면 함수를 추가하고 TYPES 에 등록한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rules as rules_mod
from .data import monthly


def card(title, value, status="", tone="ok", detail="", spark=None):
    sp = [] if spark is None else [round(float(x), 4) for x in pd.Series(spark).dropna().values]
    return {"title": title, "value": value, "status": status, "tone": tone, "detail": detail, "spark": sp}


def cpi_regime(ctx, cfg):
    """최근 3개월 연율과 12개월 상승률 비교. keys: series"""
    s = monthly(ctx.level(cfg.get("series", "CPIAUCSL")))
    yoy = (s / s.shift(12) - 1) * 100
    ann3 = ((s / s.shift(3)) ** 4 - 1) * 100
    accel = ann3.iloc[-1] > yoy.iloc[-1]
    return card(cfg["title"], f"{ann3.iloc[-1]:.1f}%", "가속" if accel else "둔화", "warn" if accel else "ok",
                f"3개월 연율 vs 12개월 {yoy.iloc[-1]:.1f}% · {s.index[-1]:%Y-%m} 기준", (ann3 - yoy).iloc[-36:])


def drawdown_stage(ctx, cfg):
    """고점 대비 하락률과 규칙 단계. keys: tickers, (rules 는 ctx.rules 에서)"""
    parts, worst, spark = [], 0.0, None
    for t in cfg["tickers"]:
        st = rules_mod.episode_status(ctx.level(t), ctx.rules["tiers"])
        stage = len(st["hits"])
        parts.append(f"{t} {st['dd'] * 100:.1f}% (단계 {stage}, 과거 {st['pct_days_deeper'] * 100:.0f}%의 날만 더 깊음)")
        worst = min(worst, st["dd"])
        if spark is None:
            p = ctx.level(t)
            spark = (p / p.cummax() - 1).iloc[-250:] * 100
    first = ctx.rules["tiers"][0]["drawdown"]
    tone = "ok" if worst > -first / 2 else ("warn" if worst > -first else "hot")
    return card(cfg["title"], f"{worst * 100:.1f}%", "투입 단계" if worst <= -first else "관망", tone,
                " · ".join(parts), spark)


def rolling_corr(ctx, cfg):
    """두 계열의 이동 상관계수. keys: a, b, window, warn_above, note"""
    a, b, w = cfg["a"], cfg["b"], cfg.get("window", 60)
    df = pd.concat([ctx.change(a), ctx.change(b)], axis=1, join="inner").dropna()
    rc = df.iloc[:, 0].rolling(w).corr(df.iloc[:, 1]).dropna()
    v = rc.iloc[-1]
    warn = v > cfg.get("warn_above", 0.0)
    pct = (rc <= v).mean() * 100
    return card(cfg["title"], f"{v:+.2f}", "방어 약함" if warn else "방어 중", "warn" if warn else "ok",
                f"{cfg.get('note', '')} · 과거 대비 하위 {pct:.0f}%", rc.iloc[-250:])


def leverage_efficiency(ctx, cfg):
    """2배 ETF 실제 수익 - 기초지수 수익×2 (%p). keys: pairs, window"""
    w = cfg.get("window", 252)
    parts, gaps, spark = [], [], None
    for lev, base in cfg["pairs"]:
        df = pd.concat([ctx.level(lev), ctx.level(base)], axis=1, join="inner").dropna()
        r = df.iloc[-1] / df.iloc[-w - 1] - 1
        gap = (r.iloc[0] - 2 * r.iloc[1]) * 100
        gaps.append(gap)
        parts.append(f"{lev} {r.iloc[0] * 100:+.1f}% vs {base}×2 {2 * r.iloc[1] * 100:+.1f}%")
        if spark is None:
            rl = df.pct_change(w)
            spark = ((rl.iloc[:, 0] - 2 * rl.iloc[:, 1]) * 100).iloc[-250:]
    g = min(gaps)
    return card(cfg["title"], f"{g:+.1f}%p", "손실 큼" if g < -10 else ("손실" if g < 0 else "이득"),
                "hot" if g < -10 else ("warn" if g < 0 else "ok"), " · ".join(parts), spark)


def zscore_composite(ctx, cfg):
    """여러 계열의 z점수 평균 (sign=-1 이면 뒤집음). 높을수록 공포. keys: components, window
    없는 계열은 빼고 계산한다."""
    w = cfg.get("window", 756)
    zs, used, missing = [], [], []
    for c in cfg["components"]:
        try:
            s = ctx.level(c["series"])
        except KeyError:
            missing.append(ctx.label(c["series"]))
            continue
        z = (s - s.rolling(w, min_periods=w // 3).mean()) / s.rolling(w, min_periods=w // 3).std()
        zs.append(c.get("sign", 1) * z)
        used.append(ctx.label(c["series"]))
    if not zs:
        return card(cfg["title"], "-", "데이터 없음", "na")
    comp = pd.concat(zs, axis=1).ffill().mean(axis=1).dropna()
    v = comp.iloc[-1]
    status, tone = ("공포", "hot") if v > 1 else ("경계", "warn") if v > 0.5 else ("탐욕", "warn") if v < -1 else ("보통", "ok")
    detail = "구성: " + ", ".join(used) + (f" (없음: {', '.join(missing)})" if missing else "")
    return card(cfg["title"], f"{v:+.2f}", status, tone, detail, comp.iloc[-250:])


FG_WINDOW = 504  # 약 2년 안에서의 위치(백분위)로 0~100 점수를 매긴다


def _pct_rank(x: pd.Series, w: int = FG_WINDOW) -> pd.Series:
    """지난 w일 안에서 오늘 값이 몇 % 위치인지 (0~100)."""
    return x.rolling(w, min_periods=w // 2).rank(pct=True) * 100


def fg_replica_parts(ctx) -> dict[str, pd.Series]:
    """CNN 방식을 흉내 낸 구성 요소 4개 (높을수록 탐욕). 없는 데이터는 뺀다.
    CNN의 주가 강도·시장 폭(뉴욕거래소 종목 데이터)과 풋/콜 비율(긴 이력 없음)은 받을 곳이 없어 넣지 않았다."""
    out = {}

    def add(name, f):
        try:
            out[name] = _pct_rank(f().dropna())
        except KeyError:
            pass

    add("시장 모멘텀 (S&P500 vs 125일선)", lambda: ctx.level("SPY") / ctx.level("SPY").rolling(125).mean() - 1)
    add("변동성 (VIX vs 50일선, 뒤집음)", lambda: -(ctx.level("VIX") / ctx.level("VIX").rolling(50).mean() - 1))
    add("안전자산 수요 (주식−국채 20일 수익률)", lambda: ctx.level("SPY").pct_change(20) - ctx.level("IEF").pct_change(20))
    add("정크본드 수요 (하이일드−국채 20일 수익률)", lambda: ctx.level("HYG").pct_change(20) - ctx.level("IEF").pct_change(20))
    return out


# CNN 값(2011~2018)에 맞춘 요소별 가중치와 절편. 2019~2023으로 검증: 평균 오차 약 8점, 50 위/아래 일치 87%
# (같은 비중 평균보다 오차가 약 1점 작다). 순서는 fg_replica_parts 의 요소 순서
FG_WEIGHTS = [0.313, 0.277, 0.212, 0.129]
FG_INTERCEPT = 4.25
FG_SMOOTH = 5  # 지수이동평균 기간(일). CNN 값도 하루하루 덜 튀는 편이라 맞춘다


def fg_replica(ctx) -> pd.Series:
    parts = fg_replica_parts(ctx)
    if not parts:
        raise KeyError("직접 계산 공포탐욕지수 재료 없음")
    df = pd.concat(parts, axis=1, sort=True).ffill(limit=3).ewm(span=FG_SMOOTH).mean()
    if len(parts) == len(FG_WEIGHTS):
        v = FG_INTERCEPT + df.mul(FG_WEIGHTS, axis=1).sum(axis=1, min_count=len(FG_WEIGHTS))
    else:  # 재료가 빠지면 같은 비중 평균
        v = df.mean(axis=1, skipna=False)
    return v.clip(0, 100).dropna().rename("FG_REPLICA")


def _macro_now(ctx, need: bool = True) -> pd.Series:
    """판정 표·요약과 같은 계산(signals.macro_frame)의 마지막 날(SPY 마지막 거래일) 값."""
    from .signals import macro_frame
    if need:
        ctx.level("CPIAUCSL"), ctx.level("DGS10")  # 없으면 KeyError → '데이터 없음' 카드
    idx = next(ctx.level(n).index for n in ("SPY", "DGS10", "CPIAUCSL") if ctx.has(n))
    return macro_frame(ctx, idx).iloc[-1]


def macro_env(ctx, cfg):
    """물가·금리 점수: 10년 금리 6개월 −0.5%p 넘게 하락 +1, 물가 1년 4% 초과 또는 6개월 전보다 높음 −1. keys: 없음"""
    x = _macro_now(ctx)
    sc = int(x.macro)
    c = monthly(ctx.level("CPIAUCSL"))
    status = {1: "주식 우호", 0: "중립", -1: "주식 부담"}[sc]
    return card(cfg["title"], f"{sc:+d}", status, {1: "ok", 0: "na", -1: "warn"}[sc],
                f"10년 금리 {x.y10:.2f}% (6개월 {x.y10_chg6:+.2f}%p) · 물가 1년 {x.cpi_yoy:.1f}% (6개월 전 {x.cpi_yoy6:.1f}%, {x.cpi_month:%Y-%m} 기준)",
                ((c / c.shift(12) - 1) * 100).iloc[-36:])


def recession_watch(ctx, cfg):
    """실업률 상승 신호(삼의 법칙): 3개월 평균 − 지난 12개월 동안의 3개월 평균 최저. 0.5%p 이상이면 켜짐. keys: 없음"""
    u = monthly(ctx.level("UNRATE"))
    u3 = u.rolling(3).mean()
    s = (u3 - u3.shift(1).rolling(12).min()).dropna()
    v = s.iloc[-1]
    status, tone = ("켜짐 (경기 침체 신호)", "hot") if v >= 0.5 else ("주의", "warn") if v >= 0.3 else ("꺼짐", "ok")
    return card(cfg["title"], f"{v:+.2f}%p", status, tone,
                f"실업률 {u.iloc[-1]:.1f}% · 3개월 평균 {u3.iloc[-1]:.2f}% · 지난 12개월 최저 {u3.shift(1).rolling(12).min().iloc[-1]:.2f}% ({u.index[-1]:%Y-%m} 기준)",
                s.iloc[-36:])


def term_spread(ctx, cfg):
    """장단기 금리차: 10년 − 3개월 국채 금리. keys: 없음"""
    t = (ctx.level("DGS10") - ctx.level("DGS3MO")).dropna()
    v = t.iloc[-1]
    low = t.iloc[-252:].min()
    status, tone = ("역전", "warn") if v < 0 else ("역전 풀린 직후", "warn") if low < 0 else ("정상", "ok")
    return card(cfg["title"], f"{v:+.2f}%p", status, tone,
                f"10년 {ctx.level('DGS10').iloc[-1]:.2f}% − 3개월 {ctx.level('DGS3MO').iloc[-1]:.2f}% · 지난 1년 최저 {low:+.2f}%p", t.iloc[-250:])


def credit_spread(ctx, cfg):
    """회사채 신용 스프레드: BAA 회사채 − 10년 국채. keys: 없음"""
    c = ctx.level("BAA10Y")
    v = c.iloc[-1]
    chg = v - c.loc[:c.index[-1] - pd.DateOffset(months=6)].iloc[-1]
    status, tone = ("빠르게 확대", "warn") if chg > 0.5 else ("확대 중", "na") if chg > 0.2 else ("안정", "ok")
    return card(cfg["title"], f"{v:.2f}%p", status, tone, f"6개월 {chg:+.2f}%p · {c.index[-1]:%Y-%m-%d} 기준", c.iloc[-250:])



# ---------- 판정 계기판 (판정을 실제로 바꾸는 입력) · 시장 분위기 (참고)
# 카드에 더 붙는 키: tier(판정|참고|내 규칙), rows([이름, 값, 메모]), affects(바뀌면 달라지는 판정), near(곧 바뀔 수 있음), fold(접어 둠)
NEAR = 0.02  # 전환 기준까지 2% 안이면 '곧 바뀔 수 있음'


def _gauge(c: dict, tier: str, rows=None, affects=None, near=False, fold=False) -> dict:
    return {**c, "tier": tier, "rows": rows or [], "affects": affects or [], "near": bool(near), "fold": fold}


def _band(px: pd.Series) -> tuple[pd.Series, pd.Series]:
    """마지막 종가로 정한 국면(다음 거래일부터 적용, 오늘의 판단과 같음)과 200일선."""
    from .signals import band_raw
    return band_raw(px), px.rolling(200).mean()


def regime_gauge(ctx, cfg):
    """200일선 ±2% 띠 국면. keys: ticker, affects(목록), extra(같이 보여 줄 상품 목록)"""
    t = cfg["ticker"]
    px = ctx.level(t)
    st, ma = _band(px)
    up = bool(st.iloc[-1])
    chg = st.ne(st.shift()).cumsum()
    since = st.index[chg == chg.iloc[-1]][0]
    trig = ma.iloc[-1] * (0.98 if up else 1.02)
    dist = trig / px.iloc[-1] - 1
    rows = [["200일선 대비", f"{(px.iloc[-1] / ma.iloc[-1] - 1) * 100:+.1f}%", f"200일선 {ma.iloc[-1]:,.2f}"],
            ["하락 전환 가격" if up else "상승 전환 가격", f"{trig:,.2f}", f"지금 {px.iloc[-1]:,.2f}에서 {dist * 100:+.1f}%"]]
    for x in cfg.get("extra", []):
        if ctx.has(x):
            sx, mx = _band(ctx.level(x))
            rows.append([f"{x} 국면", "상승" if sx.iloc[-1] else "하락", f"200일선 대비 {(ctx.level(x).iloc[-1] / mx.iloc[-1] - 1) * 100:+.1f}% · {x} 색을 정함"])
    c = card(cfg["title"], "상승 국면" if up else "하락 국면", f"{since:%Y-%m-%d} 종가로 바뀜", "ok" if up else "warn",
             "가격이 200일선보다 2% 넘게 위로 가면 상승, 2% 넘게 아래로 가면 하락으로 바뀝니다. 그 사이에선 앞 상태 유지. 종가로 바뀌면 다음 거래일부터 판정에 적용.",
             (px / ma - 1).iloc[-250:] * 100)
    return _gauge(c, "판정", rows, cfg.get("affects", []), abs(dist) < NEAR)


def _m10_now(px: pd.Series):
    """다음 거래일에 적용될 월말 10개월선 상태(끝난 마지막 달 기준), 이번 달이 안 끝났으면 지금 가격으로 마칠 때의 거리, 기준 달.
    월말이 주말·휴장일이면 그 달 마지막 거래일 종가로 달이 끝난 것으로 본다 (오늘의 판단과 같음)."""
    from .signals import month_done
    me = px.resample("ME").last()
    done_now = month_done(px.index[-1])
    done = me if done_now else me.iloc[:-1]
    last_up = bool(done.iloc[-1] > done.rolling(10).mean().iloc[-1])
    dproj = None if done_now else float(px.iloc[-1] / ((done.iloc[-9:].sum() + px.iloc[-1]) / 10) - 1)
    return last_up, dproj, done.index[-1]


def defense_gauge(ctx, cfg):
    """방어 구간 조건: 월말 10개월선 아래 + 실업률 상승 신호(삼의 법칙 0.5%p). keys: tickers
    오늘의 판단과 같은 값(마지막 종가 뒤 다음 거래일에 적용될 상태)을 보여 준다. 방어 구간은 월말에만 바뀌므로
    실업률 신호는 '지난 월말까지 발표된 값'이 판정에 쓰이고, 그 뒤 나온 발표는 따로 한 줄로 보여 준다."""
    from .signals import month_done, sahm_in_effect, sahm_series
    tickers = [t for t in cfg.get("tickers", ["SPY", "QQQ", "SCHD"]) if ctx.has(t)]
    u = monthly(ctx.level("UNRATE"))
    s = sahm_series(ctx)
    d0 = max((ctx.level(t).index[-1] for t in tickers), default=pd.Timestamp.today().normalize())
    look = d0 + pd.offsets.MonthEnd(0) if month_done(d0) else d0   # 오늘이 달의 마지막 거래일이면 이번 달 말 기준 값이 다음 거래일부터
    eff = sahm_in_effect(s).loc[:look]
    sv, mon = (float(eff.iloc[-1]), s.index[len(eff) - 1]) if len(eff) else (float(s.iloc[-1]), s.index[-1])
    new_v, new_mon = float(s.iloc[-1]), s.index[-1]
    on = sv >= 0.5
    rows = [["실업률 상승 신호", f"{sv:+.2f}%p", ("켜짐" if on else "꺼짐") + f" (0.5 이상이면 켜짐 · 실업률 {u.loc[mon]:.1f}%, {mon:%Y-%m}분 · 판정에 쓰는 값)"]]
    if new_mon > mon:
        rows.append(["최신 발표", f"{new_v:+.2f}%p", f"{new_mon:%Y-%m}분 (실업률 {u.loc[new_mon]:.1f}%) · 방어 구간은 월말에만 바뀌어 이번 달 말 종가부터 판정에 반영"])
    dfn, near = [], max(sv, new_v) >= 0.3
    for t in tickers:
        last_up, dproj, d = _m10_now(ctx.level(t))
        rows.append([f"{t} 월말 10개월선", "위" if last_up else "아래",
                     f"{d:%m}월 말 기준" + (f" · 이번 달을 지금 가격으로 마치면 {'위' if dproj > 0 else '아래'} ({dproj * 100:+.1f}%)"
                                         if dproj is not None else " (확정, 다음 거래일부터 적용)")])
        if not last_up and on:
            dfn.append(t)
        near = near or (dproj is not None and abs(dproj) < NEAR)
    n_on = int(on) + int(any(r[1] == "아래" for r in rows if r[0].endswith("월말 10개월선")))
    value = "방어 구간: " + ", ".join(dfn) if dfn else "방어 구간 없음"
    tone = "hot" if dfn else ("warn" if n_on else "ok")
    c = card(cfg["title"], value, f"조건 {'둘 다' if dfn else ('하나' if n_on else '없음')} 켜짐", tone,
             "두 조건이 같은 상품에 함께 켜지면 그 상품이 방어 구간이 됩니다. 방어 구간은 월말 종가로만 바뀝니다.", s.iloc[-36:])
    return _gauge(c, "판정", rows, ["SPY·QQQ·SCHD 방어 구간(노랑)"], near)


def hedge_gauge(ctx, cfg):
    """주식·채권 60일 상관. keys: a, b"""
    from .signals import hedge_dest, tlt_evidence
    a, b = cfg.get("a", "SPY"), cfg.get("b", "TLT")
    df = pd.concat([ctx.level(a).pct_change(), ctx.level(b).pct_change()], axis=1, join="inner").dropna()
    rc = df.iloc[:, 0].rolling(60).corr(df.iloc[:, 1]).dropna()
    v = float(rc.iloc[-1])
    st, tone = (("방어처로 적합", "ok") if v < -0.3 else ("방어처로 부적합", "warn") if v > 0 else ("방어 효과 애매", "na"))
    dest, note = hedge_dest(v)
    rows = [["기준", "−0.3 / 0", "−0.3 미만 TLT 초록 · 0 초과 노랑 · 사이는 회색"],
            ["방어 구간에 피할 곳", dest, f"{note} · 규칙: 상관 0 미만이면 TLT, 아니면 현금"]]
    ev = tlt_evidence(ctx) if (a, b) == ("SPY", "TLT") else None
    if ev:
        rows.append(["과거", f"{ev['lo']['win']}% vs {ev['rest']['win']}%",
                     f"주식이 3개월에 5% 넘게 빠졌을 때 TLT가 오른 비율: 상관 −0.3 미만일 때(독립 사례 {ev['lo']['eps']}번) vs 그 외({ev['rest']['eps']}번), {ev['from']}~"])
    near = min(abs(v + 0.3), abs(v)) < 0.1
    c = card(cfg["title"], f"{v:+.2f}", st, tone, "최근 60일 동안 SPY와 TLT가 반대로(−) 움직였는지 같이(+) 움직였는지.", rc.iloc[-250:])
    return _gauge(c, "판정", rows, ["TLT 색", "방어 구간에 피할 곳"], near)


def mood_card(ctx, cfg):
    """심리: 공포탐욕 + VIX + 공포 종합(z점수). 판정에 안 씀.
    큰 글씨는 CNN 구간 이름(예: 29 → 공포). 빨강은 극단적 공포(공포탐욕 25 미만 또는 VIX 30 초과), 노랑은 극단적 탐욕(75 초과)."""
    from .signals import fg_name, mood_name
    rows = []

    def on_verdict_day(n):
        # 판정·'오늘의 판단' 요약과 같은 날(SPY 마지막 거래일) 값. VIX는 미국 휴장일에도 값이 찍혀 날짜가 어긋날 수 있다
        if not ctx.has(n):
            return None
        s = ctx.level(n)
        if ctx.has("SPY"):
            s = s.reindex(ctx.level("SPY").index, method="ffill", limit=5)
        v = s.iloc[-1]
        return None if v != v else float(v)

    fg, vix = on_verdict_day("FEAR_GREED"), on_verdict_day("VIX")
    if fg is not None:
        rows.append(["공포탐욕지수", f"{fg:.0f}", fg_name(fg) + " (25 미만 극단적 공포, 75 초과 극단적 탐욕)"])
    if vix is not None:
        rows.append(["VIX", f"{vix:.1f}", "30 넘으면 공포 국면"])
    z = zscore_composite(ctx, {"title": "", "window": 756, "components": cfg.get("components", [
        {"series": "VIX", "sign": 1}, {"series": "BAMLH0A0HYM2", "sign": 1}, {"series": "FEAR_GREED", "sign": -1}])})
    rows.append(["공포 종합 (3년 대비 z점수)", z["value"], "+1 이상 공포, −1 이하 탐욕"])
    fear = (fg is not None and fg < 25) or (vix is not None and vix > 30)
    st = mood_name(fg, vix, fear, False)
    tone = "hot" if fear else "warn" if fg is not None and fg > 75 else ("ok" if st == "중립" else "na")
    c = card(cfg["title"], st, "", tone, "", z["spark"])
    return _gauge(c, "참고", rows)


def econ_card(ctx, cfg):
    """경기·금리 환경: 물가·10년 금리·물가금리 점수·장단기 금리차·신용 스프레드. 판정에 안 씀.
    물가·금리 점수와 신용 스프레드 6개월 변화는 판정 표의 참고 줄과 같은 계산(signals.macro_frame, chg_6m)."""
    from .signals import chg_6m
    rows = []
    x = _macro_now(ctx, need=False) if ctx.has("CPIAUCSL") or ctx.has("DGS10") else None
    if ctx.has("CPIAUCSL"):
        cm = x.cpi_month
        rows.append(["물가 (1년 상승률)", f"{x.cpi_yoy:.1f}%", f"6개월 전 {x.cpi_yoy6:.1f}% · " + (f"{cm:%Y-%m}" if pd.notna(cm) else "-")])
    if ctx.has("DGS10"):
        rows.append(["10년 금리", f"{x.y10:.2f}%", f"6개월 {x.y10_chg6:+.2f}%p"])
    if ctx.has("CPIAUCSL") and ctx.has("DGS10"):
        sc = int(x.macro)
        rows.append(["물가·금리 점수", f"{sc:+d}", {1: "주식 우호", 0: "중립", -1: "주식 부담"}[sc] + " (+1 금리 크게 하락 · −1 물가 4% 초과 또는 상승 중)"])
    if ctx.has("DGS10") and ctx.has("DGS3MO"):
        t = (ctx.level("DGS10") - ctx.level("DGS3MO")).dropna()
        rows.append(["장단기 금리차 (10년−3개월)", f"{t.iloc[-1]:+.2f}%p", "역전" if t.iloc[-1] < 0 else ("지난 1년 안에 역전" if t.iloc[-252:].min() < 0 else "정상")])
    if ctx.has("BAA10Y"):
        c = ctx.level("BAA10Y")
        idx = ctx.level("SPY").index if ctx.has("SPY") else c.index
        rows.append(["회사채 신용 스프레드", f"{c.reindex(idx, method='ffill').iloc[-1]:.2f}%p",
                     f"6개월 {chg_6m(c, idx).iloc[-1]:+.2f}%p (크게 벌어진 뒤엔 오히려 반등이 많았음)"])
    else:
        rows.append(["회사채 신용 스프레드", "자료 없음", "FRED 키가 있으면 나옴"])
    bad = [r for r in rows if r[0] == "물가·금리 점수" and r[1] == "-1"]
    c = card(cfg["title"], "물가 부담" if bad else "부담 적음", "", "warn" if bad else "ok", "", None)
    return _gauge(c, "참고", rows)


def my_rules_card(ctx, cfg):
    """내 규칙 상태: 하락 단계 + 레버리지 효율. 판정에 안 씀(접어 둠)."""
    rows = []
    for t in ("SPY", "QQQ"):
        if ctx.has(t) and ctx.rules:
            stt = rules_mod.episode_status(ctx.level(t), ctx.rules["tiers"])
            rows.append([f"{t} 고점 대비", f"{stt['dd'] * 100:.1f}%", f"하락 단계 {len(stt['hits'])} · 대기자금 누적 {stt['deployed']}%"])
    try:
        le = leverage_efficiency(ctx, {"title": "", "pairs": [["SSO", "SPY"], ["QLD", "QQQ"]], "window": 252})
        rows.append(["2배 상품 효율 (1년)", le["value"], le["detail"]])
    except KeyError:
        pass
    c = card(cfg["title"], "참고용", "", "na", "새 판정에서는 쓰지 않습니다(바로 투자보다 수익이 낮았음).", None)
    return _gauge(c, "내 규칙", rows)


OZ = 31.1035  # 1트로이온스 = 31.1035g


def gold_premium(ctx) -> pd.Series:
    """KRX 금 괴리율(%): KRX 종가(15:30 KST) ÷ (국제 금 × 원달러 ÷ 31.1035) − 1.
    KRX 마감 때의 국제 금은 뉴욕 전날 종가(9.5시간 전)와 그날 종가(14.5시간 뒤) 사이라 6:4로 섞는다.
    국제 금은 선물(GC=F)이라 현물보다 0~1% 높아, 괴리율이 실제보다 그만큼 낮게 나올 수 있다."""
    k = ctx.level("KRX_GOLD")
    g, fx = ctx.level("GOLD"), ctx.level("USDKRW")
    prev = g.reindex(k.index - pd.Timedelta(days=1), method="ffill").values
    same = g.reindex(k.index).values
    intl = pd.Series(np.where(np.isnan(same), prev, 0.6 * prev + 0.4 * same), index=k.index)
    fxk = fx.reindex(k.index, method="ffill", limit=5)
    return ((k / (intl * fxk / OZ) - 1) * 100).dropna()


def gold_crash_evidence(ctx) -> dict | None:
    """S&P500(SPY)이 이후 3개월에 5% 넘게 빠진 날, 같은 3개월 동안 금·TLT가 오른 비율 (달러 기준)."""
    from .signals import episodes, fwd
    if not (ctx.has("SPY") and ctx.has("GOLD")):
        return None
    s = ctx.level("SPY")
    sf = fwd(s, 63)
    gf = fwd(ctx.level("GOLD").reindex(s.index, method="ffill", limit=5), 63)
    mk = (sf < -0.05) & gf.notna()
    if not mk.any():
        return None
    out = {"gold": round(float((gf[mk] > 0).mean() * 100)), "eps": int(episodes(mk).sum()), "from": int(gf.dropna().index[0].year)}
    if ctx.has("TLT"):
        tf = fwd(ctx.level("TLT").reindex(s.index), 63)
        m2 = mk & tf.notna()
        out["tlt"] = round(float((tf[m2] > 0).mean() * 100)) if m2.any() else None
    return out


def gold_stats(ctx) -> dict:
    """괴리율 지금 값·평소 범위·상태, 그리고 괴리율 5% 이상일 때 산 KRX 금이 이후 3개월 국제 금(원화)보다 덜 오른 정도.
    카드와 오늘의 판단(금 줄)이 같이 쓴다. 판정 색과 어긋나지 않게 소수 첫째 자리로 반올림한 값으로 나눈다."""
    k = ctx.level("KRX_GOLD")
    prem = gold_premium(ctx)
    pv = round(float(prem.iloc[-1]), 1)
    lo, hi = round(float(prem.quantile(0.1)), 1), round(float(prem.quantile(0.9)), 1)
    if pv >= 5:
        st, tone = "매우 비쌈", "hot"
    elif pv >= max(2.0, hi):
        st, tone = "비쌈", "warn"
    elif pv <= lo:
        st, tone = "쌈", "ok"
    else:
        st, tone = "평소 수준", "na"
    kk = k.reindex(prem.index)
    intl = kk / (1 + prem / 100)
    kf, gf = kk.shift(-63) / kk - 1, intl.shift(-63) / intl - 1
    hm = (prem >= 5) & kf.notna() & gf.notna()
    gap = round(float((kf[hm] - gf[hm]).mean() * 100), 1) if hm.sum() >= 10 else None
    return {"prem": prem, "pv": pv, "lo": lo, "hi": hi, "state": st, "tone": tone, "intl": intl,
            "gap": gap, "gap_days": int(hm.sum()), "from": int(prem.index[0].year), "date": prem.index[-1]}


def gold_card(ctx, cfg):
    """KRX 금현물을 살 때·팔 때 볼 것: 괴리율(국제 시세보다 얼마나 비싼가), 국제 금 흐름, 환율. 판정에 안 씀."""
    k = ctx.level("KRX_GOLD")
    gs = gold_stats(ctx)
    prem, pv, lo, hi, st, tone, intl = gs["prem"], gs["pv"], gs["lo"], gs["hi"], gs["state"], gs["tone"], gs["intl"]
    rows = [["괴리율", f"{pv:+.1f}%", f"국제 시세(국제 금×환율)보다 비싼 정도. 평소 {lo:+.1f}~{hi:+.1f}% ({gs['from']}~ 10~90%) · 2% 이상 비쌈 · 5% 이상 매우 비쌈"]]
    if gs["gap"] is not None:
        rows.append(["괴리율 5% 이상에 샀다면", f"{gs['gap']:+.1f}%p",
                     f"이후 3개월 KRX 금이 국제 금(원화)보다 덜 오른 정도 ({gs['gap_days']}일). 괴리율이 줄면서 손해"])
    g = ctx.level("GOLD")
    bst, ma = _band(g)
    up = bool(bst.iloc[-1])
    trig = ma.iloc[-1] * (0.98 if up else 1.02)
    dist = trig / g.iloc[-1] - 1
    rows.append(["국제 금 국면", "상승" if up else "하락",
                 f"${g.iloc[-1]:,.0f} · 200일선 대비 {(g.iloc[-1] / ma.iloc[-1] - 1) * 100:+.1f}% · {'하락' if up else '상승'} 전환 ${trig:,.0f} ({dist * 100:+.1f}%) · 고점 대비 {(g.iloc[-1] / g.max() - 1) * 100:+.1f}% ({g.index[-1]:%m/%d} 뉴욕 종가, 달러/온스)"])
    fx = ctx.level("USDKRW")
    rows.append(["원달러", f"{fx.iloc[-1]:,.0f}원", f"1개월 {(fx.iloc[-1] / fx.asof(fx.index[-1] - pd.DateOffset(months=1)) - 1) * 100:+.1f}% · 환율이 오르면 KRX 금도 오름"])
    # 1개월 KRX 금 변화 = 국제 금 × 환율 × 괴리율
    d0 = k.index[-1] - pd.DateOffset(months=1)
    if prem.index[0] <= d0:
        kr = k.iloc[-1] / k.asof(d0) - 1
        p0 = prem.asof(d0)
        ir = intl.iloc[-1] / intl.asof(d0) - 1
        fr = fx.iloc[-1] / fx.asof(d0) - 1
        rows.append(["1개월 KRX 금", f"{kr * 100:+.1f}%", f"= 국제 금 {((1 + ir) / (1 + fr) - 1) * 100:+.1f}% · 환율 {fr * 100:+.1f}% · 괴리율 {p0:+.1f}% → {pv:+.1f}%"])
    ev = gold_crash_evidence(ctx)
    if ev:
        rows.append(["주식 급락 때", f"{ev['gold']}%", f"S&P500이 3개월에 5% 넘게 빠졌을 때 금이 오른 비율 (TLT {ev.get('tlt', '-')}%, 독립 사례 {ev['eps']}번, {ev['from']}~, 달러)"])
    c = card(cfg["title"], f"{k.iloc[-1]:,.0f}원/g", f"괴리율 {pv:+.1f}% {st}", tone,
             f"{k.index[-1]:%Y-%m-%d} KRX 종가 · 아래 선은 최근 1년 괴리율", prem.iloc[-250:])
    return _gauge(c, "판정", rows, ["금 색"], abs(pv - 5) < 1 or abs(dist) < NEAR)


TYPES = {f.__name__: f for f in [cpi_regime, drawdown_stage, rolling_corr, leverage_efficiency, zscore_composite, macro_env,
                                 recession_watch, term_spread, credit_spread, regime_gauge, defense_gauge, hedge_gauge,
                                 mood_card, econ_card, my_rules_card, gold_card]}


def compute_all(ctx, cards_cfg: list[dict]) -> list[dict]:
    out = []
    for c in cards_cfg:
        try:
            out.append({**TYPES[c["type"]](ctx, c), "type": c["type"]})
        except KeyError as e:  # 이번 실행에서 데이터를 못 받은 경우
            name = str(e).strip("'\"").split(": ")[-1]
            out.append(card(c.get("title", c["type"]), "-", "데이터 없음", "na",
                            f"이번 갱신에서 {ctx.label(name)} 데이터를 받지 못했습니다"))
        except Exception as e:  # 한 카드가 실패해도 페이지는 만든다
            out.append(card(c.get("title", c["type"]), "-", "계산 실패", "na", str(e)))
    return out
