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


def macro_env(ctx, cfg):
    """물가·금리 점수: 10년 금리 6개월 −0.5%p 넘게 하락 +1, 물가 1년 4% 초과 또는 6개월 전보다 높음 −1. keys: 없음"""
    c = monthly(ctx.level("CPIAUCSL"))
    yoy = (c / c.shift(12) - 1) * 100
    y = ctx.level("DGS10")
    chg = y.iloc[-1] - y.loc[:y.index[-1] - pd.DateOffset(months=6)].iloc[-1]
    bad = yoy.iloc[-1] > 4 or yoy.iloc[-1] > yoy.iloc[-7]
    sc = int(chg < -0.5) - int(bad)
    status = {1: "주식 우호", 0: "중립", -1: "주식 부담"}[sc]
    return card(cfg["title"], f"{sc:+d}", status, {1: "ok", 0: "na", -1: "warn"}[sc],
                f"10년 금리 {y.iloc[-1]:.2f}% (6개월 {chg:+.2f}%p) · 물가 1년 {yoy.iloc[-1]:.1f}% (6개월 전 {yoy.iloc[-7]:.1f}%, {c.index[-1]:%Y-%m} 기준)",
                yoy.iloc[-36:])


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


TYPES = {f.__name__: f for f in [cpi_regime, drawdown_stage, rolling_corr, leverage_efficiency, zscore_composite, macro_env,
                                 recession_watch, term_spread, credit_spread]}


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
