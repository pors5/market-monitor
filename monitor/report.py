"""결과 페이지(단일 HTML) 만들기. 데이터는 JSON으로 넣고 차트는 브라우저에서 Plotly로 그린다."""
from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import signals, technical
from .data import monthly

TEMPLATE = Path(__file__).with_name("template.html")
STATIC = Path(__file__).with_name("static")
KST = timezone(timedelta(hours=9))

# 참고 팔레트(dataviz 기본값) 앞 6칸. 상품 순서에 고정으로 붙인다.
COLORS_LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COLORS_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]


def _num(v, nd=4):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(float(v), nd)


def _arr(s: pd.Series, nd=4):
    return [_num(x, nd) for x in s.values]


def _dates(idx):
    return [d.strftime("%Y-%m-%d") for d in idx]


def overlay_data(ctx):
    df = ctx.prices[ctx.products].dropna(how="all")
    fx = ctx.prices["USDKRW"].reindex(df.index).ffill()
    # 배당·분배금: 배당 재투자 가격과 실제 거래 가격의 하루 수익률 차이 = 그날 받은 배당 / 전날 가격 (세후 계산용, 0 아닌 날만)
    div = {}
    for t in ctx.products:
        if t in ctx.ohlc and "Close" in ctx.ohlc[t]:
            raw = ctx.ohlc[t]["Close"].reindex(df.index)
            dy = (df[t].pct_change() - raw.pct_change()).dropna()
            dy = dy[dy > 1e-4]
            div[t] = {int(df.index.get_loc(d)): round(float(v), 5) for d, v in dy.items()}
    series = {t: _arr(df[t], 3) for t in ctx.products}
    notax = []
    if ctx.has("KRX_GOLD"):
        # KRX 금(원/g)을 그날 환율로 나눠 달러처럼 넣는다 → 화면의 원화 보기에서 다시 곱하면 KRX 가격 그대로
        k = ctx.level("KRX_GOLD").reindex(df.index)
        series["KRX 금"] = _arr(k / fx, 6)
        notax.append("KRX 금")
    return {"dates": _dates(df.index), "series": series, "fx": _arr(fx, 2), "div": div, "notax": notax}


def _aligned_levels(ctx, names, years):
    base = ctx.level("SPY").index
    base = base[base >= base[-1] - pd.DateOffset(years=years)]
    return pd.DataFrame({n: ctx.level(n).reindex(base.union(ctx.level(n).index)).ffill(limit=5).reindex(base)
                         for n in names})


def corr_data(ctx, names, years=10):
    names = [n for n in names if ctx.has(n)]
    lv = _aligned_levels(ctx, names, years)
    daily = pd.DataFrame({n: ctx.change(n, lv[n]) for n in names}).iloc[1:]
    wk = lv.resample("W-FRI").last()
    weekly = pd.DataFrame({n: ctx.change(n, wk[n]) for n in names}).iloc[1:]
    # 수익률은 ×100 → %, 금리·스프레드 차이(%p)는 ×100 → bp
    scale = {n: 100 for n in names}
    return {
        "names": {n: ctx.label(n) for n in names},
        "unit": {n: ("bp" if n in ctx.diff_series else "%") for n in names},
        "daily": {"dates": _dates(daily.index), "v": {n: _arr(daily[n] * scale[n], 4) for n in names}},
        "weekly": {"dates": _dates(weekly.index), "v": {n: _arr(weekly[n] * scale[n], 4) for n in names}},
    }


def heat_data(ctx, names):
    names = [n for n in names if ctx.has(n)]
    lv = _aligned_levels(ctx, names, 10)
    ch = pd.DataFrame({n: ctx.change(n, lv[n]) for n in names}).iloc[1:]
    out = {}
    for label, days in [("3개월", 63), ("1년", 252), ("3년", 756), ("10년", 2520)]:
        m = ch.iloc[-days:].corr()
        out[label] = [[_num(x, 2) for x in row] for row in m.values]
    return {"labels": [ctx.label(n) for n in names], "periods": out}


def ratio_data(ctx, pairs, years=10):
    """비율 차트: 비율·200일선 + 해석(무엇을 뜻하나, 지금 흐름, 과거에 그 흐름이 이어졌나)."""
    out = []
    for pr in pairs:
        a, b = (pr["pair"] if isinstance(pr, dict) else pr)
        info = signals.ratio_info(ctx, a, b)
        if not info:
            continue
        if isinstance(pr, dict) and pr.get("meaning"):
            info["meaning"] = pr["meaning"]
        r = (ctx.level(a) / ctx.level(b)).dropna()
        ma = r.rolling(200).mean()
        cut = r.index >= r.index[-1] - pd.DateOffset(years=years)
        r, ma = r[cut].resample("W-FRI").last().dropna(), ma[cut].resample("W-FRI").last()
        out.append({**info, "dates": _dates(r.index), "ratio": _arr(r, 5), "ma200": _arr(ma.reindex(r.index), 5)})
    return out


def overlay_series_data(ctx, overlays, years=8):
    out = []
    for o in overlays:
        a, b = o["ratio"]
        if not all(ctx.has(n) for n in (a, b, o["series"])):
            continue
        lv = _aligned_levels(ctx, [a, b, o["series"]], years)
        ratio = lv[a] / lv[b]
        w = o.get("corr_window", 120)
        rc = ratio.pct_change().rolling(w).corr(ctx.change(o["series"], lv[o["series"]]))
        out.append({"title": o["title"], "dates": _dates(lv.index), "ratio": _arr(ratio, 5),
                    "series": _arr(lv[o["series"]], 3), "corr": _arr(rc, 3), "window": w,
                    "ratioName": f"{a}/{b}", "seriesName": ctx.label(o["series"])})
    return out


TF_RULE = {"D": None, "W": "W-FRI", "M": "M"}


def _bars(df: pd.DataFrame, rule: str | None) -> list:
    """[날짜, 시가, 고가, 저가, 종가, 거래량] 목록. rule 이 W/M 이면 주봉·월봉 (날짜는 그 주·달의 첫 거래일)."""
    df = technical.resample(df, rule)
    return [[d.strftime("%Y-%m-%d"), _num(o, 2), _num(h, 2), _num(l, 2), _num(c, 2), int(v) if v == v else 0]
            for d, o, h, l, c, v in zip(df.index, df.Open, df.High, df.Low, df.Close, df.Volume)]


def _per_bar(s: pd.Series, daily_index: pd.DatetimeIndex, rule, start=None) -> list:
    """일간 계열을 봉에 맞춘다 (주봉·월봉은 그 기간 마지막 값)."""
    s = s.reindex(daily_index.union(s.index)).ffill(limit=5).reindex(daily_index)
    if rule:
        per = daily_index.to_period(rule)
        v = s.groupby(per).last()
        v.index = pd.DatetimeIndex(daily_index.to_series().groupby(per).first().values)
        s = v
    if start is not None:
        s = s[s.index >= start]
    return _arr(s, 3)


def _marks(f: pd.DataFrame, daily_index, rule, start) -> list:
    """차트에 찍을 신호: 과매도·공포·과열·골든/데드크로스·하락 단계 도달 (붙어 있는 날은 첫날만)."""
    defs = [
        (f.rsi < 30, 10, "belowBar", "arrowUp", "buy", "RSI<30"),
        (f.fg < 25, 21, "belowBar", "circle", "buy", "공포"),
        ((f.fg > 75) & (f.rsi > 70), 21, "aboveBar", "circle", "caution", "과열"),
        (f.gc, 30, "belowBar", "arrowUp", "info", "GC"),
        (f.dc, 30, "aboveBar", "arrowDown", "info", "DC"),
    ]
    for th in (0.10, 0.20, 0.30):
        defs.append(((f.dd <= -th) & (f.dd.shift(1) > -th), 60, "belowBar", "square", "buy", f"−{th * 100:.0f}%"))
    per = daily_index.to_period(rule) if rule else None
    first = daily_index.to_series().groupby(per).first() if rule else None
    out, seen = [], set()
    ev = []
    for mask, gap, pos, shape, kind, text in defs:
        ep = signals.episodes(mask.fillna(False).astype(bool), gap)
        ev += [(d, pos, shape, kind, text) for d in ep[ep].index]
    for d, pos, shape, kind, text in sorted(ev, key=lambda x: x[0]):
        if rule:
            d = first.get(pd.Period(d, per.freq))
            if d is None:
                continue
        if start is not None and d < start:
            continue
        if (d, text) in seen:
            continue
        seen.add((d, text))
        out.append({"time": d.strftime("%Y-%m-%d"), "position": pos, "shape": shape, "kind": kind, "text": text})
    return out


def _event_marks(events, daily_index, rule, start) -> list:
    """(날짜, 위치, 모양, 종류, 글자) 목록 → 봉 날짜에 맞춘 표시. 주봉·월봉은 그 기간 첫 거래일."""
    per = daily_index.to_period(rule) if rule else None
    first = daily_index.to_series().groupby(per).first() if rule else None
    out, seen = [], set()
    for d, pos, shape, kind, text in sorted(events, key=lambda x: x[0]):
        if rule:
            d = first.get(pd.Period(d, per.freq))
            if d is None:
                continue
        if start is not None and d < start:
            continue
        if (d, text) in seen:
            continue
        seen.add((d, text))
        out.append({"time": d.strftime("%Y-%m-%d"), "position": pos, "shape": shape, "kind": kind, "text": text})
    return out


def _verdict_events(t: str, f: pd.DataFrame) -> list:
    """판정 신호: 200일선 띠 국면 전환, (1배 주식) 방어 구간 켜짐·해제. 그 종가로 상태가 정해진 날(다음 거래일부터 적용,
    오늘의 판단·판정 기록과 같은 날)에 찍는다."""
    ev = []
    up = f.up_next.astype(bool)
    flip = up.ne(up.shift()) & up.shift().notna()
    base = signals.BASE.get(t, t)
    for d in up.index[flip]:
        if up[d]:
            ev.append((d, "belowBar", "arrowUp", "buy", f"{base} 상승 국면"))
        else:
            ev.append((d, "aboveBar", "arrowDown", "caution", f"{base} 하락 국면"))
    if t in ("SPY", "QQQ", "SCHD"):
        dfn = f.defense_next.astype(bool)
        fl = dfn.ne(dfn.shift()) & dfn.shift().notna()
        for d in dfn.index[fl]:
            ev.append((d, "aboveBar", "square", "hot" if dfn[d] else "info", "방어 구간" if dfn[d] else "방어 해제"))
    return ev


def _guide(ctx, t: str, df: pd.DataFrame, f, di, start) -> dict:
    """판정선: 일봉 = 200일선 ±2% (판정과 같은 배당 포함 가격으로 계산해 차트 가격에 맞춤), 주봉 = 40주선, 월봉 = 10개월선.
    2배 상품은 기초지수 기준이라 차트에 그리지 않는다."""
    if t in signals.BASE or not ctx.has(t):
        return {}
    adj = ctx.level(t).reindex(di).ffill()
    ratio = df.Close / adj
    out = {}
    if f is not None:
        mid = f.ma200.reindex(di) * ratio
        out["D"] = {"name": "200일선 ±2% 띠", "mid": _per_bar(mid.dropna(), di, None, start),
                    "hi": _per_bar((mid * 1.02).dropna(), di, None, start), "lo": _per_bar((mid * 0.98).dropna(), di, None, start)}
    wk = technical.resample(df, "W-FRI")
    out["W"] = {"name": "40주선 (약 200일)", "mid": _arr(wk.Close.rolling(40).mean(), 2)}
    me = adj.resample("ME").last()
    r_me = df.Close.resample("ME").last() / me
    ma10 = me.rolling(10).mean() * r_me
    ma10.index = ma10.index.to_period("M")                      # 월말이 주말이어도 그 달에 붙도록 달 단위로 맞춤
    bars_m = technical.resample(df, "M").index.to_period("M")
    out["M"] = {"name": "10개월선 (방어 구간 조건)", "mid": _arr(ma10.reindex(bars_m), 2)}
    return out


def candle_data(ctx, ta=None, frames=None, m=None, daily_years=5) -> dict:
    """캔들 차트 데이터 (candles.json). 일봉은 최근 daily_years년.
    봉마다 아래 칸 보조지표, 분석 선(채널·추세선·지지저항), 판정선, 판정 신호·기타 신호 표시."""
    out = {}
    for t, df in ctx.ohlc.items():
        di = df.index
        start = di[-1] - pd.DateOffset(years=daily_years)
        o = {"D": _bars(df[di >= start], None), "W": _bars(df, "W-FRI"), "M": _bars(df, "M"),
             "ind": {}, "ta": {}, "marks": {}, "vmarks": {}, "guide": {}}
        series = {}
        if m is not None:
            series.update({"fg": m["fg"], "vix": m["vix"], "sbc": m["sbc"], "sahm": m["sahm"], "term": m["term"], "credit": m["credit"]})
        f = (frames or {}).get(t)
        if ctx.has(t):
            lv = ctx.level(t)
            series["dd"] = (lv / lv.cummax() - 1) * 100
            series["vol"] = lv.pct_change().rolling(20).std() * np.sqrt(252) * 100
            if t != "SPY" and ctx.has("SPY"):
                rr = (lv / ctx.level("SPY").reindex(lv.index).ffill()).dropna()
                series["rel"] = rr / rr.iloc[0] * 100
        if f is not None:
            series["d200"] = (f.base / f.ma200 - 1) * 100   # 2배 상품은 기초지수 기준
        guide = _guide(ctx, t, df, f, di, start)
        vev = _verdict_events(t, f) if f is not None else []
        for tf, rule in TF_RULE.items():
            st = start if tf == "D" else None
            o["ind"][tf] = {k: _per_bar(v.dropna(), di, rule, st) for k, v in series.items()
                            if isinstance(v, pd.Series) and v.notna().any()}
            tt = (ta or {}).get(t, {}).get("tfs", {}).get(tf)
            if tt:
                o["ta"][tf] = tt.get("overlay", {})
            if f is not None:
                o["marks"][tf] = _marks(f.reindex(di), di, rule, st)
                o["vmarks"][tf] = _event_marks(vev, di, rule, st)
            if tf in guide:
                o["guide"][tf] = guide[tf]
        out[t] = o
    return out


def ta_data(ctx):
    """상품별 월봉→주봉→일봉 분석. 패턴의 과거 성적은 주식형(SPY·QQQ·SCHD)을 합쳐서, TLT는 따로 잰다."""
    eq = {t: ctx.ohlc[t] for t in ("SPY", "QQQ", "SCHD") if t in ctx.ohlc}
    ps_eq = {tf: technical.pattern_stats(eq, tf) for tf in ("W", "D")} if eq else {}
    ps_tlt = {tf: technical.pattern_stats({"TLT": ctx.ohlc["TLT"]}, tf) for tf in ("W", "D")} if "TLT" in ctx.ohlc else {}
    out = {}
    for t, df in ctx.ohlc.items():
        r = technical.top_down(df, ps_tlt if t == "TLT" else ps_eq)
        if r:
            out[t] = r
    return out, {"주식형 (SPY·QQQ·SCHD 합산)": ps_eq, "TLT": ps_tlt}


def _strip_overlay(ta: dict) -> dict:
    return {t: {**v, "tfs": {tf: {k: x for k, x in d.items() if k != "overlay"} for tf, d in v["tfs"].items()}}
            for t, v in ta.items()}


FG_BANDS = [(25, "극단적 공포", "fear2"), (45, "공포", "fear1"), (56, "중립", "mid"), (76, "탐욕", "greed1"), (101, "극단적 탐욕", "greed2")]
FG_KO = {"extreme fear": "극단적 공포", "fear": "공포", "neutral": "중립", "greed": "탐욕", "extreme greed": "극단적 탐욕"}


def fg_band(v: float) -> tuple[str, str]:
    """CNN 구간: 0–24 극단적 공포, 25–44 공포, 45–55 중립, 56–75 탐욕, 76–100 극단적 탐욕."""
    for hi, name, tone in FG_BANDS:
        if v < hi:
            return name, tone
    return FG_BANDS[-1][1], FG_BANDS[-1][2]


def fg_data(ctx) -> dict | None:
    """공포탐욕지수: CNN 값(공개 모음 2011~2023 + oanor 최근 1년, 캐시에 누적)과 직접 계산값.
    CNN 값이 최근 10일 안에 있으면 그것을, 아니면 직접 계산값을 머리 숫자로 쓴다."""
    from .indicators import fg_replica_parts
    has_cnn, has_rep = ctx.has("FEAR_GREED"), ctx.has("FG_REPLICA")
    if not (has_cnn or has_rep):
        return None
    cnn = ctx.level("FEAR_GREED") if has_cnn else pd.Series(dtype=float)
    rep = ctx.level("FG_REPLICA") if has_rep else pd.Series(dtype=float)
    today = max(s.index[-1] for s in (cnn, rep) if len(s))
    fresh = has_cnn and (today - cnn.index[-1]).days <= 10
    s = cnn if fresh else rep
    last = s.index[-1]

    def ago(days):
        target = last - pd.Timedelta(days=days)
        p = s.loc[:target]
        return round(float(p.iloc[-1]), 1) if len(p) and (target - p.index[-1]).days < 7 else None  # 빈 구간이면 없음

    name, tone = fg_band(s.iloc[-1])
    parts = []
    if fresh:
        for c in ctx.fg_parts:
            pn, pt = fg_band(c["score"])
            parts.append({"label": c["label"], "score": round(c["score"], 1), "rating": FG_KO.get(c["rating"], pn), "tone": pt})
    else:
        for lab, ps in fg_replica_parts(ctx).items():
            ps = ps.dropna()
            if len(ps):
                pn, pt = fg_band(ps.iloc[-1])
                parts.append({"label": lab, "score": round(float(ps.iloc[-1]), 1), "rating": pn, "tone": pt})
    # 그래프: 날짜 합집합. CNN이 빈 구간은 null 이라 선이 끊긴다
    idx = cnn.index.union(rep.index)
    rnd = lambda x: [None if pd.isna(v) else round(float(v), 1) for v in x]
    corr = mae = side = None
    both = pd.concat([cnn, rep], axis=1, sort=True).dropna()
    if len(both) > 250:
        c, r = both.iloc[:, 0], both.iloc[:, 1]
        corr = round(float(c.corr(r)), 2)
        mae = round(float((c - r).abs().mean()), 1)
        side = round(float(((c < 50) == (r < 50)).mean() * 100))
    return {
        "score": round(float(s.iloc[-1]), 1), "rating": name, "tone": tone, "date": last.strftime("%Y-%m-%d"),
        "source": "CNN" if fresh else "직접 계산",
        "prev": round(float(s.iloc[-2]), 1) if len(s) > 1 else None,
        "week": ago(7), "month": ago(30), "year": ago(365),
        "parts": parts, "corr": corr, "mae": mae, "side": side,
        "cnnRange": [cnn.index[0].strftime("%Y-%m"), cnn.index[-1].strftime("%Y-%m")] if has_cnn else None,
        "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "cnn": rnd(cnn.reindex(idx)) if has_cnn else [],
        "rep": rnd(rep.reindex(idx)) if has_rep else [],
    }


def macro_table(ctx):
    rows = []
    for n in ["DGS10", "DGS2", "DGS3MO", "DFF", "BAA10Y", "BAMLH0A0HYM2", "VIX", "DXY", "OIL", "USDKRW", "FEAR_GREED"]:
        try:
            s = ctx.level(n)
        except KeyError:
            # 회사채·하이일드 스프레드는 FRED 에만 있어 서버에선 FRED_API_KEY 가 있어야 받힌다
            rows.append({"name": ctx.label(n), "value": "FRED 키 필요" if n in ("BAA10Y", "BAMLH0A0HYM2") else "자료 없음",
                         "chg": "", "date": ""})
            continue
        prev = s.loc[:s.index[-1] - pd.Timedelta(days=30)]
        if n == "FEAR_GREED":  # 0~100 점수라 % 가 아니라 '점'
            chg = f"{(s.iloc[-1] - prev.iloc[-1]):+.0f}점" if len(prev) else ""
            val = f"{s.iloc[-1]:.0f}"
        elif n in ctx.diff_series:
            chg = f"{(s.iloc[-1] - prev.iloc[-1]):+.2f}%p" if len(prev) else ""
            val = f"{s.iloc[-1]:.2f}%"
        else:
            chg = f"{(s.iloc[-1] / prev.iloc[-1] - 1) * 100:+.1f}%" if len(prev) else ""
            val = f"{s.iloc[-1]:,.2f}"
        rows.append({"name": ctx.label(n), "value": val, "chg": chg, "date": s.index[-1].strftime("%m-%d")})
    for n in ["CPIAUCSL", "PPIFIS"]:
        if ctx.has(n):
            s = monthly(ctx.level(n))
            rows.append({"name": ctx.label(n) + " 전년比", "value": f"{(s.iloc[-1] / s.iloc[-13] - 1) * 100:.1f}%",
                         "chg": f"전월 {(s.iloc[-2] / s.iloc[-14] - 1) * 100:.1f}%", "date": s.index[-1].strftime("%Y-%m")})
    if ctx.has("UNRATE"):
        s = ctx.level("UNRATE")
        rows.append({"name": ctx.label("UNRATE"), "value": f"{s.iloc[-1]:.1f}%", "chg": f"전월 {s.iloc[-2]:.1f}%",
                     "date": s.index[-1].strftime("%Y-%m")})
    return rows


def rules_view(results, rules_cfg):
    out = []
    for r in results:
        lots = [{"tier": f"−{l['drawdown'] * 100:.0f}%", "date": l["date"].strftime("%Y-%m-%d"), "deploy": l["deploy"],
                 "ret": f"{l['ret'] * 100:+.1f}%", "exit": l["ret"] >= rules_cfg["exit_gain"]} for l in r["lots"]]
        nxt = r["next"]
        out.append({
            "index": r["index"], "lev": r["lev"], "dd": f"{r['dd'] * 100:.1f}%",
            "minDd": f"{r['min_dd'] * 100:.1f}%", "peak": f"{r['peak']:,.2f}",
            "peakDate": r["peak_date"].strftime("%Y-%m-%d"), "deployed": r["deployed"],
            "next": (f"−{nxt['drawdown'] * 100:.0f}% (가격 {r['next_price']:,.2f}, 대기자금 {nxt['deploy']}%)" if nxt else "마지막 단계 도달"),
            "lots": lots, "recovered": r["recovered_today"],
        })
    return {"items": out, "cap": rules_cfg["leverage_cap_pct"], "exitGain": int(rules_cfg["exit_gain"] * 100),
            "tiers": [{"dd": int(t["drawdown"] * 100), "deploy": t["deploy"]} for t in rules_cfg["tiers"]]}


def _safe(name, fn, default):
    """한 섹션이 실패해도 페이지 전체는 만든다."""
    try:
        return fn()
    except Exception as e:
        print(f"[경고] {name} 섹션 생성 실패: {e!r}")
        return default


def build(ctx, cards, rule_results, rules_cfg, ind_cfg, messages, out_path: Path, wanted=(), pre=None):
    """pre: run.py 에서 미리 계산한 (기술적 분석, 패턴 성적, 판정, 상품별 값, 시장 값). 없으면 여기서 계산."""
    empty_corr = {"names": {}, "unit": {}, "daily": {"dates": [], "v": {}}, "weekly": {"dates": [], "v": {}}}
    if pre is None:
        ta, pstats = _safe("기술적 분석", lambda: ta_data(ctx), ({}, {}))
        judge, frames, m = _safe("종합 판단", lambda: signals.build_all(ctx, ta), (None, {}, None))
    else:
        ta, pstats, judge, frames, m = pre
    payload = {
        "updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
        "asof": ctx.level("SPY").index[-1].strftime("%Y-%m-%d"),
        "products": ctx.products,
        "candleTickers": list(ctx.ohlc),
        "colors": {"light": COLORS_LIGHT, "dark": COLORS_DARK},
        "missing": [ctx.label(n) for n in wanted if not ctx.has(n)],
        "cards": cards,
        "rules": rules_view(rule_results, rules_cfg),
        "macro": _safe("거시지표 표", lambda: macro_table(ctx), []),
        "fg": _safe("공포탐욕지수", lambda: fg_data(ctx), None),
        "overlay": _safe("겹쳐보기", lambda: overlay_data(ctx), {"dates": [], "series": {}, "fx": []}),
        "corr": _safe("상관관계", lambda: corr_data(ctx, ind_cfg["corr_series"]), empty_corr),
        "heat": _safe("히트맵", lambda: heat_data(ctx, ind_cfg["corr_series"]), {"labels": [], "periods": {}}),
        "ratios": _safe("비율 차트", lambda: ratio_data(ctx, ind_cfg["ratios"]), []),
        "overlays": _safe("겹침 차트", lambda: overlay_series_data(ctx, ind_cfg.get("overlays", [])), []),
        "messages": messages,
        "judge": judge,
        "ta": _strip_overlay(ta) if ta else {},
        "pstats": pstats,
    }
    js = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    candles = _safe("캔들 차트", lambda: candle_data(ctx, ta, frames, m), {})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    (out_path.parent / "candles.json").write_text(json.dumps(candles, separators=(",", ":")), encoding="utf-8")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", js)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    # PWA 파일(설치 정보·오프라인·아이콘)을 페이지 옆에 복사
    for f in STATIC.iterdir():
        shutil.copyfile(f, out_path.parent / f.name)
    return out_path
