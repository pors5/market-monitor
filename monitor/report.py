"""결과 페이지(단일 HTML) 만들기. 데이터는 JSON으로 넣고 차트는 브라우저에서 Plotly로 그린다."""
from __future__ import annotations

import json
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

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
    return {"dates": _dates(df.index), "series": {t: _arr(df[t], 3) for t in ctx.products}, "fx": _arr(fx, 2)}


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


def ratio_data(ctx, pairs, years=5):
    out = []
    for a, b in pairs:
        if not (ctx.has(a) and ctx.has(b)):
            continue
        r = (ctx.level(a) / ctx.level(b)).dropna()
        ma = r.rolling(200).mean()
        cut = r.index >= r.index[-1] - pd.DateOffset(years=years)
        r, ma = r[cut], ma[cut]
        chg = (r.iloc[-1] / r.iloc[-min(len(r), 64)] - 1) * 100
        out.append({"name": f"{a}/{b}", "dates": _dates(r.index), "ratio": _arr(r, 5), "ma200": _arr(ma, 5),
                    "note": f"최근 3개월 {chg:+.1f}% · 200일선 {'위' if r.iloc[-1] > ma.iloc[-1] else '아래'}"})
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


def _bars(df: pd.DataFrame, rule: str | None) -> list:
    """[날짜, 시가, 고가, 저가, 종가, 거래량] 목록. rule 이 W/M 이면 주봉·월봉으로 묶는다.
    봉의 날짜는 그 주·달의 첫 거래일."""
    if rule:
        g = df.groupby(df.index.to_period(rule))
        df = pd.DataFrame({"Open": g["Open"].first(), "High": g["High"].max(), "Low": g["Low"].min(),
                           "Close": g["Close"].last(), "Volume": g["Volume"].sum(),
                           "date": g.apply(lambda x: x.index[0])}).set_index("date")
    return [[d.strftime("%Y-%m-%d"), _num(o, 2), _num(h, 2), _num(l, 2), _num(c, 2), int(v) if v == v else 0]
            for d, o, h, l, c, v in zip(df.index, df.Open, df.High, df.Low, df.Close, df.Volume)]


def candle_data(ctx, daily_years=5) -> dict:
    """캔들 차트 데이터 (따로 candles.json 으로 저장해 페이지를 가볍게). 일봉은 최근 daily_years년."""
    out = {}
    for t, df in ctx.ohlc.items():
        d = df[df.index >= df.index[-1] - pd.DateOffset(years=daily_years)]
        out[t] = {"D": _bars(d, None), "W": _bars(df, "W-FRI"), "M": _bars(df, "M")}
    return out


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
    for n in ["DGS10", "DGS2", "DFF", "BAMLH0A0HYM2", "VIX", "DXY", "OIL", "USDKRW", "FEAR_GREED"]:
        try:
            s = ctx.level(n)
        except KeyError:
            rows.append({"name": ctx.label(n), "value": "데이터 없음", "chg": "", "date": ""})
            continue
        prev = s.loc[:s.index[-1] - pd.Timedelta(days=30)]
        if n in ctx.diff_series:
            chg = f"{(s.iloc[-1] - prev.iloc[-1]):+.2f}%p" if len(prev) else ""
            val = f"{s.iloc[-1]:.2f}%" if n != "FEAR_GREED" else f"{s.iloc[-1]:.0f}"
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


def build(ctx, cards, rule_results, rules_cfg, ind_cfg, messages, out_path: Path, wanted=()):
    empty_corr = {"names": {}, "unit": {}, "daily": {"dates": [], "v": {}}, "weekly": {"dates": [], "v": {}}}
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
    }
    js = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    candles = _safe("캔들 차트", lambda: candle_data(ctx), {})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    (out_path.parent / "candles.json").write_text(json.dumps(candles, separators=(",", ":")), encoding="utf-8")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", js)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    # PWA 파일(설치 정보·오프라인·아이콘)을 페이지 옆에 복사
    for f in STATIC.iterdir():
        shutil.copyfile(f, out_path.parent / f.name)
    return out_path
