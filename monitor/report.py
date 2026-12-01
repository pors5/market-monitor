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


def tech_data(ctx, days=520):
    out = {}
    for t in ctx.products:
        if not ctx.has(t):
            continue
        p = ctx.level(t)
        ma20, sd20 = p.rolling(20).mean(), p.rolling(20).std()
        d = p.diff()
        up, dn = d.clip(lower=0).ewm(alpha=1 / 14).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
        rsi = 100 - 100 / (1 + up / dn)
        macd = p.ewm(span=12).mean() - p.ewm(span=26).mean()
        sig = macd.ewm(span=9).mean()
        df = pd.DataFrame({"close": p, "ma50": p.rolling(50).mean(), "ma200": p.rolling(200).mean(),
                           "bbU": ma20 + 2 * sd20, "bbL": ma20 - 2 * sd20, "rsi": rsi, "macd": macd,
                           "signal": sig, "hist": macd - sig}).iloc[-days:]
        out[t] = {"dates": _dates(df.index)} | {c: _arr(df[c], 3) for c in df.columns}
    return out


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
        "colors": {"light": COLORS_LIGHT, "dark": COLORS_DARK},
        "missing": [ctx.label(n) for n in wanted if not ctx.has(n)],
        "cards": cards,
        "rules": rules_view(rule_results, rules_cfg),
        "macro": _safe("거시지표 표", lambda: macro_table(ctx), []),
        "overlay": _safe("겹쳐보기", lambda: overlay_data(ctx), {"dates": [], "series": {}, "fx": []}),
        "tech": _safe("기술적 지표", lambda: tech_data(ctx), {}),
        "corr": _safe("상관관계", lambda: corr_data(ctx, ind_cfg["corr_series"]), empty_corr),
        "heat": _safe("히트맵", lambda: heat_data(ctx, ind_cfg["corr_series"]), {"labels": [], "periods": {}}),
        "ratios": _safe("비율 차트", lambda: ratio_data(ctx, ind_cfg["ratios"]), []),
        "overlays": _safe("겹침 차트", lambda: overlay_series_data(ctx, ind_cfg.get("overlays", [])), []),
        "messages": messages,
    }
    js = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", js)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    # PWA 파일(설치 정보·오프라인·아이콘)을 페이지 옆에 복사
    for f in STATIC.iterdir():
        shutil.copyfile(f, out_path.parent / f.name)
    return out_path
