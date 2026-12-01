import numpy as np
import pandas as pd
import pytest

from monitor import alerts, indicators, rules
from monitor.data import Ctx

TIERS = [{"drawdown": 0.10, "deploy": 15}, {"drawdown": 0.20, "deploy": 25},
         {"drawdown": 0.30, "deploy": 30}, {"drawdown": 0.40, "deploy": 30}]
RULES = {"indexes": {"IDX": "LEV"}, "tiers": TIERS, "leverage_cap_pct": 30, "exit_gain": 0.5}


def ser(vals, start="2020-01-01"):
    return pd.Series(vals, index=pd.bdate_range(start, periods=len(vals)), dtype=float)


def make_ctx(idx_vals, lev_vals=None, fred=None):
    idx = ser(idx_vals)
    if lev_vals is None:  # 일간 2배
        r = idx.pct_change().fillna(0)
        lev_vals = (1 + 2 * r).cumprod().values * 100
    prices = pd.DataFrame({"IDX": idx, "LEV": ser(lev_vals)})
    return Ctx(prices=prices, fred=fred or {}, rules=RULES, diff_series={"DGS10"})


def test_episode_hits_and_deployed():
    st = rules.episode_status(ser([100, 110, 100, 95, 85, 87]), TIERS)
    assert st["peak"] == 110
    assert st["peak_date"] == ser([0, 0]).index[1]
    assert [h["drawdown"] for h in st["hits"]] == [0.10, 0.20]  # 85/110 = -22.7%
    assert st["deployed"] == 40
    assert st["next"]["drawdown"] == 0.30
    assert st["next_price"] == pytest.approx(77.0)
    assert st["prev_episode_min"] is None


def test_new_high_reports_previous_episode_depth():
    st = rules.episode_status(ser([100, 80, 90, 101]), TIERS)
    assert st["hits"] == [] and st["dd"] == 0
    assert st["prev_episode_min"] == pytest.approx(-0.2)


def test_lot_returns_and_exit_gain():
    ctx = make_ctx([100, 90, 70, 100 * 0.9 * 1.0], lev_vals=[100, 80, 40, 70])
    res = rules.evaluate(ctx, RULES)[0]
    # -10% 도달일 LEV=80 → 70 (-12.5%), -30% 도달일 LEV=40 → 70 (+75%)
    rets = {l["drawdown"]: l["ret"] for l in res["lots"]}
    assert rets[0.10] == pytest.approx(-0.125)
    assert rets[0.30] == pytest.approx(0.75)
    assert [l["drawdown"] for l in res["exit_gain_hit"]] == [0.20, 0.30]


def test_alert_diff_first_run_silent_then_new_tier():
    ctx = make_ctx([100, 95])
    r1 = rules.evaluate(ctx, RULES)
    s1 = alerts.build_state(ctx, r1, [])
    assert alerts.diff(None, s1, ctx, r1, RULES) == []
    ctx2 = make_ctx([100, 95, 88])
    r2 = rules.evaluate(ctx2, RULES)
    msgs = alerts.diff(s1, alerts.build_state(ctx2, r2, []), ctx2, r2, RULES)
    assert len(msgs) == 1 and "−10%" in msgs[0]


def test_alert_recovery_message():
    ctx = make_ctx([100, 88])
    r1 = rules.evaluate(ctx, RULES)
    s1 = alerts.build_state(ctx, r1, [])
    ctx2 = make_ctx([100, 88, 101])
    r2 = rules.evaluate(ctx2, RULES)
    msgs = alerts.diff(s1, alerts.build_state(ctx2, r2, []), ctx2, r2, RULES)
    assert any("고점 회복" in m for m in msgs)


def test_macro_alert_on_new_release():
    cpi = pd.Series(np.linspace(100, 103, 15), index=pd.date_range("2025-01-01", periods=15, freq="MS"))
    ctx = make_ctx([100, 101], fred={"CPIAUCSL": cpi.iloc[:-1]})
    r = rules.evaluate(ctx, RULES)
    s1 = alerts.build_state(ctx, r, ["CPIAUCSL"])
    ctx.fred["CPIAUCSL"] = cpi
    msgs = alerts.diff(s1, alerts.build_state(ctx, r, ["CPIAUCSL"]), ctx, r, RULES)
    assert len(msgs) == 1 and "CPIAUCSL" in msgs[0]


def test_cpi_regime_acceleration():
    vals = [100 * 1.002 ** i for i in range(12)] + [100 * 1.002 ** 11 * 1.01 ** k for k in range(1, 4)]
    cpi = pd.Series(vals, index=pd.date_range("2025-01-01", periods=15, freq="MS"))
    c = indicators.cpi_regime(make_ctx([1, 1], fred={"CPIAUCSL": cpi}), {"title": "t", "series": "CPIAUCSL"})
    assert c["status"] == "가속"


def test_leverage_efficiency_zero_for_flat_trend():
    # 매일 같은 수익률이면 일간 2배와 기초×2 차이는 복리 효과로 플러스
    idx = [100 * 1.001 ** i for i in range(300)]
    c = indicators.leverage_efficiency(make_ctx(idx), {"title": "t", "pairs": [["LEV", "IDX"]], "window": 252})
    assert c["status"] == "이득"


def test_zscore_composite_skips_missing():
    ctx = make_ctx([1] * 10)
    ctx.prices["VIX"] = ser(list(range(10)))
    c = indicators.zscore_composite(ctx, {"title": "t", "window": 6,
                                          "components": [{"series": "VIX"}, {"series": "NOPE", "sign": -1}]})
    assert "없음: NOPE" in c["detail"] and c["value"] != "-"


def test_empty_series_counts_as_missing():
    ctx = make_ctx([1, 2])
    ctx.prices["VIX"] = np.nan  # 받기 실패로 열만 있고 값이 없는 경우
    assert not ctx.has("VIX") and ctx.has("IDX")
    with pytest.raises(KeyError):
        ctx.level("VIX")


def test_report_builds_with_missing_data(tmp_path):
    from monitor import report
    n = 300
    idx = ser([100 * 1.001 ** i for i in range(n)])
    prices = pd.DataFrame({"SPY": idx, "QQQ": idx * 1.1, "SSO": idx, "QLD": idx, "USDKRW": 1300.0, "VIX": np.nan})
    ctx = Ctx(prices=prices, fred={}, products=["SPY", "QQQ"], diff_series={"DGS10"},
              rules={**RULES, "indexes": {"SPY": "SSO", "QQQ": "QLD"}})
    res = rules.evaluate(ctx, ctx.rules)
    ind = {"corr_series": ["SPY", "QQQ", "DGS10", "VIX"], "ratios": [["QQQ", "SPY"], ["SCHD", "SPY"]],
           "overlays": [{"title": "t", "ratio": ["QQQ", "SPY"], "series": "DGS10"}]}
    out = report.build(ctx, [], res, ctx.rules, ind, [], tmp_path / "index.html", ["SPY", "VIX", "DGS10"])
    html = out.read_text(encoding="utf-8")
    assert '"missing":["VIX","DGS10"]' in html
    assert (tmp_path / "manifest.webmanifest").exists()


def test_compute_all_survives_bad_card():
    out = indicators.compute_all(make_ctx([1, 2]), [{"type": "rolling_corr", "title": "x", "a": "IDX", "b": "MISSING"},
                                                    {"type": "cpi_regime", "title": "y"}])
    assert out[0]["status"] == "데이터 없음" and "MISSING" in out[0]["detail"]
    assert out[1]["status"] == "데이터 없음"


def test_monthly_fills_missing_month_for_yoy():
    from monitor.data import monthly
    idx = pd.date_range("2024-01-01", periods=24, freq="MS").delete(21)  # 한 달 빠짐
    s = monthly(pd.Series(range(23), index=idx, dtype=float))
    assert len(s) == 24 and s.index[-13] == pd.Timestamp("2023-12-01") + pd.DateOffset(months=12)


def test_fear_greed_parse_and_view(monkeypatch):
    from monitor import data, report
    hist = {"history": [{"date": "2026-01-02T00:00:00.000Z", "score": 71.2, "rating": "greed"},
                        {"date": "2026-01-05T00:00:00.000Z", "score": 20.0, "rating": "extreme fear"}]}
    csv = data.parse_fg_csv("Date,Fear Greed,Rating\n2011-01-03,68.0,greed\n2026-12-01,28.8,fear\n")
    assert csv["FEAR_GREED"].iloc[-1] == 28.8 and csv.index[-1] == pd.Timestamp("2026-12-01")
    df = data.parse_fg_history(hist)
    assert list(df["FEAR_GREED"]) == [71.2, 20.0] and df.index[0] == pd.Timestamp("2026-01-02")
    parts = data.parse_fg_parts({"components": [
        {"label": "Market Momentum (S&P 500)", "score": 51.2, "rating": "neutral"},
        {"label": "Market Momentum (S&P 125-day)", "score": 51.2, "rating": "neutral"},
        {"label": "Market Volatility (VIX 50-day)", "score": 50, "rating": "neutral"},
        {"label": "Put/Call Options", "score": 27, "rating": "fear"}]})
    assert [p["label"] for p in parts] == ["Market Momentum (S&P 500)", "Put/Call Options"]
    ctx = Ctx(prices=pd.DataFrame(), fred={"FEAR_GREED": df["FEAR_GREED"]}, fg_parts=parts)
    v = report.fg_data(ctx)
    assert v["score"] == 20.0 and v["rating"] == "극단적 공포" and v["prev"] == 71.2
    assert v["parts"][1]["rating"] == "공포"
    assert report.fg_band(55)[0] == "중립" and report.fg_band(56)[0] == "탐욕" and report.fg_band(76)[0] == "극단적 탐욕"
    # 키가 없으면 받지 않는다
    monkeypatch.delenv("OANOR_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        data.fetch_fear_greed()


def test_fg_replica_and_view_without_cnn():
    from monitor import report
    n = 800
    rng = np.random.default_rng(0)
    spy = ser(100 * np.cumprod(1 + rng.normal(0.0004, 0.01, n)))
    ief = ser(100 * np.cumprod(1 + rng.normal(0.0001, 0.003, n)))
    hyg = ser(100 * np.cumprod(1 + rng.normal(0.0002, 0.004, n)))
    vix = ser(20 + rng.normal(0, 2, n).cumsum() * 0.1)
    ctx = Ctx(prices=pd.DataFrame({"SPY": spy, "IEF": ief, "HYG": hyg, "VIX": vix}), fred={})
    r = indicators.fg_replica(ctx)
    assert r.between(0, 100).all() and len(r) > 300
    assert len(indicators.fg_replica_parts(ctx)) == 4
    ctx.fred["FG_REPLICA"] = r
    v = report.fg_data(ctx)
    assert v["source"] == "직접 계산" and v["cnn"] == [] and v["month"] is not None and len(v["parts"]) == 4


def _ohlc(close):
    c = pd.Series(close, index=pd.bdate_range("2015-01-01", periods=len(close)), dtype=float)
    return pd.DataFrame({"Open": c.shift(1).fillna(c.iloc[0]), "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1000.0})


def test_pattern_rising_wedge_and_channel():
    from monitor import technical as T
    x = np.arange(200, dtype=float)
    # 오르면서 폭이 줄어드는 지그재그 → 상승 쐐기
    wedge = np.exp(0.002 * x + (0.06 - 0.00025 * x) * np.sin(x / 4))
    df = _ohlc(wedge)
    lh, ll, lc = np.log(df.High.values), np.log(df.Low.values), np.log(df.Close.values)
    ph, pl = T.pivots(df, 5)
    p = T.pattern_at(lh, ll, lc, ph, pl, 199, T.TF["D"])
    assert p and p["kind"] == "rising_wedge"
    # 폭이 일정한 오름 → 상승 채널
    chan = np.exp(0.002 * x + 0.05 * np.sin(x / 4))
    df = _ohlc(chan)
    lh, ll, lc = np.log(df.High.values), np.log(df.Low.values), np.log(df.Close.values)
    ph, pl = T.pivots(df, 5)
    assert T.pattern_at(lh, ll, lc, ph, pl, 199, T.TF["D"])["kind"] == "up_channel"


def test_pivots_are_not_known_before_confirmation():
    from monitor import technical as T
    piv = np.array([10, 30, 50])
    assert list(T._known(piv, 52, 5, 120)) == [10, 30]   # 50번 꼭짓점은 55일에야 확정
    assert list(T._known(piv, 55, 5, 120)) == [10, 30, 50]


def test_top_down_runs_on_long_series():
    from monitor import technical as T
    rng = np.random.default_rng(1)
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, 3000))
    r = T.top_down(_ohlc(close))
    assert set(r["tfs"]) == {"M", "W", "D"} and r["label"] and r["setup"]
    assert all("overlay" in v for v in r["tfs"].values())


def test_signal_stats_and_episodes():
    from monitor import signals as S
    c = ser([100.0] * 10 + [90.0] + [100.0 + i for i in range(300)])
    mask = pd.Series(False, index=c.index)
    mask.iloc[10] = mask.iloc[11] = True
    assert S.episodes(mask).sum() == 1          # 붙어 있는 이틀은 한 사례
    f = S.fwd(c, 21)
    assert f.iloc[10] == pytest.approx(c.iloc[32] / c.iloc[11] - 1)   # 다음 날 종가에 산다
    st = S.stats(c, mask | (c.index.isin(c.index[50:60])))
    assert st["days"] == 12 and st["63"]["win"] == 100


def test_analog_judge_rule():
    from monitor import signals as S
    good = {"eps": 10, "63": {"win": 80, "bwin": 70, "mean": 6.0, "bmean": 3.0}}
    bad = {"eps": 10, "63": {"win": 60, "bwin": 70, "mean": 1.0, "bmean": 3.0}}
    few = {"eps": 3, "63": {"win": 90, "bwin": 70, "mean": 9.0, "bmean": 3.0}}
    assert S.judge(good) == "유리" and S.judge(bad) == "불리" and S.judge(few) == "자료 부족"


def test_equity_score_and_labels():
    from monitor import signals as S
    assert S.equity_score(True, 1, False, False) == 2            # 공포 + 금리 하락
    assert S.equity_score(True, 0, False, True) == 0             # QQQ 깊은 하락: 공포 점수 없음
    assert S.equity_score(False, -1, True, False) == -2          # 물가 부담 + 과열
    assert S.EQ_LABEL[1][0] == "분할 매수 우위" and S.EQ_LABEL[-1][0] == "보수적으로"


def test_tf_score_series_matches_live_analysis():
    from monitor import technical as T
    rng = np.random.default_rng(3)
    d = _ohlc(100 * np.cumprod(1 + rng.normal(0.0003, 0.012, 2500)))
    live = T.analyze(d, "D")
    hist = T.tf_score_series(d, "D")
    bias = (live["pattern"] or {}).get("bias", 0)
    assert hist.iloc[-1] == pytest.approx(live["score"] - bias)


def test_verdict_history_codes():
    from monitor import signals as S
    n = 600
    rng = np.random.default_rng(5)
    spy = ser(100 * np.cumprod(1 + rng.normal(0.0004, 0.01, n)), "2010-01-01")
    tlt = ser(100 * np.cumprod(1 + rng.normal(0.0001, 0.006, n)), "2010-01-01")
    vix = ser(np.r_[np.full(300, 18.0), np.full(300, 35.0)], "2010-01-01")   # 뒤 절반은 공포
    ctx = Ctx(prices=pd.DataFrame({"SPY": spy, "TLT": tlt, "VIX": vix}), fred={}, rules=RULES)
    m = S.market_frame(ctx)
    fr = {t: S.product_frame(ctx, t, m) for t in ("SPY", "TLT")}
    S.REPORT = S.signal_report(ctx, fr)
    v = S.verdict_history(fr, m, start="2010-01-01")
    code = v["prod"]["SPY"]["code"]
    assert len(code) == n and set(code) <= set("gny-")
    assert code[-1] == "g" and code[100] == "n"   # 공포 구간은 초록, 평소는 회색 (물가·금리 자료 없음 → 0)
    assert v["prod"]["SPY"]["dca"]["months"] > 20


def test_dca_strategies():
    from monitor import signals as S
    px = pd.Series([100.0, 50.0, 100.0], index=pd.date_range("2020-01-31", periods=3, freq="ME"))
    code = pd.Series(["y", "g", "n"], index=px.index)
    zero = pd.Series(0.0, index=px.index)
    a = S._sim(px, code, zero, "A")[0]      # 1/100+1/50+1/100 단위 → 4단위 × 100 / 3
    assert a == pytest.approx(4 / 3)
    c = S._sim(px, code, zero, "C")[0]      # 노랑 달 쉼 → 둘째 달에 2 투입(4단위) + 셋째 달 1 → 5단위
    assert c == pytest.approx(5 / 3)
