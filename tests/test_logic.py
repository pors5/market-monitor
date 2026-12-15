import numpy as np
import pandas as pd
import pytest

from monitor import alerts, indicators, rules
from monitor.data import Ctx

TIERS = [{"drawdown": 0.10, "deploy": 15}, {"drawdown": 0.20, "deploy": 25},
         {"drawdown": 0.30, "deploy": 30}, {"drawdown": 0.40, "deploy": 30}]
RULES = {"indexes": {"IDX": "LEV"}, "tiers": TIERS, "leverage_cap_pct": 30, "exit_gain": 0.5}
TIER_ALERT = {**RULES, "alert_mode": "tier"}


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
    assert alerts.diff(None, s1, ctx, r1, TIER_ALERT) == []
    ctx2 = make_ctx([100, 95, 88])
    r2 = rules.evaluate(ctx2, RULES)
    msgs = alerts.diff(s1, alerts.build_state(ctx2, r2, []), ctx2, r2, TIER_ALERT)
    assert len(msgs) == 1 and "−10%" in msgs[0]


def test_alert_recovery_message():
    ctx = make_ctx([100, 88])
    r1 = rules.evaluate(ctx, RULES)
    s1 = alerts.build_state(ctx, r1, [])
    ctx2 = make_ctx([100, 88, 101])
    r2 = rules.evaluate(ctx2, RULES)
    msgs = alerts.diff(s1, alerts.build_state(ctx2, r2, []), ctx2, r2, TIER_ALERT)
    assert any("고점 회복" in m for m in msgs)


def test_macro_alert_on_new_release():
    cpi = pd.Series(np.linspace(100, 103, 15), index=pd.date_range("2025-01-01", periods=15, freq="MS"))
    ctx = make_ctx([100, 101], fred={"CPIAUCSL": cpi.iloc[:-1]})
    r = rules.evaluate(ctx, RULES)
    s1 = alerts.build_state(ctx, r, ["CPIAUCSL"])
    ctx.fred["CPIAUCSL"] = cpi
    msgs = alerts.diff(s1, alerts.build_state(ctx, r, ["CPIAUCSL"]), ctx, r, TIER_ALERT)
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


def test_tf_score_series_matches_live_analysis():
    from monitor import technical as T
    rng = np.random.default_rng(3)
    d = _ohlc(100 * np.cumprod(1 + rng.normal(0.0003, 0.012, 2500)))
    live = T.analyze(d, "D")
    hist = T.tf_score_series(d, "D")
    bias = (live["pattern"] or {}).get("bias", 0)
    assert hist.iloc[-1] == pytest.approx(live["score"] - bias)


def test_band_state_needs_two_percent_to_flip():
    from monitor import signals as S
    px = ser([100.0] * 220 + [101.0] * 5 + [103.0] * 5 + [101.0] * 5 + [97.0] * 5)
    st = S.band_state(px)
    assert not st.iloc[224]                  # 200일선 +1%: 아직 하락(초기) 상태 유지
    assert st.iloc[226]                      # +3% 다음 날부터 상승 국면
    assert st.iloc[233]                      # +1%로 내려와도 유지
    assert not st.iloc[-1]                   # −3% 다음 날부터 하락 국면


def test_verdict_codes_new_rules():
    from monitor import signals as S
    idx = pd.bdate_range("2020-01-01", periods=4)
    f = pd.DataFrame({"close": 1.0, "up": [True, False, False, True], "defense": [False, False, True, False]}, index=idx)
    m = pd.DataFrame({"sbc": [-0.5, 0.1, 0.0, -0.1]}, index=idx)
    assert "".join(S.verdict_codes(f, m, "SPY")) == "gnyg"
    assert "".join(S.verdict_codes(f, m, "SSO")) == "gyyg"
    assert "".join(S.verdict_codes(f, m, "TLT")) == "gynn"


def test_tier_rule_simulation_deploys_and_resets():
    from monitor import signals as S
    idx = pd.bdate_range("2020-01-01", periods=6)
    px = pd.Series([100, 89, 80, 100, 101, 102], index=idx, dtype=float)
    core = px.pct_change().fillna(0)
    lev = 2 * core
    cash = pd.Series(0.0, index=idx)
    r = S._tier(core, lev, cash, px)
    eq = (1 + r).cumprod()
    # 하락 중엔 1배(80%)보다 더 빠지고(2배 몫), 회복하면 다시 같은 비율로 돌아와 이후엔 80% 주식 수익만
    assert eq.iloc[2] < 1 + 0.8 * (80 / 100 - 1) + 1e-9
    w = 0.8 * 1.01 / (0.8 * 1.01 + 0.2)     # 회복 뒤 80/20으로 맞춘 다음, 비중은 가격 따라 움직임
    assert r.iloc[5] == pytest.approx(w * (102 / 101 - 1))


def test_alert_on_verdict_change_only():
    def judge(tone, label):
        return {"combine": {"rows": [{"id": "SSO", "name": "SSO (S&P500 2배)", "tone": tone, "verdict": label, "why": ["SPY가 200일선 대비 +2.5% → 상승 국면"]}]}}
    ctx = make_ctx([100.0] * 300)
    r = rules.evaluate(ctx, RULES)
    old_style = alerts.build_state(ctx, r, [])                      # 판정 없는 옛 상태
    s1 = alerts.build_state(ctx, r, [], judge("caution", "2배 쉬는 구간"))
    assert alerts.diff(old_style, s1, ctx, r, RULES) == []          # 처음엔 기준만 저장
    assert alerts.diff(s1, s1, ctx, r, RULES) == []                 # 그대로면 알림 없음
    s2 = alerts.build_state(ctx, r, [], judge("buy", "2배 보유 구간"))
    msgs = alerts.diff(s1, s2, ctx, r, RULES)
    assert len(msgs) == 1 and "2배 쉬는 구간 → 2배 보유 구간" in msgs[0] and msgs[0].startswith("🟢")
    assert alerts.diff(s1, s2, ctx, r, TIER_ALERT) == []            # 하락 단계 모드면 판정 알림 없음


def test_quiet_product_alerts_only_green_yellow_flips():
    def st(code, label):
        tone = {"g": "buy", "n": "hold", "y": "caution"}[code]
        return alerts.build_state(ctx, r, [], {"combine": {"rows": [{"id": "TLT", "name": "TLT", "tone": tone, "verdict": label, "why": ["상관"]}]}})
    ctx = make_ctx([100.0] * 300)
    r = rules.evaluate(ctx, RULES)
    cfg = {**RULES, "alert_quiet": ["TLT"]}
    a, b, c = st("g", "방어처로 적합"), st("n", "방어 효과 애매"), st("y", "방어처로 부적합")
    assert alerts.diff(a, b, ctx, r, cfg) == []          # 초록 → 회색: 알림 없음
    assert b["verdict"]["TLT"]["strong"] == "g"          # 마지막 초록을 기억
    msgs = alerts.diff(b, c, ctx, r, cfg)                # 회색 → 노랑: 초록에서 노랑으로 바뀐 셈
    assert len(msgs) == 1 and msgs[0].startswith("🟡")


def test_sahm_signal_fills_missing_month_and_sets_defense():
    from monitor import signals as S
    months = pd.date_range("2018-01-01", periods=40, freq="MS")
    un = pd.Series([4.0] * 30 + [4.3, 4.6, 4.9, 5.2, 5.5, 5.8, 6.0, 6.2, 6.4, 6.6], index=months)
    un = un.drop(months[25])                                   # 빠진 달 (셧다운 같은 경우)
    days = pd.bdate_range("2017-01-02", "2021-06-30")
    px = pd.Series(np.r_[np.linspace(100, 150, len(days) - 120), np.linspace(150, 100, 120)], index=days)
    ctx = Ctx(prices=pd.DataFrame({"SPY": px}), fred={"UNRATE": un}, rules=RULES)
    m = S.market_frame(ctx)
    assert m.sahm.notna().iloc[-1]                             # 빠진 달이 있어도 계산됨
    assert m.sahm.iloc[-1] >= 0.5 and m.sahm_on.iloc[-1]
    f = S.product_frame(ctx, "SPY", m)
    assert f.defense.iloc[-1]                                  # 하락 + 실업률 신호 → 방어 구간
    assert not f.defense.iloc[400]                             # 오르는 중, 신호 없음


def test_gauge_cards_show_flip_price_and_defense_conditions():
    from monitor import indicators as I
    days = pd.bdate_range("2019-01-01", periods=900)
    px = pd.Series(np.r_[np.linspace(100, 160, 700), np.linspace(160, 140, 200)], index=days)
    months = pd.date_range("2018-01-01", periods=50, freq="MS")
    un = pd.Series(4.0, index=months)
    ctx = Ctx(prices=pd.DataFrame({"SPY": px}), fred={"UNRATE": un}, rules=RULES)
    g = I.regime_gauge(ctx, {"title": "SPY", "ticker": "SPY", "affects": ["SSO"]})
    assert g["tier"] == "판정" and g["value"] in ("상승 국면", "하락 국면") and g["affects"] == ["SSO"]
    assert any("전환 가격" in r[0] for r in g["rows"])
    d = I.defense_gauge(ctx, {"title": "방어", "tickers": ["SPY"]})
    assert d["value"] == "방어 구간 없음" and d["rows"][0][0] == "실업률 상승 신호"



def test_fallback_sources_are_used_when_fred_is_blocked(monkeypatch, tmp_path):
    from monitor import data
    monkeypatch.setattr(data, "CACHE", tmp_path)
    monkeypatch.setattr(data, "_memo", {})
    monkeypatch.setattr(data, "_fred_csv", lambda sid: (_ for _ in ()).throw(TimeoutError("막힘")))
    monkeypatch.setattr(data, "_yahoo_yield", lambda sid: pd.Series([4.0, 4.1], index=pd.to_datetime(["2026-01-02", "2026-01-05"])))
    monkeypatch.setattr(data, "_nyfed_effr", lambda: pd.Series([3.9], index=pd.to_datetime(["2026-01-05"])))
    assert data.fetch_fred("DGS10").iloc[-1, 0] == 4.1
    assert data.fetch_fred("DFF").iloc[-1, 0] == 3.9
    with pytest.raises(RuntimeError):
        data.fetch_fred("BAA10Y")                      # FRED 에만 있는 계열


# ---------- 주간 요약 · 고장 · 전환 예고 · 방어 조기 경보
from datetime import datetime
from zoneinfo import ZoneInfo

KST = ZoneInfo("Asia/Seoul")


def _kst(d, hour=7):
    d = pd.Timestamp(d)
    return datetime(d.year, d.month, d.day, hour, 0, tzinfo=KST)


def _watch(prev, ctx, now, products=("SPY",), judge=None):
    st = {"rules": {}, "macro": {}, "verdict": {}}
    u, r = alerts.watch(prev, st, ctx, judge, now, list(products))
    return st, u, r


def test_band_pre_alert_once_until_far_again():
    base = [100.0] * 250 + [95.0] * 20
    def ctx_with(last):
        px = ser(base + [last], start="2020-01-01")
        return Ctx(prices=pd.DataFrame({"SPY": px}), fred={}, rules=RULES), px.index[-1]
    c, d = ctx_with(100.5)                       # 하락 국면, 상승 전환 가격(약 101.5)까지 1% 남음
    s = alerts.band_now(c.level("SPY"))
    assert not s["up"] and 0 < s["left"] < alerts.NEAR
    now = _kst(d + pd.Timedelta(days=1))
    s0, _, _ = _watch({"verdict": {}}, c, now)
    s0["watch"].pop("near")                      # 이 기능이 처음 들어간 날처럼
    s1, _, r1 = _watch(s0, c, now)
    assert sum(m.startswith("⏳ SPY 상승 전환까지") for m in r1) == 1
    s2, _, r2 = _watch(s1, c, now)
    assert not any(m.startswith("⏳") for m in r2)     # 같은 접근에선 한 번만
    c_far, _ = ctx_with(90.0)                    # 기준에서 4% 넘게 멀어지면 다시 예고 가능
    s3, _, _ = _watch(s2, c_far, now)
    s4, _, r4 = _watch(s3, c, now)
    assert any(m.startswith("⏳ SPY") for m in r4)


def test_sahm_early_warning_levels():
    months = pd.date_range("2018-01-01", periods=30, freq="MS")
    def ctx_upto(vals):
        return Ctx(prices=pd.DataFrame(), fred={"UNRATE": pd.Series(vals, index=months[:len(vals)])}, rules=RULES)
    flat = [4.0] * 20
    now = _kst("2020-12-01")
    s0, _, _ = _watch({"verdict": {}}, ctx_upto(flat), now, products=())
    s1, _, r1 = _watch(s0, ctx_upto(flat + [4.4, 4.4, 4.4]), now, products=())   # 3개월 평균 +0.4
    assert any(m.startswith("⚠️ 실업률 상승 신호 +0.40") for m in r1)
    s2, _, r2 = _watch(s1, ctx_upto(flat + [4.4, 4.4, 4.4, 4.7]), now, products=())  # +0.5
    assert any(m.startswith("🚨 실업률 상승 신호") and "켜짐" in m for m in r2)
    s3, _, r3 = _watch(s2, ctx_upto(flat + [4.4, 4.4, 4.4, 4.7, 4.7]), now, products=())
    assert not any("실업률" in m for m in r3)                                   # 그대로면 조용


def test_month_end_m10_warning_once_per_month():
    days = pd.bdate_range("2019-01-01", "2021-06-28")         # 6월 마지막 주 (남은 평일 2일)
    june = days >= "2021-06-01"
    px = pd.Series(np.where(june, 0, np.linspace(100, 150, len(days))), index=days)
    px[june] = np.linspace(148, 118, june.sum())              # 6월에 급락 → 10개월선 아래로
    ctx = Ctx(prices=pd.DataFrame({"SPY": px}), fred={}, rules=RULES)
    now = _kst("2021-06-29")
    s0, _, _ = _watch({"verdict": {}}, ctx, now)
    s0["watch"]["m10_sent"] = {}
    s1, _, r1 = _watch(s0, ctx, now)
    msg = [m for m in r1 if m.startswith("📅 SPY")]
    assert len(msg) == 1 and "10개월선 아래" in msg[0] and "남은 거래일 2일" in msg[0] and "판정은 그대로" in msg[0]
    _, _, r2 = _watch(s1, ctx, now)
    assert not any(m.startswith("📅") for m in r2)


def test_weekly_summary_on_saturday_and_health():
    px = ser([100.0] * 260, start="2021-01-04")
    ctx = Ctx(prices=pd.DataFrame({"SPY": px}), fred={}, rules=RULES)
    last = px.index[-1]
    fri = _kst(last + pd.offsets.Week(weekday=4))
    sat = fri + pd.Timedelta(days=1)
    judge = {"combine": {"rows": [{"id": "SPY", "name": "SPY (S&P500)", "tone": "hold", "verdict": "보유하되 주의 (하락 국면)", "why": []}]}}
    s0, _, _ = _watch({"verdict": {}}, ctx, fri, judge=judge)
    s1, u1, r1 = _watch(s0, ctx, fri, judge=judge)
    assert not any(m.startswith("🗓") for m in r1) and u1 == []
    s2, _, r2 = _watch(s1, ctx, sat, judge=judge)
    wk = [m for m in r2 if m.startswith("🗓 주간 요약")]
    assert len(wk) == 1 and "⚪ SPY: 보유하되 주의" in wk[0]
    _, _, r3 = _watch(s2, ctx, sat, judge=judge)
    assert not any(m.startswith("🗓") for m in r3)              # 같은 주에 두 번 안 보냄
    # 고장: 판정 실패·가격 없는 상품 → 한 번 알리고, 고쳐지면 복구 알림
    s4, u4, _ = _watch(s2, ctx, sat, products=("SPY", "QQQ"), judge=None)
    assert any("판단 계산에 실패" in m for m in u4) and any("가격 없음: QQQ" in m for m in u4)
    _, u5, _ = _watch(s4, ctx, sat, products=("SPY", "QQQ"), judge=None)
    assert u5 == []
    _, u6, _ = _watch(s4, ctx, sat, judge=judge)
    assert len(u6) == 1 and u6[0].startswith("✅ 복구됨")


def test_stale_prices_detected():
    px = ser([100.0] * 30, start="2021-01-04")
    ctx = Ctx(prices=pd.DataFrame({"SPY": px}), fred={}, rules=RULES)
    probs = alerts.health(ctx, {"combine": {"rows": [1]}}, _kst(px.index[-1] + pd.Timedelta(days=8)), ["SPY"])
    assert "stale" in probs
    probs = alerts.health(ctx, {"combine": {"rows": [1]}}, _kst(px.index[-1] + pd.Timedelta(days=1)), ["SPY"])
    assert "stale" not in probs


# ---------- 2026-12-04 점검에서 고친 것들
def test_drop_partial_removes_todays_intraday_row():
    from monitor.data import drop_partial
    df = pd.DataFrame({"SPY": [1.0, 2.0, 3.0]}, index=pd.to_datetime(["2026-07-08", "2026-07-09", "2026-07-10"]))
    ny = lambda s: pd.Timestamp(s, tz="America/New_York")
    assert len(drop_partial(df, ny("2026-07-10 09:45"))) == 2      # 서머타임 밤 실행: 장 시작 15분 뒤 → 오늘 줄 뺌
    assert len(drop_partial(df, ny("2026-07-10 17:30"))) == 3      # 장 마감 뒤 → 그대로
    assert len(drop_partial(df, ny("2026-07-11 08:00"))) == 3      # 다음 날 → 그대로


def test_cache_merge_keeps_old_values_when_one_ticker_fails(tmp_path, monkeypatch):
    from monitor import data as dmod
    monkeypatch.setattr(dmod, "CACHE", tmp_path)
    idx = pd.to_datetime(["2026-01-02", "2026-01-05"])
    old = pd.DataFrame({"A": [1.0, 2.0], "B": [10.0, 20.0]}, index=idx)
    old.to_csv(tmp_path / "prices.csv")
    import os, time
    os.utime(tmp_path / "prices.csv", (time.time() - 10 * 3600,) * 2)  # 캐시가 오래돼서 새로 받게
    new = pd.DataFrame({"A": [1.5, 2.5, 3.5], "B": [np.nan] * 3}, index=pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"]))
    got = dmod._cached("prices", lambda: new, max_age_h=3)
    assert got.loc["2026-01-05", "A"] == 2.5            # 새 값이 우선
    assert got.loc["2026-01-05", "B"] == 20.0           # 이번에 못 받은 종목은 캐시 값 유지 (예전엔 빈 칸으로 덮였음)
    assert got.loc["2026-01-06", "A"] == 3.5


def test_telegram_chunks_stay_under_limit():
    msgs = ["가" * 1500, "나" * 1500, "다" * 1500, "라" * 5000]
    parts = alerts.chunk_messages(msgs, "https://example.org/", limit=3900)
    assert all(len(p) <= 3900 for p in parts)
    assert parts[-1].endswith("https://example.org/")
    joined = "".join(parts)
    assert joined.count("가") == 1500 and joined.count("다") == 1500   # 알림 하나는 쪼개지 않음
    assert alerts.chunk_messages(["짧음"], "링크") == ["짧음\n\n링크"]


def _m10_ctx(end, last_px=None):
    days = pd.bdate_range("2019-01-01", end)
    px = pd.Series(np.linspace(100, 150, len(days)), index=days)
    june = days >= "2021-06-01"
    px[june] = np.linspace(148, 118, june.sum())          # 6월에 급락 → 10개월선 아래로
    if last_px is not None:
        px.iloc[-1] = last_px
    return Ctx(prices=pd.DataFrame({"SPY": px}), fred={}, rules=RULES)


def test_month_end_m10_cancel_and_final_day():
    now = _kst("2021-06-29")
    s0, _, _ = _watch({"verdict": {}}, _m10_ctx("2021-06-28"), now)
    s0["watch"]["m10_sent"] = {}
    s1, _, r1 = _watch(s0, _m10_ctx("2021-06-28"), now)
    assert any(m.startswith("📅 SPY 이번 달을 지금 가격으로 마치면 10개월선 아래") for m in r1)
    s2, _, r2 = _watch(s1, _m10_ctx("2021-06-28", 150.0), now)       # 다시 선 위로 → 앞선 예고 취소
    assert any(m.startswith("📅 SPY 다시 10개월선 위") and "지금 가격으로는 해당 없습니다" in m for m in r2)
    _, _, r3 = _watch(s2, _m10_ctx("2021-06-28", 150.0), now)
    assert not any(m.startswith("📅") for m in r3)                    # 같은 상태면 조용
    # 마지막 거래일(6/30, 수) 종가가 나온 뒤 = 한국 7/1 아침: '이번 달·오늘'이 아니라 날짜로, 확정 문구
    s4, _, _ = _watch({"verdict": {}}, _m10_ctx("2021-06-30"), _kst("2021-07-01"))
    s4["watch"]["m10_sent"] = {}
    _, _, r5 = _watch(s4, _m10_ctx("2021-06-30"), _kst("2021-07-01"))
    assert any(m.startswith("📅 SPY 6월 마지막 거래일(06/30) 종가로 10개월선 아래 마감") for m in r5)


def test_trading_days_left_skips_month_end_holiday():
    assert alerts._bdays_left_in_month(pd.Timestamp("2021-06-28")) == 2
    assert alerts._bdays_left_in_month(pd.Timestamp("2021-06-30")) == 0
    assert alerts._bdays_left_in_month(pd.Timestamp("2027-05-27")) == 1   # 5/31(월)은 메모리얼 데이 휴장
    assert alerts._bdays_left_in_month(pd.Timestamp("2027-05-28")) == 0   # → 5/28(금)이 5월 마지막 거래일


def test_mood_name_uses_cnn_bands():
    from monitor.signals import fg_name, mood_name
    assert fg_name(29) == "공포" and fg_name(50) == "중립" and fg_name(80) == "극단적 탐욕"
    assert mood_name(29, 19, False, False) == "공포"          # 예전엔 '보통'으로 표시돼 카드 안 다른 줄과 어긋났음
    assert mood_name(20, 19, True, False) == "극단적 공포"
    assert mood_name(40, 33, True, False) == "공포 (VIX 30 초과)"
    assert mood_name(80, 12, False, True) == "과열"


def test_mood_card_reads_verdict_day_not_holiday_vix():
    import json
    days = pd.bdate_range("2023-01-02", periods=300)
    extra = days[-1] + pd.Timedelta(days=1)                 # SPY 가 없는 날(미국 휴장일 등)에 찍힌 VIX
    spy = pd.Series(np.linspace(100, 120, 300), index=days)
    vix = pd.concat([pd.Series(20.0, index=days), pd.Series([35.0], index=[extra])])
    ctx = Ctx(prices=pd.DataFrame({"SPY": spy, "VIX": vix}), fred={}, rules=RULES)
    out = json.dumps(indicators.mood_card(ctx, {"title": "심리"}), ensure_ascii=False)
    assert '"20.0"' in out and '"35.0"' not in out and "VIX 30 초과" not in out


def test_failed_telegram_keeps_previous_state_for_retry(tmp_path, monkeypatch):
    from monitor import run as runmod
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "y")
    def down(*a, **k):
        raise OSError("telegram down")
    monkeypatch.setattr(alerts.urllib.request, "urlopen", down)
    sp = tmp_path / "state.json"
    sp.write_text('{"new": 1}', encoding="utf-8")
    assert runmod.send_alerts(["🟡 SPY 바뀜"], sp, '{"old": 1}') is False
    assert sp.read_text(encoding="utf-8") == '{"old": 1}'           # 다음 실행이 같은 알림을 다시 만들어 보내게
    assert (tmp_path / "alert_failed.txt").exists()                  # 워크플로가 올린 뒤 실행을 실패로 남기게
    # 보내기 성공, 또는 텔레그램 설정 없음(로컬) → 새 기록 그대로, 표시 없음
    (tmp_path / "alert_failed.txt").unlink()
    monkeypatch.setattr(alerts.urllib.request, "urlopen", lambda *a, **k: None)
    sp.write_text('{"new": 2}', encoding="utf-8")
    assert runmod.send_alerts(["🟢 SPY"], sp, '{"old": 1}') is True
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    assert runmod.send_alerts(["🟢 SPY"], sp, '{"old": 1}') is True
    assert sp.read_text(encoding="utf-8") == '{"new": 2}' and not (tmp_path / "alert_failed.txt").exists()


# ---------- 판정 시점 (종가로 정하고 다음 거래일부터 적용) · 근거 일관성

def test_band_flip_shows_on_close_and_applies_next_day():
    from monitor import signals as S
    px = ser([100.0] * 220 + [103.0])
    raw, st = S.band_raw(px), S.band_state(px)
    assert raw.iloc[-1] and not st.iloc[-1]               # 마지막 종가로 상승 국면 → 적용은 다음 거래일부터
    f = pd.DataFrame({"up": st, "up_next": raw})
    assert "종가로 바뀜, 다음 거래일부터" in S._flip_note(f, "up")
    assert S._flip_note(f.iloc[:-1], "up") == ""


def test_m10_weekend_month_end_applies_from_next_trading_day():
    from monitor import signals as S
    days = pd.bdate_range("2019-01-01", "2020-03-31")
    n = int((days <= "2020-01-31").sum())
    px = pd.Series(np.r_[np.linspace(100, 150, n), np.full(len(days) - n, 100.0)], index=days)
    raw, st = S.m10_raw(px), S.m10_state(px)
    assert raw.iloc[0] and st.iloc[0]                            # 10개월 자료가 차기 전엔 '위'로 둠
    assert raw.loc["2020-02-27"] and not raw.loc["2020-02-28"]   # 2/29가 토요일: 2/28 종가로 확정
    assert st.loc["2020-02-28"] and not st.loc["2020-03-02"]     # 다음 거래일(3/2)부터 적용


def _sahm_ctx(end):
    days = pd.bdate_range("2019-01-01", "2021-06-30")
    n = int((days <= "2021-04-30").sum())
    px = pd.Series(np.r_[np.linspace(100, 150, n), np.linspace(150, 110, len(days) - n)], index=days)
    un = pd.Series(4.0, index=pd.date_range("2018-01-01", "2021-05-01", freq="MS"))
    un["2021-04-01"], un["2021-05-01"] = 4.6, 6.0              # 4월분 +0.20(꺼짐), 5월분 +0.87(켜짐, 6월 초 발표)
    return Ctx(prices=pd.DataFrame({"SPY": px.loc[:end]}), fred={"UNRATE": un}, rules=RULES)


def test_defense_uses_sahm_in_effect_until_month_end():
    from monitor import signals as S
    mid = _sahm_ctx("2021-06-15")                                # 5월분이 나왔지만 아직 달 중간
    d = indicators.defense_gauge(mid, {"title": "방어", "tickers": ["SPY"]})
    assert d["value"] == "방어 구간 없음" and "2021-04분" in d["rows"][0][2]
    assert d["rows"][1][0] == "최신 발표" and d["rows"][1][1] == "+0.87%p"
    assert ["아래"] == [r[1] for r in d["rows"] if r[0] == "SPY 월말 10개월선"]
    m = S.market_frame(mid)
    f = S.product_frame(mid, "SPY", m)
    assert not f.defense_next.iloc[-1] and m.sahm_next.iloc[-1] == pytest.approx(0.2)
    assert "최신 발표(2021-05분)" in S._sahm_pending(m)
    end = _sahm_ctx("2021-06-30")                                # 달의 마지막 거래일 종가 → 다음 거래일부터 5월분 반영
    d2 = indicators.defense_gauge(end, {"title": "방어", "tickers": ["SPY"]})
    assert d2["value"] == "방어 구간: SPY" and "2021-05분" in d2["rows"][0][2]
    assert not any(r[0] == "최신 발표" for r in d2["rows"])
    m2 = S.market_frame(end)
    f2 = S.product_frame(end, "SPY", m2)
    assert f2.defense_next.iloc[-1] and not f2.defense.iloc[-1]   # 6/30 종가로 정해지고 7/1부터 적용 (검증도 같은 날)
    pd.testing.assert_series_equal(m2.sahm.iloc[1:], m2.sahm_next.shift(1).iloc[1:], check_names=False)


def test_hedge_destination_rule_and_gray_tlt_zone():
    from monitor import signals as S
    assert [S.hedge_dest(v)[0] for v in (-0.5, -0.1, 0.0, 0.3, float("nan"))] == ["TLT", "TLT", "현금", "현금", "현금"]
    assert "애매" in S.hedge_dest(-0.1)[1]
    idx = pd.bdate_range("2020-01-01", periods=1)
    f = pd.DataFrame({"close": 1.0, "up": [True], "defense": [False]}, index=idx)
    assert "".join(S.verdict_codes(f, pd.DataFrame({"sbc": [-0.1]}, index=idx), "TLT")) == "n"   # 색은 회색, 피할 곳은 TLT


def test_econ_card_macro_score_matches_verdict_table():
    from monitor import signals as S
    days = pd.bdate_range("2019-01-01", "2021-06-15")
    months = pd.date_range("2018-01-01", "2021-05-01", freq="MS")
    cpi = pd.Series(100 * np.cumprod(np.where(months < "2021-01-01", 1.002, 1.006)), index=months)   # 2021년 들어 물가가 빨라짐
    y10 = pd.Series(np.where(days < "2021-01-01", 3.0, 2.0), index=days)                              # 6개월 사이 1%p 하락
    spy = pd.Series(np.linspace(100, 150, len(days)), index=days)
    ctx = Ctx(prices=pd.DataFrame({"SPY": spy}), fred={"CPIAUCSL": cpi, "DGS10": y10}, rules=RULES)
    m = S.market_frame(ctx)
    row = next(r for r in indicators.econ_card(ctx, {"title": "경기"})["rows"] if r[0] == "물가·금리 점수")
    assert row[1] == f"{int(m.macro.iloc[-1]):+d}" == "+0"      # 금리 크게 하락(+1)과 물가 부담(−1)이 함께


def test_stats_base_period_follows_signal_availability():
    from monitor import signals as S
    c = ser(np.r_[np.linspace(50, 100, 400), np.full(400, 100.0)])     # 앞 절반은 오르고 뒤 절반은 평평
    mask = pd.Series(False, index=c.index)
    mask.iloc[450:460] = True
    avail = pd.Series(c.index >= c.index[400], index=c.index)          # 신호 재료(예: 공포탐욕)는 뒤 절반만
    assert S.stats(c, mask)["63"]["bmean"] > 1
    assert S.stats(c, mask, avail)["63"]["bmean"] == 0


def test_template_script_parses(tmp_path):
    """화면 스크립트 문법 검사 (작은따옴표 문자열 안의 따옴표 실수 같은 것). node가 없으면 건너뜀."""
    import re
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node 없음")
    html = Path(indicators.__file__).with_name("template.html").read_text(encoding="utf-8")
    js = "\n;\n".join(b for b in re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S) if b.strip())
    p = tmp_path / "page.js"
    p.write_text(js, encoding="utf-8")
    r = subprocess.run([node, "--check", str(p)], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr


def test_gold_premium_and_card():
    """괴리율 = KRX ÷ (국제 금 × 환율 ÷ 31.1035) − 1. KRX 마감 시각의 국제 금은 뉴욕 전날 6 : 그날 4."""
    idx = pd.bdate_range("2020-01-01", periods=400)
    gold = pd.Series(2000.0, index=idx)
    gold.iloc[-1] = 2100.0                        # 마지막 날 뉴욕 종가만 오름
    fx = pd.Series(1300.0, index=idx)
    fair = 2000.0 * 1300 / indicators.OZ
    krx = pd.Series(fair * 1.01, index=idx)       # 평소 +1%
    krx.iloc[-1] = (0.6 * 2000 + 0.4 * 2100) * 1300 / indicators.OZ * 1.06
    ctx = Ctx(prices=pd.DataFrame({"GOLD": gold, "USDKRW": fx, "SPY": pd.Series(100.0, index=idx)}),
              fred={"KRX_GOLD": krx})
    prem = indicators.gold_premium(ctx)
    assert prem.iloc[-2] == pytest.approx(1.0, abs=1e-6)
    assert prem.iloc[-1] == pytest.approx(6.0, abs=1e-6)
    c = indicators.gold_card(ctx, {"title": "금"})
    assert c["tier"] == "판정" and c["tone"] == "hot" and "매우 비쌈" in c["status"]


def test_gold_verdict_codes():
    """금 색: 괴리율로만. 5% 이상 노랑, 아니면 초록 (국제 금 국면과 상관없음), 괴리율 자료 없으면 '-'."""
    from monitor.signals import verdict_codes
    idx = pd.bdate_range("2024-01-01", periods=3)
    f = pd.DataFrame({"close": [1.0, 1.0, 1.0, 1.0], "up_next": [True, False, False, True], "prem": [1.0, 2.0, 5.0, np.nan]},
                     index=pd.bdate_range("2024-01-01", periods=4))
    assert list(verdict_codes(f, pd.DataFrame(index=f.index), "GOLD", nxt=True)) == ["g", "g", "y", "-"]
