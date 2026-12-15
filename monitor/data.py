"""데이터 받기: yfinance(가격), FRED(금리·물가), CNN 공포탐욕지수(oanor API 경유).

받기에 실패하면 data/cache 의 마지막 파일로 계속 동작한다.
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CACHE = Path("data/cache")
UA = {"User-Agent": "Mozilla/5.0"}


def _read_cache(name: str) -> pd.DataFrame | None:
    p = CACHE / f"{name}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, index_col=0, parse_dates=True)


def _cached(name: str, fetch, max_age_h: float) -> pd.DataFrame:
    """캐시가 max_age_h 시간보다 새것이면 그대로, 아니면 새로 받는다. 실패하면 캐시."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.csv"
    if p.exists() and time.time() - p.stat().st_mtime < max_age_h * 3600:
        return _read_cache(name)
    try:
        df = fetch()
        if df is None or df.empty:
            raise ValueError("빈 데이터")
        # 지난 캐시와 합친다 (최근 몇 년만 주는 출처여도 이력이 쌓이게). 새 값이 우선이고,
        # 새로 받은 쪽이 빈 칸(이번에 한 종목만 못 받은 경우 등)이면 캐시 값을 남긴다
        old = _read_cache(name)
        if old is not None and not old.empty and list(old.columns) == list(df.columns):
            df = df.combine_first(old).reindex(columns=df.columns).sort_index()
        df.to_csv(p)
        return df
    except Exception as e:  # 네트워크·형식 오류 모두 캐시로 대체
        old = _read_cache(name)
        print(f"[경고] {name} 받기 실패 ({e}). {'캐시 사용' if old is not None else '데이터 없음'}")
        return old if old is not None else pd.DataFrame()


def _get(url: str, timeout: float = 30, tries: int = 1) -> str:
    """tries 번까지 다시 시도 (시도 사이 5초, 10초 … 쉼)."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


US_CLOSE_DONE = 16 * 60 + 30  # 뉴욕 16:30 (장 마감 16:00 뒤 종가가 자리 잡는 시간)


def drop_partial(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """미국 장중에 받으면 오늘 줄은 아직 종가가 아니라 장중 가격이다. 판정·알림은 종가 기준이므로 뺀다.
    (서머타임 때 22:45 KST 실행은 장 시작 15분 뒤라 그날 가격이 섞인다)"""
    if df.empty:
        return df
    now = now if now is not None else pd.Timestamp.now(tz="America/New_York")
    today = pd.Timestamp(now.date())
    if df.index[-1].normalize() == today and now.hour * 60 + now.minute < US_CLOSE_DONE:
        return df.iloc[:-1]
    return df


def _yahoo_once(yf, symbols: list[str], start: str) -> pd.DataFrame:
    raw = yf.download(symbols, start=start, auto_adjust=True, progress=False, threads=False)["Close"]
    return raw.to_frame(symbols[0]) if isinstance(raw, pd.Series) else raw


def fetch_yahoo(tickers: dict[str, str], start: str) -> pd.DataFrame:
    """{앱 이름: 야후 티커} -> 이름을 열로 하는 일간 종가(배당 재투자).
    한꺼번에 받은 뒤 비어 있는 종목은 하나씩 다시 받는다 (yfinance 내부 저장소 잠김 등)."""
    import yfinance as yf

    raw = _yahoo_once(yf, list(tickers.values()), start)
    for sym in tickers.values():
        if sym not in raw or raw[sym].dropna().empty:
            for k in range(3):
                time.sleep(2 * (k + 1))
                try:
                    one = _yahoo_once(yf, [sym], start)
                    if not one.iloc[:, 0].dropna().empty:
                        raw[sym] = one.iloc[:, 0]
                        break
                except Exception as e:
                    print(f"[경고] {sym} 다시 받기 실패: {e}")
    inv = {v: k for k, v in tickers.items()}
    df = raw.rename(columns=inv).reindex(columns=list(tickers))
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return drop_partial(df.dropna(how="all"))


# FRED 가 막혔을 때 쓰는 대체 출처 (키 불필요). GitHub 서버에서는 FRED 가 자주 막힌다.
#   국채 금리: 야후 금리 지수 (^TNX 10년, 2YY=F 2년, ^IRX 3개월 — FRED 와 0.01~0.1%p 안쪽, ^IRX 는 할인율이라 환산)
#   실효 기준금리: 뉴욕 연은 공개 API (EFFR = FRED DFF 와 같은 값)
#   CPI·PPI·실업률: 미국 노동통계국(BLS) API v1 (계절조정, FRED 와 같은 값, 10년씩 나눠 받음)
#   회사채·하이일드 스프레드(BAA10Y, BAMLH0A0HYM2)는 FRED 에만 있어 FRED_API_KEY 가 있어야 서버에서 받힌다
YAHOO_YIELD = {"DGS10": "^TNX", "DGS2": "2YY=F", "DGS3MO": "^IRX"}
BLS_ID = {"CPIAUCSL": "CUSR0000SA0", "PPIFIS": "WPSFD4", "UNRATE": "LNS14000000"}
BLS_FROM = 1996  # 실업률 신호(15개월 필요)와 1999년부터의 과거 기록을 위해
OFFICIAL_UA = {"User-Agent": "market-monitor personal dashboard"}
_memo: dict = {}
_lock = threading.Lock()  # FRED 계열을 동시에 받으므로 대체 출처는 한 번만 받게


def _fred_api(series_id: str, key: str) -> pd.Series:
    js = json.loads(_get("https://api.stlouisfed.org/fred/series/observations?"
                         + urllib.parse.urlencode({"series_id": series_id, "api_key": key, "file_type": "json"}),
                         timeout=60, tries=3))
    return pd.Series({pd.Timestamp(o["date"]): o["value"] for o in js["observations"]})


def _fred_csv(series_id: str) -> pd.Series:
    # GitHub 서버에서는 응답이 없을 때가 많아 짧게 한 번만 시도한다
    raw = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", timeout=20, tries=1)
    return pd.read_csv(io.StringIO(raw), index_col=0, parse_dates=True).iloc[:, 0]


def _yahoo_yield(series_id: str) -> pd.Series:
    """야후 금리 지수. ^IRX(13주 국채 할인율)는 FRED DGS3MO 와 같은 '채권 환산 수익률'로 바꾼다."""
    import yfinance as yf

    sym = YAHOO_YIELD[series_id]
    df = yf.download(sym, start="1990-01-01", progress=False, threads=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None)
    s = drop_partial(s.to_frame()).iloc[:, 0]
    if series_id == "DGS3MO":
        d = s / 100
        s = 365 * d / (360 - 91 * d) * 100
    return s


def _nyfed_effr() -> pd.Series:
    """뉴욕 연은 실효 연방기금금리(EFFR). 몇 년씩 나눠 받는다."""
    this = pd.Timestamp.now().year
    old = _read_cache("fred_DFF")
    first = max(2000, old.index[-1].year) if old is not None and not old.empty else 2000
    out = {}
    for y0 in range(first, this + 1, 5):
        url = ("https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json?"
               f"startDate={y0}-01-01&endDate={min(y0 + 4, this)}-12-31")
        js = json.loads(_get(url, timeout=30, tries=2))
        for r in js.get("refRates", []):
            out[pd.Timestamp(r["effectiveDate"])] = r["percentRate"]
    return pd.Series(out).sort_index()


def _bls(series_id: str) -> pd.Series:
    """BLS 공개 API v1 (키 없음). 세 계열을 한 번에 받는다."""
    with _lock:
        if "bls" not in _memo:
            _memo["bls"] = _bls_all()
    return _memo["bls"][BLS_ID[series_id]]


def _bls_all() -> dict:
    """캐시에 1996년부터의 기록이 없으면 10년씩 나눠 전부, 있으면 최근 3년만 받는다 (v1 은 한 번에 10년까지)."""
    this = pd.Timestamp.now().year
    old = _read_cache("fred_UNRATE")
    have_long = old is not None and not old.empty and old.index[0].year <= BLS_FROM
    windows = [(this - 2, this)] if have_long else [(y, min(y + 9, this)) for y in range(BLS_FROM, this + 1, 10)]
    out: dict = {}
    for y0, y1 in windows:
        body = json.dumps({"seriesid": list(BLS_ID.values()), "startyear": str(y0), "endyear": str(y1)}).encode()
        req = urllib.request.Request("https://api.bls.gov/publicAPI/v1/timeseries/data/", data=body,
                                     headers=OFFICIAL_UA | {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            js = json.loads(r.read().decode())
        if js.get("status") != "REQUEST_SUCCEEDED":
            raise ValueError(f"BLS: {js.get('message')}")
        for s in js["Results"]["series"]:
            part = pd.Series({pd.Timestamp(f"{d['year']}-{d['period'][1:]}-01"): d["value"]
                              for d in s["data"] if d["period"].startswith("M") and d["period"] != "M13"})
            out[s["seriesID"]] = pd.concat([out.get(s["seriesID"], pd.Series(dtype=object)), part])
    return {k: v[~v.index.duplicated(keep="last")].sort_index() for k, v in out.items()}


def fetch_fred(series_id: str) -> pd.DataFrame:
    """순서: FRED 공식 API(FRED_API_KEY 있을 때) → FRED CSV → 야후 금리·뉴욕 연은·BLS 대체 출처."""
    tried = []
    sources = []
    if os.environ.get("FRED_API_KEY"):
        sources.append(("FRED API", lambda: _fred_api(series_id, os.environ["FRED_API_KEY"])))
    sources.append(("FRED CSV", lambda: _fred_csv(series_id)))
    if series_id in YAHOO_YIELD:
        sources.append(("야후 금리", lambda: _yahoo_yield(series_id)))
    if series_id == "DFF":
        sources.append(("뉴욕 연은", _nyfed_effr))
    if series_id in BLS_ID:
        sources.append(("BLS", lambda: _bls(series_id)))
    for name, fn in sources:
        try:
            s = pd.to_numeric(fn(), errors="coerce").dropna().sort_index()
            if s.empty:
                raise ValueError("빈 데이터")
            if tried:
                print(f"[안내] {series_id}: {', '.join(tried)} 실패 → {name}에서 받음")
            return s.to_frame(series_id)
        except Exception as e:
            tried.append(f"{name}({type(e).__name__})")
    raise RuntimeError(" / ".join(tried))


def fetch_ohlc(symbol: str, start: str) -> pd.DataFrame:
    """캔들 차트용 시가·고가·저가·종가·거래량. 배당은 조정하지 않고 액면분할만 반영
    (TradingView 같은 차트 사이트의 기본 표시와 같은 가격)."""
    import yfinance as yf

    for k in range(3):
        try:
            df = yf.download(symbol, start=start, auto_adjust=False, progress=False, threads=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            if not df.empty:
                df.index = pd.to_datetime(df.index).tz_localize(None)
                return drop_partial(df)
        except Exception as e:
            print(f"[경고] {symbol} 캔들 받기 재시도 ({e})")
        time.sleep(2 * (k + 1))
    return pd.DataFrame()


OANOR = "https://api.oanor.com/stockfeargreed-api"


def _oanor(path: str) -> dict:
    """oanor 의 CNN 공포탐욕지수 API. 키는 환경변수 OANOR_API_KEY (GitHub secrets)."""
    key = os.environ.get("OANOR_API_KEY")
    if not key:
        raise RuntimeError("OANOR_API_KEY 가 없어 건너뜀")
    req = urllib.request.Request(OANOR + path, headers={"x-oanor-key": key, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["data"]


def parse_fg_history(data: dict) -> pd.DataFrame:
    s = pd.Series({pd.Timestamp(p["date"][:10]): float(p["score"]) for p in data["history"]})
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.to_frame("FEAR_GREED")


def fetch_fear_greed() -> pd.DataFrame:
    """CNN 공포탐욕지수 일간 이력 (최근 1년. 캐시와 합쳐 이력이 쌓인다)."""
    return parse_fg_history(_oanor("/v1/history?limit=365"))


# CNN 공포탐욕지수 2011년~오늘 공개 데이터셋 (GitHub whit3rabbit/fear-greed-data, MIT, 평일 매일 갱신)
FG_HIST_CSV = "https://raw.githubusercontent.com/whit3rabbit/fear-greed-data/main/fear-greed.csv"


def parse_fg_csv(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    s = pd.Series(df["Fear Greed"].astype(float).values, index=pd.to_datetime(df["Date"]))
    s = s[(s >= 0) & (s <= 100)]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.to_frame("FEAR_GREED")


def fetch_fear_greed_hist() -> pd.DataFrame:
    return parse_fg_csv(_get(FG_HIST_CSV, tries=2))


def parse_fg_parts(data: dict) -> list[dict]:
    """구성 요소. 125일선·50일선 줄은 기준선이라 본 지표와 점수가 같으므로 뺀다."""
    out = []
    for c in data.get("components", []):
        if "125-day" in c.get("label", "") or "50-day" in c.get("label", ""):
            continue
        out.append({"label": c["label"], "score": float(c["score"]), "rating": c.get("rating", "")})
    return out


def load_fg_parts(max_age_h: float) -> list[dict]:
    """구성 요소는 표 모양이 아니라 JSON 으로 캐시한다. 실패하면 마지막 캐시."""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / "fear_greed_parts.json"
    if p.exists() and time.time() - p.stat().st_mtime < max_age_h * 3600:
        return json.loads(p.read_text(encoding="utf-8"))
    try:
        parts = parse_fg_parts(_oanor("/v1/components"))
        if not parts:
            raise ValueError("빈 데이터")
        p.write_text(json.dumps(parts, ensure_ascii=False), encoding="utf-8")
        return parts
    except Exception as e:
        print(f"[경고] fear_greed_parts 받기 실패 ({e}). {'캐시 사용' if p.exists() else '데이터 없음'}")
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


KRX_GOLD_URL = "https://api.stock.naver.com/marketindex/metals/M04020000/prices"


def fetch_krx_gold(pages: int = 60) -> pd.DataFrame:
    """KRX 금현물(99.99% 1kg, 원/g) 일별 종가. 네이버 증권(공식 API 아님, 한 번에 60일씩).
    캐시가 있으면 최근 몇 쪽만 받아 합친다(_cached 가 이전 이력과 합침). 시장 개장 2014-03-24부터 있음."""
    rows = []
    for page in range(1, pages + 1):
        j = json.loads(_get(f"{KRX_GOLD_URL}?page={page}&pageSize=60", tries=2))
        if not j:
            break
        rows += [(r["localTradedAt"][:10], float(str(r["closePrice"]).replace(",", ""))) for r in j]
    df = pd.DataFrame(rows, columns=["Date", "KRX_GOLD"]).drop_duplicates("Date").set_index("Date").sort_index()
    df.index = pd.to_datetime(df.index)
    return df


def monthly(s: pd.Series) -> pd.Series:
    """월간 지표를 달력 기준으로 맞춘다. 빠진 달(예: 2025-10 셧다운)은 앞뒤 값으로 메워
    shift(12)가 정확히 12개월 전을 가리키게 한다."""
    return s.asfreq("MS").interpolate(limit_area="inside")


@dataclass
class Ctx:
    """계산에 필요한 데이터 묶음."""

    prices: pd.DataFrame  # 상품 + 시장 지표, 일간, 달러
    fred: dict[str, pd.Series]
    labels: dict[str, str] = field(default_factory=dict)
    diff_series: set[str] = field(default_factory=set)
    products: list[str] = field(default_factory=list)
    rules: dict = field(default_factory=dict)  # config/rules.yaml
    ohlc: dict = field(default_factory=dict)  # 캔들 차트용 {상품: 시가·고가·저가·종가·거래량}
    fg_parts: list = field(default_factory=list)  # 공포탐욕지수 구성 요소

    def level(self, name: str) -> pd.Series:
        """비어 있는 계열도 '없음'(KeyError)으로 다룬다. 쓰는 쪽은 KeyError 만 처리하면 된다."""
        s = None
        if name in self.prices:
            s = self.prices[name].dropna()
        elif name in self.fred:
            s = self.fred[name].dropna()
        if s is None or s.empty:
            raise KeyError(f"데이터에 없는 계열: {name}")
        return s

    def has(self, name: str) -> bool:
        try:
            self.level(name)
            return True
        except KeyError:
            return False

    def change(self, name: str, s: pd.Series | None = None) -> pd.Series:
        """금리·스프레드처럼 diff_series 에 있으면 차이, 아니면 수익률."""
        s = self.level(name) if s is None else s
        return s.diff() if name in self.diff_series else s.pct_change()

    def krw(self, name: str) -> pd.Series:
        fx = self.prices["USDKRW"].dropna()
        s = self.level(name)
        return (s * fx.reindex(s.index).ffill()).dropna()

    def label(self, name: str) -> str:
        return self.labels.get(name, name)


def load_all(cfg: dict, max_age_h: float = 3) -> Ctx:
    start = cfg["start"]
    yahoo = {t: t for t in cfg["products"]} | dict(cfg["market"])
    prices = _cached("prices", lambda: fetch_yahoo(yahoo, start), max_age_h)
    fred = {}
    # FRED 는 느릴 때가 많아 동시에 받는다 (재시도 포함해도 전체 시간이 길어지지 않게)
    with ThreadPoolExecutor(max_workers=4) as ex:
        got = dict(zip(cfg["fred"], ex.map(
            lambda sid: _cached(f"fred_{sid}", lambda: fetch_fred(sid), max_age_h), cfg["fred"])))
    for sid, df in got.items():
        if not df.empty:
            fred[sid] = df.iloc[:, 0]
    fg = _cached("fear_greed", fetch_fear_greed, max_age_h)
    fg_hist = _cached("fear_greed_hist", fetch_fear_greed_hist, max_age_h)
    parts = [d.iloc[:, 0] for d in (fg_hist, fg) if not d.empty]
    if parts:
        s = pd.concat(parts)
        fred["FEAR_GREED"] = s[~s.index.duplicated(keep="last")].sort_index()  # 겹치면 oanor 값이 우선
    fg_parts = load_fg_parts(max_age_h)
    kg = _cached("krx_gold", lambda: fetch_krx_gold(3 if (CACHE / "krx_gold.csv").exists() else 60), max_age_h)
    if not kg.empty:
        fred["KRX_GOLD"] = kg.iloc[:, 0].dropna()
    ohlc = {}
    for t in cfg["products"]:
        df = _cached(f"ohlc_{t}", lambda t=t: fetch_ohlc(t, start), max_age_h)
        if not df.empty:
            ohlc[t] = df
    labels = {t: t for t in cfg["products"]} | dict(cfg["fred"]) | dict(cfg.get("labels", {}))
    return Ctx(prices=prices, fred=fred, labels=labels, diff_series=set(cfg.get("diff_series", [])),
               products=list(cfg["products"]), ohlc=ohlc, fg_parts=fg_parts)
