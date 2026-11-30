"""데이터 받기: yfinance(가격), FRED(금리·물가), CNN 공포탐욕지수.

받기에 실패하면 data/cache 의 마지막 파일로 계속 동작한다.
"""
from __future__ import annotations

import io
import json
import os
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
    return df.dropna(how="all")


def fetch_fred(series_id: str) -> pd.DataFrame:
    """FRED_API_KEY 가 있으면 공식 API, 없으면 CSV 내려받기. 둘 다 재시도."""
    key = os.environ.get("FRED_API_KEY")
    if key:
        js = json.loads(_get("https://api.stlouisfed.org/fred/series/observations?"
                             + urllib.parse.urlencode({"series_id": series_id, "api_key": key, "file_type": "json"}),
                             timeout=60, tries=3))
        s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in js["observations"]})
    else:
        raw = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", timeout=90, tries=3)
        d = pd.read_csv(io.StringIO(raw), index_col=0, parse_dates=True)
        s = d.iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    return s.to_frame(series_id)


def fetch_fear_greed() -> pd.DataFrame:
    """CNN 공포탐욕지수 일간 이력. 공식 API가 아니라서 끊길 수 있다."""
    js = json.loads(_get("https://production.dataviz.cnn.io/index/fearandgreed/graphdata/2020-09-01"))
    pts = js["fear_and_greed_historical"]["data"]
    s = pd.Series({pd.to_datetime(p["x"], unit="ms").normalize(): float(p["y"]) for p in pts})
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.to_frame("FEAR_GREED")


@dataclass
class Ctx:
    """계산에 필요한 데이터 묶음."""

    prices: pd.DataFrame  # 상품 + 시장 지표, 일간, 달러
    fred: dict[str, pd.Series]
    labels: dict[str, str] = field(default_factory=dict)
    diff_series: set[str] = field(default_factory=set)
    products: list[str] = field(default_factory=list)
    rules: dict = field(default_factory=dict)  # config/rules.yaml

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
    if not fg.empty:
        fred["FEAR_GREED"] = fg.iloc[:, 0]
    labels = {t: t for t in cfg["products"]} | dict(cfg["fred"]) | dict(cfg.get("labels", {}))
    return Ctx(prices=prices, fred=fred, labels=labels, diff_series=set(cfg.get("diff_series", [])),
               products=list(cfg["products"]))
