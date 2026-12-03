"""기술적 분석: 월봉 → 주봉 → 일봉 순서로 좁혀 보기.

- 봉은 report 의 캔들 차트와 같은 방식으로 묶는다 (주봉은 금요일 마감 주, 날짜는 그 주·달의 첫 거래일).
- 판정은 그 시점까지의 자료만 쓴다. 꼭짓점(고점·저점)은 양옆 k개 봉이 지나야 확정된다.
- 가격선(추세선·채널·쐐기)은 로그 가격으로 맞춘다. 오래 오른 상품도 같은 기준으로 보기 위해서다.
규칙의 쉬운 설명은 페이지의 '규칙·근거' 탭에 있다. 숫자를 바꾸면 그 설명도 같이 고친다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 봉 종류별 설정
#   k: 꼭짓점 판정에 쓰는 양옆 봉 수 / look: 패턴·채널을 찾는 최근 봉 수
#   ma_s, ma_l: 짧은·긴 이동평균 / slope: 긴 이평이 오르는지 볼 간격 / flat: 이보다 완만하면 '평평'(로그 기울기, 봉당)
#   sr_look: 지지·저항을 찾는 봉 수 / fwd: 과거 성적을 잴 때 보는 기간(봉) / step: 과거 성적 계산 간격(봉)
TF = {
    "M": {"name": "월봉", "rule": "M", "k": 2, "look": 48, "ma_s": 5, "ma_l": 10, "slope": 3, "flat": 0.004,
          "sr_look": 120, "fwd": 3, "step": 1, "recent": 6},
    "W": {"name": "주봉", "rule": "W-FRI", "k": 3, "look": 78, "ma_s": 10, "ma_l": 40, "slope": 4, "flat": 0.0012,
          "sr_look": 156, "fwd": 13, "step": 1, "recent": 9},
    "D": {"name": "일봉", "rule": None, "k": 5, "look": 120, "ma_s": 50, "ma_l": 200, "slope": 20, "flat": 0.0003,
          "sr_look": 250, "fwd": 63, "step": 3, "recent": 15},
}

PATTERN_KO = {
    "up_channel": "상승 채널", "down_channel": "하락 채널", "range": "박스권(횡보 채널)",
    "rising_wedge": "상승 쐐기", "falling_wedge": "하락 쐐기", "sym_triangle": "대칭 삼각형",
    "asc_triangle": "상승 삼각형", "desc_triangle": "하락 삼각형", "broadening": "확산형(변동성 확대)",
    "mixed": "뚜렷한 모양 없음",
}
# 점수에는 교과서 해석이 아니라 '이 앱의 감지 기준으로 과거에 이 모양 뒤 실제로 어땠나'를 쓴다 (top_down 참고).
# 지수 ETF에서는 교과서와 반대로 움직인 모양이 많았다 (예: 상승 쐐기 아랫선 이탈 뒤 오히려 평균보다 많이 오름).
PATTERN_MEANING = {
    "up_channel": "고점과 저점이 나란히 높아지는 중. 아래 선 근처는 눌림, 위 선 근처는 단기 과열로 본다.",
    "down_channel": "고점과 저점이 나란히 낮아지는 중. 위 선을 뚫기 전까지는 하락 흐름으로 본다.",
    "range": "일정한 범위 안에서 오르내리는 중. 위·아래 선을 벗어나는 쪽으로 다음 흐름이 나오기 쉽다고 본다.",
    "rising_wedge": "오르긴 하지만 폭이 점점 좁아지는 중(힘이 빠지는 상승). 아래 선을 깨면 하락 전환 신호로 본다.",
    "falling_wedge": "내리긴 하지만 폭이 점점 좁아지는 중(파는 힘이 약해짐). 위 선을 뚫으면 상승 전환 신호로 본다.",
    "sym_triangle": "고점은 낮아지고 저점은 높아지는 중(힘겨루기). 뚫리는 방향을 따른다.",
    "asc_triangle": "고점은 같은 자리, 저점은 높아지는 중(사는 힘이 셈). 위 선 돌파를 상승 신호로 본다.",
    "desc_triangle": "저점은 같은 자리, 고점은 낮아지는 중(파는 힘이 셈). 아래 선 이탈을 하락 신호로 본다.",
    "broadening": "고점은 높아지고 저점은 낮아지는 중. 방향보다 흔들림이 커졌다는 뜻으로 본다.",
    "mixed": "추세선 두 개로 설명되는 모양이 없다.",
}


# ---------- 기본 계산
def resample(df: pd.DataFrame, rule: str | None) -> pd.DataFrame:
    """일봉 → 주봉·월봉. 날짜는 그 주·달의 첫 거래일."""
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    if not rule:
        return df.copy()
    per = df.index.to_period(rule)
    g = df.groupby(per)
    out = pd.DataFrame({"Open": g["Open"].first(), "High": g["High"].max(), "Low": g["Low"].min(),
                        "Close": g["Close"].last(), "Volume": g["Volume"].sum()})
    out.index = pd.DatetimeIndex(df.index.to_series().groupby(per).first().values)
    return out


def rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def macd(c: pd.Series):
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = m.ewm(span=9, adjust=False).mean()
    return m, sig, m - sig


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df.Close.shift(1)
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def pivots(df: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
    """양옆 k개 봉 중 가장 높은(낮은) 봉의 위치. 같은 값이 이어지면 첫 봉만."""
    hi, lo = df.High.values, df.Low.values
    rmax = df.High.rolling(2 * k + 1, center=True).max().values
    rmin = df.Low.rolling(2 * k + 1, center=True).min().values
    ph = [i for i in range(k, len(hi) - k) if hi[i] == rmax[i] and (i == 0 or hi[i - 1] != hi[i])]
    pl = [i for i in range(k, len(lo) - k) if lo[i] == rmin[i] and (i == 0 or lo[i - 1] != lo[i])]
    return np.array(ph, dtype=int), np.array(pl, dtype=int)


def _fit(x: np.ndarray, y: np.ndarray):
    """최소제곱 직선 y = a·x + b."""
    xm, ym = x.mean(), y.mean()
    vx = ((x - xm) ** 2).sum()
    a = ((x - xm) * (y - ym)).sum() / vx if vx > 0 else 0.0
    return a, ym - a * xm


def _known(piv: np.ndarray, t: int, k: int, look: int, n: int = 4) -> np.ndarray:
    """t 시점에 확정된(t-k 이전) 꼭짓점 중 최근 look 봉 안의 마지막 n개."""
    hi = np.searchsorted(piv, t - k, side="right")
    lo = np.searchsorted(piv, t - look, side="left")
    return piv[max(lo, hi - n):hi]


# ---------- 패턴 (추세선 두 개)
def pattern_at(lh: np.ndarray, ll: np.ndarray, lc: np.ndarray, ph, pl, t: int, cfg: dict) -> dict | None:
    """t 시점의 모양. 고점들을 잇는 윗선, 저점들을 잇는 아랫선의 기울기와 폭 변화로 나눈다."""
    k, look, flat = cfg["k"], cfg["look"], cfg["flat"]
    H, L = _known(ph, t, k, look), _known(pl, t, k, look)
    if len(H) < 2 or len(L) < 2:
        return None
    su, bu = _fit(H.astype(float), lh[H])
    sl, bl = _fit(L.astype(float), ll[L])
    x0 = float(min(H[0], L[0]))
    w0 = (su * x0 + bu) - (sl * x0 + bl)
    wt = (su * t + bu) - (sl * t + bl)
    if w0 <= 0 or wt <= 0:  # 두 선이 이미 만났다(삼각형 끝) → 모양 없음
        return None
    conv = wt / w0
    fu, fl = abs(su) <= flat, abs(sl) <= flat
    up_u, up_l, dn_u, dn_l = su > flat, sl > flat, su < -flat, sl < -flat
    if conv < 0.65:
        kind = ("rising_wedge" if up_u and up_l else "falling_wedge" if dn_u and dn_l else
                "sym_triangle" if dn_u and up_l else "asc_triangle" if fu and up_l else
                "desc_triangle" if dn_u and fl else "mixed")
    elif conv > 1.5:
        kind = "broadening"
    else:
        kind = ("up_channel" if up_u and up_l else "down_channel" if dn_u and dn_l else
                "range" if fu and fl else "mixed")
    up_t, lo_t = su * t + bu, sl * t + bl
    pos = (lc[t] - lo_t) / (up_t - lo_t)
    brk = "up" if lc[t] > up_t + 0.1 * wt else "down" if lc[t] < lo_t - 0.1 * wt else ""
    return {"kind": kind, "su": su, "bu": bu, "sl": sl, "bl": bl, "x0": int(x0), "pos": float(pos), "break": brk,
            "conv": float(conv)}


def reg_channel(lc: np.ndarray, t: int, look: int) -> dict | None:
    """최근 look 봉 종가(로그)에 맞춘 회귀 채널 (±2 표준편차)."""
    if t + 1 < look:
        return None
    x = np.arange(t - look + 1, t + 1, dtype=float)
    y = lc[t - look + 1:t + 1]
    a, b = _fit(x, y)
    sd = float((y - (a * x + b)).std())
    if sd <= 0:
        return None
    return {"a": a, "b": b, "sd": sd, "z": float((lc[t] - (a * t + b)) / sd), "x0": t - look + 1}


def levels(df: pd.DataFrame, ph, pl, t: int, cfg: dict) -> list[dict]:
    """지지·저항: 최근 sr_look 봉의 꼭짓점 가격을 가까운 것끼리 묶는다. 많이 닿은 자리일수록 강하다고 본다."""
    k, look = cfg["k"], cfg["sr_look"]
    pts = [(df.High.iat[i], i) for i in ph if t - look <= i <= t - k] + [(df.Low.iat[i], i) for i in pl if t - look <= i <= t - k]
    if not pts:
        return []
    a = atr(df).iat[t]
    px = df.Close.iat[t]
    tol = max(1.2 * a if a == a else 0, 0.015 * px)
    pts.sort()
    groups, cur = [], [pts[0]]
    for p in pts[1:]:
        if p[0] - cur[-1][0] <= tol:
            cur.append(p)
        else:
            groups.append(cur)
            cur = [p]
    groups.append(cur)
    out = [{"price": float(np.mean([p for p, _ in g])), "touch": len(g), "last": int(max(i for _, i in g))} for g in groups]
    return out


def divergence(df: pd.DataFrame, r: pd.Series, ph, pl, t: int, cfg: dict) -> str:
    """가격은 더 낮은 저점인데 RSI는 더 높은 저점 → 상승 다이버전스 (반대면 하락)."""
    k, rec = cfg["k"], cfg["recent"]
    L = _known(pl, t, k, cfg["look"], 2)
    H = _known(ph, t, k, cfg["look"], 2)
    if len(L) == 2 and t - L[1] <= rec and df.Low.iat[L[1]] < df.Low.iat[L[0]] and r.iat[L[1]] > r.iat[L[0]] + 2:
        return "bull"
    if len(H) == 2 and t - H[1] <= rec and df.High.iat[H[1]] > df.High.iat[H[0]] and r.iat[H[1]] < r.iat[H[0]] - 2:
        return "bear"
    return ""


# ---------- 한 봉 종류 분석
def analyze(daily: pd.DataFrame, tf: str) -> dict | None:
    cfg = TF[tf]
    df = resample(daily, cfg["rule"])
    n = len(df)
    if n < cfg["ma_l"] + cfg["slope"] + 5:
        return None
    t = n - 1
    c = df.Close
    lh, ll, lc = np.log(df.High.values), np.log(df.Low.values), np.log(c.values)
    ph, pl = pivots(df, cfg["k"])
    ma_s, ma_l = c.rolling(cfg["ma_s"]).mean(), c.rolling(cfg["ma_l"]).mean()
    r = rsi(c)
    _, _, hist = macd(c)
    slope_up = ma_l.iat[t] > ma_l.iat[t - cfg["slope"]]
    px = c.iat[t]
    reasons, score = [], 0.0

    # 1) 추세: 긴 이평 위·아래와 기울기
    if px > ma_l.iat[t] and slope_up:
        trend, tr_s = "상승", 1
        reasons.append(f"가격이 {cfg['ma_l']}봉 이평 위, 이평도 오르는 중 → 상승 추세")
    elif px < ma_l.iat[t] and not slope_up:
        trend, tr_s = "하락", -1
        reasons.append(f"가격이 {cfg['ma_l']}봉 이평 아래, 이평도 내리는 중 → 하락 추세")
    else:
        trend, tr_s = "전환·횡보", 0
        reasons.append(f"가격({'위' if px > ma_l.iat[t] else '아래'})과 {cfg['ma_l']}봉 이평 기울기({'오름' if slope_up else '내림'})가 엇갈림 → 추세 전환 중이거나 횡보")
    score += tr_s

    # 2) 구조: 고점·저점이 높아지는지
    H, L = _known(ph, t, cfg["k"], cfg["sr_look"], 2), _known(pl, t, cfg["k"], cfg["sr_look"], 2)
    structure, st_s = "판단 보류", 0
    if len(H) == 2 and len(L) == 2:
        hh, hl = df.High.iat[H[1]] > df.High.iat[H[0]], df.Low.iat[L[1]] > df.Low.iat[L[0]]
        if hh and hl:
            structure, st_s = "고점·저점 모두 높아짐", 1
        elif not hh and not hl:
            structure, st_s = "고점·저점 모두 낮아짐", -1
        else:
            structure = "고점·저점 엇갈림"
    score += st_s
    reasons.append(f"최근 두 고점·저점: {structure}")

    # 3) 힘(모멘텀): MACD 막대, RSI
    hv, hp = hist.iat[t], hist.iat[t - 1]
    mom = ("상승 힘 커지는 중" if hv > 0 and hv >= hp else "상승 힘 줄어드는 중" if hv > 0 else
           "하락 힘 줄어드는 중" if hv > hp else "하락 힘 커지는 중")
    score += 0.5 if hv > 0 and hv >= hp else -0.5 if hv < 0 and hv < hp else 0
    rv = float(r.iat[t])
    rzone = "과매수(70 이상)" if rv >= 70 else "과매도(30 이하)" if rv <= 30 else "중간"
    reasons.append(f"MACD 막대: {mom} · RSI {rv:.0f} {rzone}")

    # 4) 모양: 채널·쐐기·삼각형
    pat = pattern_at(lh, ll, lc, ph, pl, t, cfg)
    pattern = None
    if pat:
        kname = PATTERN_KO[pat["kind"]]
        if pat["break"] == "up":
            tail = "윗선을 뚫고 올라감"
        elif pat["break"] == "down":
            tail = "아랫선을 깨고 내려감"
        else:
            tail = f"두 선 사이 {pat['pos'] * 100:.0f}% 위치"
        pattern = {"kind": pat["kind"], "name": kname, "break": pat["break"], "pos": round(pat["pos"], 2),
                   "meaning": PATTERN_MEANING[pat["kind"]], "text": f"{kname} · {tail}"}
        reasons.append(f"모양: {kname} ({tail})")
    ch = reg_channel(lc, t, cfg["look"])
    channel = None
    if ch:
        yr = {"D": 252, "W": 52, "M": 12}[tf]
        slope_y = (np.exp(ch["a"] * yr) - 1) * 100
        z = ch["z"]
        where = "채널 위쪽 끝(과열 쪽)" if z > 1.5 else "채널 아래쪽 끝(눌림 쪽)" if z < -1.5 else "채널 가운데"
        channel = {"z": round(z, 2), "slope": round(float(slope_y), 1), "text": f"최근 {cfg['look']}봉 회귀 채널 기울기 연 {slope_y:+.0f}%, 지금 {where} (z {z:+.1f})"}
        reasons.append(channel["text"])

    # 5) 지지·저항, 다이버전스
    lv = levels(df, ph, pl, t, cfg)
    sup = [x for x in lv if x["price"] < px]
    res = [x for x in lv if x["price"] > px]
    support = max(sup, key=lambda x: x["price"]) if sup else None
    resist = min(res, key=lambda x: x["price"]) if res else None
    div = divergence(df, r, ph, pl, t, cfg)
    if div == "bull":
        score += 0.5
        reasons.append("상승 다이버전스: 가격은 더 낮은 저점, RSI는 더 높은 저점 (파는 힘 약해짐)")
    elif div == "bear":
        score -= 0.5
        reasons.append("하락 다이버전스: 가격은 더 높은 고점, RSI는 더 낮은 고점 (사는 힘 약해짐)")
    if support:
        reasons.append(f"가까운 지지 {support['price']:.2f} ({(support['price'] / px - 1) * 100:+.1f}%, {support['touch']}번 닿음)")
    if resist:
        reasons.append(f"가까운 저항 {resist['price']:.2f} ({(resist['price'] / px - 1) * 100:+.1f}%, {resist['touch']}번 닿음)")

    return {
        "tf": tf, "name": cfg["name"], "date": df.index[t].strftime("%Y-%m-%d"), "close": round(float(px), 2),
        "trend": trend, "trendScore": tr_s, "structure": structure, "momentum": mom, "rsi": round(rv, 1), "rsiZone": rzone,
        "pattern": pattern, "channel": channel, "divergence": div,
        "support": support and {"price": round(support["price"], 2), "touch": support["touch"]},
        "resist": resist and {"price": round(resist["price"], 2), "touch": resist["touch"]},
        "score": round(score, 1), "reasons": reasons,
        "overlay": _overlay(df, pat, ch, lv, px, cfg),
    }


def _overlay(df, pat, ch, lv, px, cfg) -> dict:
    """차트에 그릴 선: 패턴 윗선·아랫선, 회귀 채널 3줄, 지지·저항 가로선."""
    t = len(df) - 1
    d = [x.strftime("%Y-%m-%d") for x in df.index]
    out = {"lines": [], "levels": []}
    if pat:
        for nm, a, b in (("윗선", pat["su"], pat["bu"]), ("아랫선", pat["sl"], pat["bl"])):
            out["lines"].append({"name": nm, "kind": "pattern",
                                 "pts": [[d[i], round(float(np.exp(a * i + b)), 2)] for i in range(pat["x0"], t + 1)]})
    if ch:
        for nm, off in (("채널 위", 2), ("채널 중심", 0), ("채널 아래", -2)):
            out["lines"].append({"name": nm, "kind": "channel",
                                 "pts": [[d[i], round(float(np.exp(ch["a"] * i + ch["b"] + off * ch["sd"])), 2)] for i in range(ch["x0"], t + 1)]})
    near = sorted(lv, key=lambda x: abs(x["price"] / px - 1))[:4]
    out["levels"] = [{"price": round(x["price"], 2), "touch": x["touch"], "side": "지지" if x["price"] < px else "저항"} for x in near]
    return out


# ---------- 월봉 → 주봉 → 일봉 종합
WEIGHT = {"M": 2.0, "W": 1.5, "D": 1.0}


def _pattern_evidence(res: dict, pstats: dict | None):
    """지금 모양이 과거(여러 상품 합산)에 어땠는지 찾아 점수에 ±0.5 반영. 사례 12개 미만이면 반영 안 함."""
    for tf, v in res.items():
        p = v.get("pattern")
        st = (pstats or {}).get(tf)
        if not p or not st:
            continue
        row = next((r for r in st["rows"] if r["kind"] == p["kind"] and r["brk"] == p["break"]), None)
        if not row:
            continue
        diff = row["win"] - st["base"]["win"]
        unit = {"D": "거래일", "W": "주", "M": "달"}[tf]
        p["hist"] = f"과거 이 모양 뒤 {st['fwd']}{unit} 상승 확률 {row['win']}% (평소 {st['base']['win']}%), 평균 {row['mean']:+.1f}% (평소 {st['base']['mean']:+.1f}%), 사례 {row['eps']}개"
        bias = 0.0
        if row["eps"] >= 12:
            bias = 0.5 if diff >= 7 else -0.5 if diff <= -7 else 0.0
        p["bias"] = bias
        v["score"] = round(v["score"] + bias, 1)
        v["reasons"].append(p["hist"] + (" → 점수 반영 " + ("+0.5" if bias > 0 else "−0.5") if bias else " → 차이가 작아 점수엔 반영 안 함"))


def top_down(daily: pd.DataFrame, pstats: dict | None = None) -> dict | None:
    res = {tf: analyze(daily, tf) for tf in ("M", "W", "D")}
    res = {k: v for k, v in res.items() if v}
    if not res:
        return None
    _pattern_evidence(res, pstats)
    total = sum(WEIGHT[k] * v["score"] for k, v in res.items())
    label = ("강한 상승 우위" if total >= 6 else "상승 우위" if total >= 2.5 else "혼조" if total > -2.5 else
             "하락 우위" if total > -6 else "강한 하락 우위")
    M, W, Dd = res.get("M"), res.get("W"), res.get("D")
    setup = []
    big = M["trendScore"] if M else 0
    if big > 0:
        if (W and W["trendScore"] < 0) or (Dd and Dd["rsi"] <= 35):
            setup.append("큰 그림(월봉)은 상승인데 주봉·일봉이 눌린 상태 → 교과서식으로는 상승 추세 안의 조정(눌림)으로 본다.")
        elif Dd and Dd["rsi"] >= 70:
            setup.append("큰 그림은 상승이지만 일봉이 과매수 → 교과서식으로는 추세는 좋지만 단기 과열로 본다.")
        else:
            setup.append("월봉·주봉·일봉이 대체로 같은 방향(상승) → 교과서식으로는 추세가 이어지는 중으로 본다.")
    elif big < 0:
        if Dd and Dd["rsi"] >= 60:
            setup.append("큰 그림은 하락인데 일봉이 반등 중 → 교과서식으로는 하락 추세 안의 되돌림일 수 있다고 본다.")
        elif Dd and Dd["rsi"] <= 30:
            setup.append("큰 그림도 하락, 일봉은 과매도 → 교과서식으로는 아직 바닥 확인 전으로 본다.")
        else:
            setup.append("월봉부터 하락 추세 → 교과서식으로는 반전 신호(하락 쐐기 돌파, 상승 다이버전스, 이평 회복)를 기다리는 구간으로 본다.")
    else:
        setup.append("월봉 추세가 뚜렷하지 않음 → 교과서식으로는 주봉의 박스·삼각형 경계를 어느 쪽으로 벗어나는지를 본다.")
    for tf in ("W", "D"):
        p = res.get(tf, {}) and res[tf].get("pattern")
        if p:
            extra = f" ({p['hist']})" if p.get("hist") else ""
            setup.append(f"{TF[tf]['name']} 모양: {p['text']}. 교과서 해석: {p['meaning']}{extra}")
        if res.get(tf) and res[tf]["divergence"] == "bull":
            setup.append(f"{TF[tf]['name']} 상승 다이버전스 → 하락 힘이 약해지는 신호.")
        if res.get(tf) and res[tf]["divergence"] == "bear":
            setup.append(f"{TF[tf]['name']} 하락 다이버전스 → 상승 힘이 약해지는 신호.")
    return {"tfs": res, "total": round(total, 1), "label": label, "setup": setup}


# ---------- 과거 성적: 패턴·추세 판정 뒤 실제로 어떻게 됐나
def pattern_history(daily: pd.DataFrame, tf: str) -> pd.DataFrame:
    """t마다 그때까지의 자료로 패턴을 판정하고, fwd 봉 뒤 수익률을 기록."""
    cfg = TF[tf]
    df = resample(daily, cfg["rule"])
    lh, ll, lc = np.log(df.High.values), np.log(df.Low.values), np.log(df.Close.values)
    ph, pl = pivots(df, cfg["k"])
    c = df.Close.values
    rows = []
    for t in range(cfg["look"], len(df) - cfg["fwd"], cfg["step"]):
        p = pattern_at(lh, ll, lc, ph, pl, t, cfg)
        f = c[t + cfg["fwd"]] / c[t] - 1
        rows.append({"t": t, "kind": p["kind"] if p else "none", "break": p["break"] if p else "", "fwd": f})
    return pd.DataFrame(rows)


def pattern_stats(dailies: dict[str, pd.DataFrame], tf: str) -> dict:
    """여러 상품을 합쳐 패턴별 이후 수익률. 같은 패턴이 이어진 구간은 사례 1개로 센다."""
    frames = []
    for t, d in dailies.items():
        h = pattern_history(d, tf)
        if len(h):
            h["prod"] = t
            frames.append(h)
    if not frames:
        return {}
    h = pd.concat(frames, ignore_index=True)
    base = h["fwd"]
    out = {"fwd": TF[tf]["fwd"], "base": {"mean": round(base.mean() * 100, 1), "win": round((base > 0).mean() * 100)},
           "rows": []}
    h["key"] = h["kind"] + np.where(h["break"] == "up", "+up", np.where(h["break"] == "down", "+down", ""))
    for key, g in h.groupby("key"):
        if key.startswith("none"):
            continue
        kind, _, brk = key.partition("+")
        newep = (g["t"].diff() != TF[tf]["step"]) | (g["prod"] != g["prod"].shift())
        name = PATTERN_KO[kind] + (" · 윗선 돌파" if brk == "up" else " · 아랫선 이탈" if brk == "down" else "")
        out["rows"].append({"name": name, "kind": kind, "brk": brk, "n": int(len(g)), "eps": int(newep.sum()),
                            "mean": round(g["fwd"].mean() * 100, 1), "win": round((g["fwd"] > 0).mean() * 100)})
    out["rows"].sort(key=lambda r: -r["eps"])
    return out


# ---------- 점수의 과거 기록 (검증용): analyze()의 점수를 모든 봉에 대해 한꺼번에 계산 (모양 항목은 뺌)
def tf_score_series(daily: pd.DataFrame, tf: str) -> pd.Series:
    """봉 종류별 점수 = 추세(±1) + 구조(±1) + MACD(±0.5) + 다이버전스(±0.5). 그 봉이 끝난 날짜에 붙인다."""
    cfg = TF[tf]
    df = resample(daily, cfg["rule"])
    n, k = len(df), cfg["k"]
    c = df.Close
    ma_l = c.rolling(cfg["ma_l"]).mean()
    up = ma_l > ma_l.shift(cfg["slope"])
    tr = np.where((c > ma_l) & up, 1.0, np.where((c < ma_l) & ~up & ma_l.notna(), -1.0, 0.0))
    ph, pl = pivots(df, k)
    t = np.arange(n)
    hi, lo = df.High.values, df.Low.values

    def last_two(piv, look):
        j = np.searchsorted(piv, t - k, side="right")
        ok = j >= 2
        a = piv[np.clip(j - 2, 0, None)] if len(piv) else np.zeros(n, int)
        b = piv[np.clip(j - 1, 0, None)] if len(piv) else np.zeros(n, int)
        return ok & (a >= t - look), a, b

    okh, h1, h2 = last_two(ph, cfg["sr_look"])
    okl, l1, l2 = last_two(pl, cfg["sr_look"])
    hh, hl = hi[h2] > hi[h1], lo[l2] > lo[l1]
    st = np.where(okh & okl & hh & hl, 1.0, np.where(okh & okl & ~hh & ~hl, -1.0, 0.0))
    _, _, hist = macd(c)
    hv, hp = hist.values, hist.shift(1).values
    mom = np.where((hv > 0) & (hv >= hp), 0.5, np.where((hv < 0) & (hv < hp), -0.5, 0.0))
    r = rsi(c).values
    okl2, a, b = last_two(pl, cfg["look"])
    bull = okl2 & (t - b <= cfg["recent"]) & (lo[b] < lo[a]) & (r[b] > r[a] + 2)
    okh2, a, b = last_two(ph, cfg["look"])
    bear = okh2 & (t - b <= cfg["recent"]) & (hi[b] > hi[a]) & (r[b] < r[a] - 2)
    div = np.where(bull, 0.5, np.where(bear, -0.5, 0.0))
    score = pd.Series(tr + st + mom + div, index=df.index)
    if cfg["rule"]:  # 주봉·월봉은 그 기간 마지막 거래일에 확정
        per = daily.index.to_period(cfg["rule"])
        ends = daily.index.to_series().groupby(per).last()
        score.index = pd.DatetimeIndex(ends.values[:len(score)])
    return score


def ta_score_history(daily: pd.DataFrame) -> pd.Series:
    """일별 종합 점수 (월봉×2 + 주봉×1.5 + 일봉×1). 주봉·월봉은 끝난 봉의 점수만 쓴다(다음 날부터 앎)."""
    idx = daily.index
    d = tf_score_series(daily, "D").reindex(idx)
    w = tf_score_series(daily, "W").reindex(idx.union(tf_score_series(daily, "W").index)).ffill().reindex(idx).shift(1)
    m = tf_score_series(daily, "M").reindex(idx.union(tf_score_series(daily, "M").index)).ffill().reindex(idx).shift(1)
    return (2 * m + 1.5 * w + d).rename("ta")
