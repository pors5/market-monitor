"""알림: 지난 실행 상태(state.json)와 비교해 새로 생긴 일만 텔레그램으로 보낸다.

처음 실행(이전 상태 없음)에는 상태만 저장하고 보내지 않는다.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, USMemorialDay

from .data import monthly


TONE_CODE = {"buy": "g", "hold": "n", "caution": "y"}
DOT = {"g": "🟢", "n": "⚪", "y": "🟡"}


def build_state(ctx, rule_results: list[dict], macro_ids: list[str], judge: dict | None = None) -> dict:
    st = {"rules": {}, "macro": {}, "verdict": {}}
    for r in ((judge or {}).get("combine") or {}).get("rows", []):
        st["verdict"][r["id"]] = {"code": TONE_CODE.get(r["tone"], "n"), "label": r["verdict"], "name": r["name"],
                                  "why": r["why"][0] if r["why"] else ""}
    for r in rule_results:
        st["rules"][r["index"]] = {
            "peak_date": str(r["peak_date"].date()),
            "hits": [h["drawdown"] for h in r["hits"]],
            "gain_hits": [h["drawdown"] for h in r["exit_gain_hit"]],
        }
    for m in macro_ids:
        if m in ctx.fred:
            st["macro"][m] = str(ctx.fred[m].index[-1].date())
    return st


def _macro_msg(ctx, m: str) -> str:
    s = monthly(ctx.fred[m])
    label = ctx.label(m)
    if m == "UNRATE":
        return f"📊 {label} {s.index[-1]:%Y-%m}: {s.iloc[-1]:.1f}% (전월 {s.iloc[-2]:.1f}%)"
    yoy = (s.iloc[-1] / s.iloc[-13] - 1) * 100
    mom = (s.iloc[-1] / s.iloc[-2] - 1) * 100
    ann3 = ((s.iloc[-1] / s.iloc[-4]) ** 4 - 1) * 100
    trend = "가속" if ann3 > yoy else "둔화"
    return f"📊 {label} {s.index[-1]:%Y-%m}: 전년比 {yoy:.1f}% · 전월比 {mom:+.2f}% · 3개월 연율 {ann3:.1f}% ({trend})"


def diff(prev: dict | None, new: dict, ctx, rule_results: list[dict], rules_cfg: dict) -> list[str]:
    if not prev:
        return []
    msgs = []
    mode = rules_cfg.get("alert_mode", "verdict")
    if mode in ("verdict", "both"):
        # 판정 색이 바뀐 상품만 (이전 상태에 판정이 없으면 이번엔 기준만 저장)
        quiet = set(rules_cfg.get("alert_quiet", []))
        for pid, cur in new.get("verdict", {}).items():
            old = prev.get("verdict", {}).get(pid)
            if pid in quiet:  # 회색은 건너뛰고 마지막 초록·노랑과 비교 (그 값을 새 상태에 남긴다)
                last = (old or {}).get("strong") or ((old or {}).get("code") if (old or {}).get("code") in ("g", "y") else None)
                cur["strong"] = cur["code"] if cur["code"] in ("g", "y") else last
                if old and last and cur["code"] in ("g", "y") and cur["code"] != last:
                    msgs.append(f"{DOT[cur['code']]} {cur['name']}: {old['label']} → {cur['label']}\n· {cur['why']}")
                continue
            if old and (old["code"] != cur["code"] or old["label"] != cur["label"]):
                msgs.append(f"{DOT[cur['code']]} {cur['name']}: {old['label']} → {cur['label']}\n· {cur['why']}")
    by_idx = {r["index"]: r for r in rule_results}
    for idx, cur in (new["rules"].items() if mode in ("tier", "both") else []):
        old = prev.get("rules", {}).get(idx)
        if old is None:
            continue
        r = by_idx[idx]
        # 새 고점: 이전 구간에 단계가 있었다면 고점 회복 = 2배 → 1배 전환 조건
        if cur["peak_date"] != old["peak_date"] and old["hits"]:
            msgs.append(f"✅ {idx} 이전 고점 회복. 규칙상 {r['lev']}(2배)를 1배로 바꿀 시점입니다.")
        same_episode = cur["peak_date"] == old["peak_date"]
        old_hits = set(old["hits"]) if same_episode else set()
        for h in r["hits"]:
            if h["drawdown"] not in old_hits:
                msgs.append(
                    f"🔻 {idx} 고점 대비 −{h['drawdown'] * 100:.0f}% 도달 (현재 {r['dd'] * 100:.1f}%). "
                    f"규칙: 대기자금 {h['deploy']}% 투입, 누적 {r['deployed']}%. 2배는 주식의 {rules_cfg['leverage_cap_pct']}% 이내."
                )
        old_gain = set(old.get("gain_hits", [])) if same_episode else set()
        for l in r["exit_gain_hit"]:
            if l["drawdown"] not in old_gain:
                msgs.append(
                    f"💰 {idx} −{l['drawdown'] * 100:.0f}% 단계에서 산 {r['lev']}가 {l['ret'] * 100:+.0f}%. "
                    f"규칙상 이 몫을 1배로 바꿀 시점입니다."
                )
    for m, d in new["macro"].items():
        if prev.get("macro", {}).get(m) not in (None, d):
            msgs.append(_macro_msg(ctx, m))
    return msgs


TG_LIMIT = 3900  # 텔레그램 메시지 한 통 최대 4096자. 넘으면 전송이 거절되므로 나눠 보낸다


def chunk_messages(msgs: list[str], tail: str = "", limit: int = TG_LIMIT) -> list[str]:
    """알림들을 한 통 limit 자 안으로 묶는다 (알림 하나는 쪼개지 않고, 너무 길면 자른다). tail 은 마지막 통 끝에."""
    out, cur = [], ""
    for m in msgs:
        m = m if len(m) <= limit else m[:limit - 1] + "…"
        if cur and len(cur) + 2 + len(m) > limit:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n\n{m}" if cur else m
    if tail:
        if cur and len(cur) + 2 + len(tail) > limit:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n\n{tail}" if cur else tail
    return out + ([cur] if cur else [])


def send_telegram(msgs: list[str], page_url: str | None = None) -> bool:
    """TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 환경변수가 없으면 화면에만 찍는다.
    False = 설정은 있는데 못 보냄(다시 보내야 함). 설정이 없어 안 보낸 것은 다시 보낼 게 없으므로 True.
    실패해도 예외를 내지 않는다: 실행이 멈추면 페이지가 안 올라간다. 다시 보내기는 run.send_alerts 가 맡는다."""
    if not msgs:
        return True
    parts = chunk_messages(msgs, page_url or "")
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[알림 미전송: 텔레그램 설정 없음]\n" + "\n\n".join(parts))
        return True
    ok = True
    for i, text in enumerate(parts, 1):
        data = urllib.parse.urlencode({"chat_id": chat, "text": text, "disable_web_page_preview": "true"}).encode()
        try:
            urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=30)
        except Exception as e:  # 토큰 오류·네트워크 등. 내용은 로그에 남긴다
            ok = False
            print(f"[경고] 텔레그램 전송 실패 ({i}/{len(parts)}): {e!r}\n{text}")
    print(f"텔레그램 알림 {len(msgs)}건, {len(parts)}통 " + ("전송" if ok else "중 일부 실패"))
    return ok


def load_state(path) -> dict | None:
    try:
        return json.loads(open(path, encoding="utf-8").read())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


# ---------- 주간 요약 · 고장 · 전환 예고 · 방어 조기 경보
# 판정 알림은 1년에 몇 번만 오므로, 조용한 게 '아무 일 없음'인지 '앱이 멈춤'인지 구분하고
# 판정이 바뀌기 전에 준비할 시간을 주는 알림들. 판정 규칙 자체는 바꾸지 않는다.

NEAR = 0.02          # 전환 기준까지 2% 안이면 예고 (카드의 '곧 바뀔 수 있음'과 같은 기준)
REARM = 0.04         # 예고한 뒤 기준에서 4% 넘게 멀어지면 다음에 다시 예고
SAHM_WARN, SAHM_ON, SAHM_RESET = 0.3, 0.5, 0.2
M10_FLIP = 0.005     # 월말 예고를 같은 달에 뒤집어 다시 보낼 때 10개월선에서 떨어져 있어야 하는 폭
STALE_BDAYS = 3      # 가격 기준일이 평일 3일 넘게 밀리면 고장으로 봄 (휴장 하루 + 아직 안 올라온 오늘 허용)
REPO_IDLE_DAYS = 45  # GitHub는 저장소 활동이 60일 없으면 예약 실행을 끈다
WEEKDAY_SUMMARY = 5  # 토요일 (한국 시각)

AFFECTS = {"SPY": "SPY 국면 · SSO 2배 · 대기자금", "QQQ": "QQQ 국면 · QLD 2배", "SCHD": "SCHD 국면"}
BAND_BASES = ("SPY", "QQQ", "SCHD")


def band_now(px) -> dict:
    """200일선 ±2% 띠: 지금 국면과 반대쪽 전환 가격까지 남은 거리 (카드와 같은 계산)."""
    from .signals import band_state
    up = bool(band_state(px).iloc[-1])
    ma = float(px.rolling(200).mean().iloc[-1])
    trig = ma * (0.98 if up else 1.02)
    last = float(px.iloc[-1])
    left = trig / last - 1                       # 상승 국면이면 음수(아래로 이만큼), 하락 국면이면 양수
    crossed = left > 0 if up else left < 0       # 오늘 종가로 이미 넘음 → 다음 거래일부터 판정이 바뀜
    return {"up": up, "dist200": last / ma - 1, "trig": trig, "left": left, "crossed": crossed}


def sahm_now(ctx) -> float | None:
    """가장 최근 발표 기준 실업률 상승 신호 (삼의 법칙)."""
    if not ctx.has("UNRATE"):
        return None
    u3 = monthly(ctx.level("UNRATE")).rolling(3).mean()
    s = (u3 - u3.shift(1).rolling(12).min()).dropna()
    return float(s.iloc[-1]) if len(s) else None


def _near_msgs(ctx, prev_w: dict, w: dict) -> list[str]:
    out, keep = [], {}
    old = prev_w.get("near", {})
    for b in BAND_BASES:
        if not ctx.has(b) or len(ctx.level(b)) < 201:
            continue
        s = band_now(ctx.level(b))
        o = old.get(b, {})
        armed = o.get("armed", True) if o.get("up") == s["up"] else True   # 국면이 바뀌면 새로 예고 가능
        near = abs(s["left"]) < NEAR or s["crossed"]
        if near and armed:
            to = "하락" if s["up"] else "상승"
            if s["crossed"]:
                head = f"⏳ {b} 오늘 종가로 {to} 전환 가격({s['trig']:,.2f})을 넘었습니다. 다음 거래일부터 판정이 바뀝니다"
            else:
                head = f"⏳ {b} {to} 전환까지 {s['left'] * 100:+.1f}% (전환 가격 {s['trig']:,.2f}, 200일선 대비 {s['dist200'] * 100:+.1f}%)"
            out.append(f"{head}\n· 바뀌는 판정: {AFFECTS[b]}")
            armed = False
        elif abs(s["left"]) > REARM:
            armed = True
        keep[b] = {"up": s["up"], "armed": armed}
    w["near"] = keep
    return out


class _MonthEndHolidays(AbstractHolidayCalendar):
    # 달의 마지막 평일이 미국 휴장일일 수 있는 휴일만 (예: 2027-05-31 메모리얼 데이). 다른 휴일은 달 끝에 오지 않는다
    rules = [GoodFriday, USMemorialDay]


def _bdays_left_in_month(d) -> int:
    """d 다음 날부터 이번 달 끝까지 남은 거래일 수. 0이면 d가 이번 달 마지막 거래일(월말 값 확정)."""
    end = d + pd.offsets.MonthEnd(0)
    days = pd.bdate_range(d + pd.Timedelta(days=1), end)
    return len(days.difference(_MonthEndHolidays().holidays(d, end)))


def _defense_msgs(ctx, prev_w: dict, w: dict) -> list[str]:
    out = []
    sv = sahm_now(ctx)
    lvl = prev_w.get("sahm_lvl", 0.0)
    if sv is not None:
        if sv >= SAHM_ON and lvl < SAHM_ON:
            out.append(f"🚨 실업률 상승 신호 {sv:+.2f}%p → 켜짐 (0.5 이상). 방어 조건 2개 중 하나입니다.\n"
                       "· 이제 SPY·QQQ·SCHD가 월말에 10개월선 아래로 마치면 그 상품은 방어 구간(노랑)이 됩니다")
            lvl = SAHM_ON
        elif sv >= SAHM_WARN and lvl < SAHM_WARN:
            out.append(f"⚠️ 실업률 상승 신호 {sv:+.2f}%p. 0.5가 되면 방어 조건 하나가 켜집니다 (지금은 판정 그대로)")
            lvl = SAHM_WARN
        elif sv < SAHM_ON and lvl >= SAHM_ON:
            out.append(f"✅ 실업률 상승 신호 {sv:+.2f}%p → 꺼짐 (0.5 미만). 방어 구간 조건이 풀렸습니다")
            lvl = SAHM_WARN
        if sv < SAHM_RESET:
            lvl = 0.0
    w["sahm_lvl"] = lvl
    on = sv is not None and sv >= SAHM_ON

    # 월말 10개월선: 이번 달 마지막 주(남은 거래일 0~4일)에, 지금 가격으로 달을 마치면 상태가 바뀔 때 알린다.
    # 같은 달에는 방향이 바뀔 때만 다시 보낸다(앞서 보낸 예고가 지금 가격으로는 해당 없어진 경우 포함).
    sent = dict(prev_w.get("m10_sent", {}))
    for b in BAND_BASES:
        if not ctx.has(b) or len(ctx.level(b)) < 230:
            continue
        px = ctx.level(b)
        d = px.index[-1]
        left = _bdays_left_in_month(d)
        if left > 4:
            continue
        me = px.resample("ME").last()            # 이번 달 칸 = 오늘 가격 (지금 가격으로 달을 마친 셈)
        ma = me.rolling(10).mean()
        if len(me) < 11 or ma.iloc[-2] != ma.iloc[-2]:
            continue
        last_up = bool(me.iloc[-2] > ma.iloc[-2])  # 지난달 말 기준 = 지금 적용 중인 상태
        dproj = float(me.iloc[-1] / ma.iloc[-1] - 1)
        key = f"{d:%Y-%m}"
        pm, _, pdir = str(sent.get(b, "")).partition(":")
        pdir = pdir if pm == key else ""
        flip_ok = not pdir or abs(dproj) >= M10_FLIP  # 같은 달에 다시 보낼 때는 선에서 조금 떨어졌을 때만 (오락가락 방지)
        want = ("down" if last_up and dproj < 0 else "up" if not last_up and dproj > 0 and on
                else "cancel" if (pdir == "down" and dproj >= 0) or (pdir == "up" and dproj <= 0) else None)
        if want is None or want == pdir or not flip_ok:
            continue
        # 마지막 거래일 종가가 나온 뒤(한국 시각으로는 다음 날 아침, 달이 바뀌었을 수도 있음)면 월말 값이 확정된 것.
        # '오늘'·'이번 달'은 한국 시각과 어긋날 수 있어 몇 월 몇 일인지 적는다
        final = left == 0
        when = f"{d.month}월 마지막 거래일({d:%m/%d}) 종가로" if final else "이번 달을 지금 가격으로 마치면"
        rest = "" if final else f", 남은 거래일 {left}일"
        pct = f"({dproj * 100:+.1f}%)"
        if want == "down":
            tail = (("실업률 상승 신호도 켜져 있어 " + ("다음 거래일부터" if final else "이대로면 월말에") + " 방어 구간(노랑)이 됩니다") if on else
                    "실업률 상승 신호는 꺼져 있어(" + (f"{sv:+.2f}%p" if sv is not None else "자료 없음") + ") 방어 조건 2개 중 1개만 켜짐, 판정은 그대로")
            out.append(f"📅 {b} {when} 10개월선 아래" + (" 마감" if final else "") + f" {pct}{rest}\n· {tail}")
        elif want == "up":
            out.append(f"📅 {b} {when} 10개월선 위로 회복 {pct}{rest}\n· " + ("다음 거래일부터" if final else "월말에") + " 방어 구간이 풀립니다")
        else:
            side = "위" if pdir == "down" else "아래"
            out.append(f"📅 {b} " + (f"{when} " if final else "") + f"다시 10개월선 {side} {pct}{rest}\n"
                       "· 앞서 보낸 월말 예고는 " + ("해당 없게 됐습니다" if final else "지금 가격으로는 해당 없습니다"))
        sent[b] = f"{key}:{want}"
    w["m10_sent"] = sent
    return out


def health(ctx, judge: dict | None, now, products: list[str]) -> dict[str, str]:
    """지금 고장 난 것들 {키: 설명}. 비어 있으면 정상."""
    p = {}
    if not ctx.has("SPY"):
        p["prices"] = "가격 데이터를 하나도 못 받았습니다"
    else:
        last = ctx.level("SPY").index[-1]
        today_us = pd.Timestamp(now.astimezone(ZoneInfo("America/New_York")).date())
        gap = len(pd.bdate_range(last + pd.Timedelta(days=1), today_us))
        if gap > STALE_BDAYS:
            p["stale"] = f"가격 기준일이 {last:%Y-%m-%d}에 멈춰 있습니다 (평일 {gap}일째 새 값 없음)"
    miss = [t for t in products if not ctx.has(t)]
    if miss:
        p["missing"] = "가격 없음: " + ", ".join(miss)
    if not judge or not ((judge.get("combine") or {}).get("rows")):
        p["judge"] = "오늘의 판단 계산에 실패했습니다 (판정 알림이 오지 않음)"
    if ctx.has("UNRATE"):
        lu = ctx.level("UNRATE").index[-1]
        if (pd.Timestamp(now.date()) - lu).days > 100:
            p["unrate"] = f"실업률이 {lu:%Y-%m}에 멈춰 있습니다 (방어 구간 판단에 쓰임)"
    else:
        p["unrate"] = "실업률 데이터가 없습니다 (방어 구간 판단 불가)"
    return p


def _weekly_msg(ctx, judge: dict | None, now, last_commit: float | None, problems: dict) -> str:
    rows = ((judge or {}).get("combine") or {}).get("rows", [])
    lines = [f"🗓 주간 요약 ({now:%m/%d})"]
    if ctx.has("SPY"):
        lines[0] += f" · 가격 기준일 {ctx.level('SPY').index[-1]:%m/%d}"
    band = {b: band_now(ctx.level(b)) for b in BAND_BASES if ctx.has(b) and len(ctx.level(b)) >= 201}
    base_of = {"SSO": "SPY", "QLD": "QQQ", "CASH": "SPY"}
    for r in rows:
        code = TONE_CODE.get(r["tone"], "n")
        name = r["name"].split(" (")[0] if r["id"] != "CASH" else "대기자금"
        extra = ""
        b = base_of.get(r["id"], r["id"])
        if r["id"] in BAND_BASES and b in band:
            s = band[b]
            extra = f" · {'하락' if s['up'] else '상승'} 전환까지 {s['left'] * 100:+.1f}%"
        lines.append(f"{DOT[code]} {name}: {r['verdict']}{extra}")
    wk = []
    for b in ("SPY", "QQQ"):
        if ctx.has(b):
            px = ctx.level(b)
            prior = px[px.index <= px.index[-1] - pd.Timedelta(days=7)]
            if len(prior):
                wk.append(f"{b} {(px.iloc[-1] / prior.iloc[-1] - 1) * 100:+.1f}%")
    if wk:
        lines.append("한 주 등락: " + " · ".join(wk))
    sv = sahm_now(ctx)
    if sv is not None:
        lines.append(f"실업률 상승 신호 {sv:+.2f}%p ({'켜짐' if sv >= SAHM_ON else '꺼짐'}, 0.5 이상이면 켜짐)")
    lines.append("⚠️ 고장: " + " / ".join(problems.values()) if problems else "데이터·계산 정상")
    if last_commit:
        idle = (now.timestamp() - last_commit) / 86400
        if idle > REPO_IDLE_DAYS:
            lines.append(f"⚠️ 저장소 마지막 커밋이 {idle:.0f}일 전입니다. 60일이 되면 GitHub가 예약 실행을 끕니다 → 아무 커밋이나 하나 올려 주세요")
    return "\n".join(lines)


def watch(prev: dict | None, state: dict, ctx, judge: dict | None, now, products: list[str],
          last_commit: float | None = None) -> tuple[list[str], list[str]]:
    """(먼저 보낼 고장 알림, 판정 알림 뒤에 붙일 예고·경보·주간 요약). 기억할 값은 state['watch']에 남긴다.
    처음 실행(이전 상태 없음)에는 기준만 저장하고 보내지 않는다."""
    prev_w = (prev or {}).get("watch", {})
    w = state.setdefault("watch", {})
    first = not prev

    probs = health(ctx, judge, now, products)
    old_p = prev_w.get("problems", {})
    urgent = [f"⚠️ 고장: {v}" for k, v in probs.items() if k not in old_p]
    fixed = [old_p[k] for k in old_p if k not in probs]
    if fixed:
        urgent.append("✅ 복구됨: " + " / ".join(fixed))
    w["problems"] = probs

    rest = []
    for part in (_near_msgs, _defense_msgs):
        try:
            rest += part(ctx, prev_w, w)
        except Exception as e:  # 예고가 실패해도 다른 알림은 보낸다
            print(f"[경고] {part.__name__} 실패: {e!r}")

    wk = f"{now.isocalendar()[0]}-W{now.isocalendar()[1]:02d}"
    w["weekly"] = prev_w.get("weekly")
    last_sent = prev_w.get("weekly_ts")
    due = now.weekday() == WEEKDAY_SUMMARY or (last_sent is not None and now.timestamp() - last_sent > 8 * 86400)
    if due and prev_w.get("weekly") != wk:
        rest.append(_weekly_msg(ctx, judge, now, last_commit, probs))
        w["weekly"], w["weekly_ts"] = wk, now.timestamp()
    else:
        w["weekly_ts"] = last_sent if last_sent is not None else now.timestamp()
    if first:
        return [], []
    return urgent, rest
