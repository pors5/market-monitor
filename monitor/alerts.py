"""알림: 지난 실행 상태(state.json)와 비교해 새로 생긴 일만 텔레그램으로 보낸다.

처음 실행(이전 상태 없음)에는 상태만 저장하고 보내지 않는다.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request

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


def send_telegram(msgs: list[str], page_url: str | None = None) -> None:
    """TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 환경변수가 없으면 화면에만 찍는다."""
    if not msgs:
        return
    text = "\n\n".join(msgs) + (f"\n\n{page_url}" if page_url else "")
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[알림 미전송: 텔레그램 설정 없음]\n" + text)
        return
    data = urllib.parse.urlencode({"chat_id": chat, "text": text, "disable_web_page_preview": "true"}).encode()
    urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=30)
    print(f"텔레그램 알림 {len(msgs)}건 전송")


def load_state(path) -> dict | None:
    try:
        return json.loads(open(path, encoding="utf-8").read())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
