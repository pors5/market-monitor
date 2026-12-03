"""한 번 실행: 데이터 받기 → 지표·규칙 계산 → 알림 → 결과 페이지.

python -m monitor.run --site site            # site/index.html, site/state.json 생성
python -m monitor.run --site site --no-alert # 텔레그램 보내지 않음
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from . import alerts, data, indicators, report, rules, signals


def load_yaml(name: str) -> dict:
    return yaml.safe_load(Path("config", name).read_text(encoding="utf-8"))


def last_commit() -> float | None:
    """저장소 마지막 커밋 시각(유닉스 초). GitHub는 60일 활동이 없으면 예약 실행을 끄므로 주간 요약에서 미리 알린다."""
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%ct"], capture_output=True, text=True, timeout=10)
        return float(out.stdout.strip()) if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


ALERT_FAILED = Path("alert_failed.txt")  # 텔레그램 전송 실패 표시. 워크플로가 페이지를 올린 뒤 이것을 보고 실행을 '실패'로 남긴다


def send_alerts(msgs: list[str], state_path: Path, prev_text: str | None) -> bool:
    """알림을 보낸다. 못 보냈으면(토큰 오류·텔레그램 장애) 알림 기록(state.json)을 지난 것으로 되돌려
    다음 실행이 같은 알림을 다시 만들어 보내게 하고, 표시 파일을 남긴다. 페이지는 그대로 올라간다."""
    if not msgs or alerts.send_telegram(msgs, os.environ.get("PAGE_URL")):
        return True
    if prev_text is not None:
        state_path.write_text(prev_text, encoding="utf-8")
    ALERT_FAILED.write_text(f"{len(msgs)}\n", encoding="utf-8")
    return False


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="site", help="결과 페이지 폴더 (state.json 도 여기)")
    ap.add_argument("--no-alert", action="store_true")
    ap.add_argument("--max-age", type=float, default=3, help="캐시를 그대로 쓸 최대 시간(시간)")
    a = ap.parse_args(argv)

    uni, ind_cfg, rules_cfg = load_yaml("universe.yaml"), load_yaml("indicators.yaml"), load_yaml("rules.yaml")
    ctx = data.load_all(uni, max_age_h=a.max_age)
    ctx.rules = rules_cfg
    try:
        ctx.fred["FG_REPLICA"] = indicators.fg_replica(ctx)
    except KeyError as e:
        print(f"[경고] {e}")

    cards = indicators.compute_all(ctx, ind_cfg["cards"])
    results = rules.evaluate(ctx, rules_cfg)

    # 판정은 알림과 페이지가 같이 쓰므로 한 번만 계산
    ta, pstats = report._safe("기술적 분석", lambda: report.ta_data(ctx), ({}, {}))
    judge, frames, m = report._safe("종합 판단", lambda: signals.build_all(ctx, ta), (None, {}, None))

    site = Path(a.site)
    state_path = site / "state.json"
    prev_text = state_path.read_text(encoding="utf-8") if state_path.exists() else None
    prev = alerts.load_state(state_path)
    state = alerts.build_state(ctx, results, rules_cfg["macro_alerts"], judge)
    msgs = alerts.diff(prev, state, ctx, results, rules_cfg)
    now = datetime.now(ZoneInfo("Asia/Seoul"))
    urgent, rest = alerts.watch(prev, state, ctx, judge, now, list(uni["products"]), last_commit())
    msgs = urgent + msgs + rest

    wanted = list(uni["products"]) + list(uni["market"]) + list(uni["fred"]) + ["FEAR_GREED"]
    report.build(ctx, cards, results, rules_cfg, ind_cfg, msgs, site / "index.html", wanted, pre=(ta, pstats, judge, frames, m))
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"페이지: {site / 'index.html'} · 알림 {len(msgs)}건")
    if not a.no_alert:
        send_alerts(msgs, state_path, prev_text)


if __name__ == "__main__":
    main()
