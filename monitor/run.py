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
    prev = alerts.load_state(site / "state.json")
    state = alerts.build_state(ctx, results, rules_cfg["macro_alerts"], judge)
    msgs = alerts.diff(prev, state, ctx, results, rules_cfg)
    now = datetime.now(ZoneInfo("Asia/Seoul"))
    urgent, rest = alerts.watch(prev, state, ctx, judge, now, list(uni["products"]), last_commit())
    msgs = urgent + msgs + rest

    wanted = list(uni["products"]) + list(uni["market"]) + list(uni["fred"]) + ["FEAR_GREED"]
    report.build(ctx, cards, results, rules_cfg, ind_cfg, msgs, site / "index.html", wanted, pre=(ta, pstats, judge, frames, m))
    (site / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"페이지: {site / 'index.html'} · 알림 {len(msgs)}건")
    if msgs and not a.no_alert:
        alerts.send_telegram(msgs, os.environ.get("PAGE_URL"))


if __name__ == "__main__":
    main()
