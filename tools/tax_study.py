"""세후 비교: 대기자금 20%를 (A) 그냥 1배로 바로 투자 vs (B) 상승 국면에만 2배·하락 국면엔 현금 (C) 현금 보관.

한국 세금 (해외 상장 ETF, 일반 계좌):
  - 매매차익: 연 250만 원(약 1,800달러로 고정) 공제 뒤 22%. 손실은 같은 해 이익하고만 상계(다음 해로 안 넘어감)
  - 배당: 15% 원천징수 (1배 주식 배당수익률 연 1.8% 가정), 현금 이자: 15.4%
  - 매매 수수료 0.1% (국면이 바뀔 때마다 사고팔 때)
  - 마지막 날 모두 팔아 세금까지 낸 금액으로 비교 (A는 세금을 끝까지 미룰 수 있음)
80%는 세 경우 모두 1배로 계속 보유. 원화 환율 변동과 환전 비용은 넣지 않음(달러로 들고 있는다고 봄).
자료: S&P500 배당 포함(1989~) + 2배 시뮬레이션, 나스닥100(1987~), ETF 실제 가격(SPY·SSO·QQQ·QLD, 2007~).
실행: .venv\\Scripts\\python.exe tools\\tax_study.py → docs/tax.md
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from redesign_study import daily_parts, load  # noqa: E402

CACHE = ROOT / "data/cache"
DEDUCT, CGT, DIVT, INTT, FEE, DIVY = 1800.0, 0.22, 0.15, 0.154, 0.001, 0.018
OUT: list[str] = []


def p(s=""):
    OUT.append(s)


def band_up(px: pd.Series) -> np.ndarray:
    ma = px.rolling(200).mean()
    st = pd.Series(np.nan, index=px.index)
    st[px > ma * 1.02] = 1
    st[px < ma * 0.98] = 0
    return st.ffill().fillna(0).astype(bool).shift(1).fillna(False).values


def simulate(r1, r2, rc, up, years, mode, size):
    """세후 최종 금액 / 처음 금액. mode: A(20%도 1배) · B(20%는 상승 국면 2배, 아니면 현금) · C(20% 현금).
    세금은 그 해 말에 바로 내고, 마지막 날 모두 팔아 세금까지 낸 순자산을 돌려준다."""
    core = size * (1.0 if mode == "A" else 0.8)
    core_basis = core
    sleeve = 0.0 if mode == "A" else size * 0.2
    in_lev, basis, realized = False, sleeve, 0.0
    n = len(r1)
    for i in range(1, n):
        core *= 1 + r1[i] - DIVY / 252 * DIVT
        if mode == "B":
            sleeve *= (1 + r2[i]) if in_lev else (1 + rc[i] * (1 - INTT))
            want = bool(up[i])
            if want != in_lev:
                sleeve *= 1 - FEE
                if in_lev:
                    realized += sleeve - basis
                else:
                    basis = sleeve
                in_lev = want
        elif mode == "C":
            sleeve *= 1 + rc[i] * (1 - INTT)
        last = i == n - 1
        if last or years[i + 1] != years[i]:
            gain = realized + ((core - core_basis) + ((sleeve - basis) if (mode == "B" and in_lev) else 0.0) if last else 0.0)
            t = CGT * max(0.0, gain - DEDUCT)
            if last:
                return (core + sleeve - t) / size
            if mode == "B" and t > 0:
                if in_lev:                      # 2배를 일부 팔아 세금을 내면 그만큼 원가도 줄어든다
                    basis *= (sleeve - t) / sleeve
                sleeve -= t
            realized = 0.0
    return (core + sleeve) / size


def pre_tax(r1, r2, rc, up, mode):
    if mode == "A":
        return float(np.prod(1 + r1))
    if mode == "C":
        return float(0.8 * np.prod(1 + r1) + 0.2 * np.prod(1 + rc))
    s = 0.2 * np.prod(1 + np.where(up, r2, rc))
    return float(0.8 * np.prod(1 + r1) + s)


def run_set(name: str, r1, r2, rc, up, idx):
    years = idx.year.values
    n_years = len(idx) / 252
    p(f"### {name} ({idx[0]:%Y-%m}~{idx[-1]:%Y-%m}, {n_years:.0f}년)")
    p()
    p("| 투자 규모(처음) | A 대기자금도 1배 | B 상승 국면에만 2배 | C 현금 보관 | B−A (연복리, 세후) | 10년 구간에서 B가 A를 이긴 비율 (세후) |")
    p("|---|---|---|---|---|---|")
    pre = {m: pre_tax(r1, r2, rc, up, m) ** (1 / n_years) - 1 for m in "ABC"}
    p(f"| 세전 | {pre['A'] * 100:.1f}% | {pre['B'] * 100:.1f}% | {pre['C'] * 100:.1f}% | {(pre['B'] - pre['A']) * 100:+.1f}%p | - |")
    win_rows = {}
    for size, lab in ((50_000, "약 7천만 원"), (150_000, "약 2억 원"), (500_000, "약 7억 원")):
        res = {m: simulate(r1, r2, rc, up, years, m, size) ** (1 / n_years) - 1 for m in "ABC"}
        w = tot = 0
        k = 2520
        for s0 in range(0, len(idx) - k, 63):
            sl = slice(s0, s0 + k)
            a = simulate(r1[sl], r2[sl], rc[sl], up[sl], years[sl], "A", size)
            b = simulate(r1[sl], r2[sl], rc[sl], up[sl], years[sl], "B", size)
            w += b > a
            tot += 1
        win_rows[lab] = w / tot * 100 if tot else np.nan
        p(f"| {lab} | {res['A'] * 100:.1f}% | {res['B'] * 100:.1f}% | {res['C'] * 100:.1f}% | {(res['B'] - res['A']) * 100:+.1f}%p | {win_rows[lab]:.0f}% |")
    p()


def main():
    sp, nd, rf, bond, y10, cpi = load()
    p("# 세후 비교: 대기자금 20%를 어떻게 둘까")
    p()
    p("80%는 모두 1배로 계속 보유. 차이는 20%뿐이라 전체 연복리 차이는 작게 나온다.")
    p("세금: 해외 ETF 매매차익 연 250만 원(1,800달러로 고정) 공제 뒤 22%, 손실은 같은 해만 상계. 배당 15%·이자 15.4% 원천징수, 수수료 0.1%. 마지막 날 모두 팔고 세금까지 낸 금액.")
    p()
    for nm, lvl, div in (("S&P500 (SSO 쪽)", sp, 0.0), ("나스닥100 (QLD 쪽)", nd, 0.008)):
        D = daily_parts(lvl, rf, bond, div)
        up = band_up(D.px)
        D = D.iloc[260:]
        u = up[260:]
        run_set(nm + ", 긴 자료", D.stk.values, D.lev.values, D.cash.values, u, D.index)
    P = pd.read_csv(CACHE / "prices.csv", index_col=0, parse_dates=True)
    for base, lev in (("SPY", "SSO"), ("QQQ", "QLD")):
        d = P[[base, lev]].dropna()
        up = band_up(d[base])
        d = d.iloc[200:]
        u = up[200:]
        rc = (rf.reindex(d.index, method="ffill").fillna(0) / 100 / 252).values
        r1 = d[base].pct_change().fillna(0).values
        r2 = d[lev].pct_change().fillna(0).values
        run_set(f"{base}/{lev} 실제 ETF", r1, r2, rc, u, d.index)
    (ROOT / "docs/tax.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
