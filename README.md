# 마켓 모니터

SPY·QQQ·TLT·SCHD·QLD·SSO와 거시지표를 하루 2번 모아, 상관관계와 나만의 보조지표를 폰에서 보는 페이지.
기획은 [docs/plan.md](docs/plan.md).

## 내 PC에서 돌리기

```powershell
.venv\Scripts\python.exe -m monitor.run --site site --no-alert
```

`site/index.html`을 브라우저로 연다. 테스트는 `.venv\Scripts\python.exe -m pytest -q`.

## 설정 파일

| 파일 | 내용 |
|---|---|
| `config/universe.yaml` | 받아올 상품·지표 |
| `config/indicators.yaml` | 보조지표 카드, 비율 차트, 겹침 차트, 상관관계에서 고를 계열 |
| `config/rules.yaml` | 하락 단계 투입 비율, 레버리지 상한, 매도 조건, 알림 보낼 거시지표 |

## 자동 실행 (GitHub Actions + Pages) 준비

1. GitHub에 **공개** 저장소를 만들고 이 폴더를 올린다 (보유 수량·금액은 어디에도 없다)
2. 텔레그램에서 @BotFather로 봇을 만들어 토큰을 받고, 봇에게 아무 메시지를 보낸 뒤
   `https://api.telegram.org/bot<토큰>/getUpdates`에서 `chat.id`를 확인한다
3. 저장소 Settings → Secrets and variables → Actions에 `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` 등록
4. Actions 탭에서 `update` 워크플로를 한 번 수동 실행 → `gh-pages` 브랜치가 생긴다
5. Settings → Pages에서 Source를 `gh-pages` 브랜치로 지정
6. 이후 한국 시각 06:30·22:45쯤 자동 실행. 새 하락 단계, 매도 조건, CPI·PPI·실업률 발표가 있으면 텔레그램으로 알림

## 알려진 한계

- CNN 공포탐욕지수는 자동 접근을 막고 있어(418) 비어 있다. 공포 종합 지표는 VIX와 하이일드 스프레드로만 계산한다
- 원화 환산은 야후 원달러 종가를 쓰므로 미국 종가와 시각이 조금 어긋난다
- 각 단계의 매수 가격은 그 단계에 처음 닿은 날의 종가로 가정한다
