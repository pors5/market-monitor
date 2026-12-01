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
   - 선택: `OANOR_API_KEY` (CNN 공포탐욕지수), `FRED_API_KEY` (기준금리·하이일드 스프레드)
4. Actions 탭에서 `update` 워크플로를 한 번 수동 실행 → `gh-pages` 브랜치가 생긴다
5. Settings → Pages에서 Source를 `gh-pages` 브랜치로 지정
6. 이후 한국 시각 06:30·22:45쯤 자동 실행. 새 하락 단계, 매도 조건, CPI·PPI·실업률 발표가 있으면 텔레그램으로 알림

## 안드로이드 폰에 앱으로 설치 (PWA)

1. 폰 크롬에서 Pages 주소(`https://<아이디>.github.io/<저장소>/`)를 연다
2. 오른쪽 위 ⋮ → **앱 설치** (또는 "홈 화면에 추가")
3. 홈 화면의 '마켓모니터' 아이콘으로 열면 주소창 없는 전체 화면으로 뜬다

- 열 때마다 새 결과를 받고, 인터넷이 안 되면 마지막으로 본 결과를 보여 준다 (머리말에 '오프라인' 표시)
- 아이콘은 `monitor/make_icons.py`로 다시 만들 수 있다 (Pillow 필요). 설치 관련 파일은 `monitor/static/`
- `sw.js`를 고치면 맨 위 `CACHE` 이름(`mm-v3` 등)을 올려야 폰의 옛 저장본이 지워진다

## 차트 화면

- 캔들 차트는 TradingView의 무료 라이브러리 lightweight-charts(5.2.1)를 쓴다. 일봉·주봉·월봉, 이동평균 20/60/120, RSI, 거래량
- 가격은 배당을 조정하지 않은 실제 거래 가격(액면분할만 반영). 겹쳐보기의 수익률은 배당 재투자 기준이라 값이 다를 수 있다
- 색은 한국식(상승 빨강, 하락 파랑). `template.html`의 `--up`, `--down`
- 캔들 데이터는 페이지와 따로 `candles.json`으로 저장한다. 일봉은 최근 5년

## 알려진 한계

- CNN 공포탐욕지수는 CNN이 자동 접근을 막아(418) 직접 받지 않는다. 제3자 서비스 oanor(https://www.oanor.com/api/stockfeargreed-api)의 API로 받는다
  - 키는 https://www.oanor.com/developer/keys 에서 무료로 발급(월 12,000회). 이 앱은 실행마다 2회(이력·구성 요소), 월 약 130회 쓴다
  - 이력은 최근 1년만 주므로, 그 전 값은 실행할 때마다 캐시에 쌓여 늘어난다
  - oanor가 끊기면 마지막 캐시 값을 보여 준다
  - 2011년~오늘 CNN 값은 공개 데이터셋(https://github.com/whit3rabbit/fear-greed-data, MIT, 평일 매일 갱신)에서 받는다. 키 없이도 된다. oanor 키가 있으면 최근 1년은 oanor 값이 우선
  - '직접 계산' 값(점선, 기본 숨김)은 데이터셋이 끊길 때를 위한 대비: SPY 125일선 대비, VIX 50일선 대비, 주식−국채(IEF) 20일 수익률, 하이일드(HYG)−국채 20일 수익률을 각각 최근 2년 안 백분위로 매기고, 2011~2018 CNN 값에 맞춘 가중치로 합친다(`indicators.py`의 `FG_WEIGHTS`). 2008년부터. 2019~2023 검증에서 평균 차이 약 8점, 50 위/아래 일치 87%. CNN의 주가 강도·시장 폭·풋/콜은 긴 이력을 받을 곳이 없어 빠져 있고, 이게 차이의 주된 이유다
- 원화 환산은 야후 원달러 종가를 쓰므로 미국 종가와 시각이 조금 어긋난다
- 각 단계의 매수 가격은 그 단계에 처음 닿은 날의 종가로 가정한다
