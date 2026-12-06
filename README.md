# Quoridor Search Agents

**2026학년도 2학기 인공지능 입문 프로젝트**

쿼리도(Quoridor) 게임에서 탐색 알고리즘의 경기력과 계산 효율을 비교하기 위한 Python 기반 실험 프로젝트입니다. 9×9 보드에서 BFS 최단거리 기반의 공통 평가 함수를 사용하고, Greedy, Minimax, Alpha-Beta 가지치기, MCTS의 성능을 비교합니다.

본 저장소는 독립 실행형 게임 엔진, 탐색 에이전트, 자동 대전 및 성능 평가 도구를 제공합니다.

## 1. 프로젝트 목적

- 상대의 응수를 고려하는 탐색과 Greedy 방식의 성능 비교
- 탐색 깊이 및 Alpha-Beta 가지치기에 따른 탐색 효율 비교
- 제한된 판단 시간에서 Minimax 계열과 MCTS의 경기력 비교
- 동일한 시작 상태와 평가 기준을 이용한 재현 가능한 비교 실험 및 구현 검증

## 2. 구현 알고리즘

| 실행 모드 | 알고리즘 | 실험 구분 |
|---|---|---|
| `greedy` | BFS + Greedy (깊이 1) | 기준선 대결 |
| `minimax2` | Minimax (깊이 2) | 기준선 대결, 리그전 |
| `minimax3` | Minimax (깊이 3) | 리그전 |
| `minimax2_ab` | Minimax + Alpha-Beta (깊이 2) | 리그전 |
| `minimax3_ab` | Minimax + Alpha-Beta (깊이 3) | 리그전 |
| `mcts` | 휴리스틱 기반 Monte Carlo Tree Search (UCT) | 리그전 |

탐색 깊이의 단위는 ply이며, 한 플레이어의 행동 한 번을 의미합니다.

### 주요 구현 사항

- 쿼리도 게임 규칙, 합법 행동 생성, BFS 최단거리 계산 및 상태 관리
- BFS 최단거리 계산 결과 캐싱을 통한 중복 연산 감소
- BFS 최단거리 차이, 남은 벽 수, 차례 보정값을 반영한 공통 평가 함수
- 벽 설치 후보 범위 제한(두 말 주변 2칸) 및 탐색 후보 제한(루트 최대 8개, 하위 노드 최대 4개; Greedy의 상위 후보 수 제한은 제외)
- Minimax 및 Alpha-Beta의 반복 심화 탐색(Iterative Deepening)과 시간 제한 처리
- MCTS의 UCT 선택(탐험 상수 1.4), 최대 128회 반복, 최대 4수 롤아웃 및 휴리스틱 기반 보상
- 동일한 시작 상태에서 선후공을 교대하는 자동 리그전과 실험 결과 기록

## 3. 실행 환경 및 사용 방법

- Python 3.10 이상
- Python 표준 라이브러리 사용 (별도의 외부 패키지 설치 불필요)
- 보고서의 본 실험 환경: Python 3.13.2, Windows, Intel Core Ultra 5 226V, RAM 16GB

저장소를 다운로드하거나 아래 명령으로 복제한 후, 저장소 최상위 디렉터리에서 명령을 실행합니다. Windows에서 `python` 명령을 사용할 수 없는 경우 `py`로 대체할 수 있습니다.

```bash
git clone https://github.com/03cherry03/quoridor-search-agents.git
cd quoridor-search-agents
```

### 3.1 터미널에서 AI와 직접 대결

```bash
python play_cli.py --ai minimax3_ab --time-limit 0.2
```

`--ai`에 비교 대상의 실행 모드를 지정할 수 있습니다.

### 3.2 단위 테스트

```bash
python -m unittest discover -s tests -v
```

게임 규칙, 탐색 알고리즘, 평가 함수 및 시간 초과 처리 등을 검증합니다. 보고서에서는 총 21개 단위 테스트가 모두 통과하였습니다.

### 3.3 소규모 리그전

```bash
python league.py --include-mcts --pairs 1 --max-plies 20 --time-limit 0.2 --hard-limit 0.25 --output results/league_mcts_smoke
```

리그전 참가 에이전트 5종의 10개 대진에서 선후공을 교대하여 총 20판을 진행합니다. 모듈 간 연동과 실험 결과 기록을 확인하기 위한 간단한 실행 예시입니다.

## 4. 보고서 실험 재현

본 실험은 Greedy와 Minimax 2의 기준선 대결 100판 및 시간 예산별 리그전 각 1,000판으로 구성됩니다. 총 2,100판의 대국과 별도의 시간 예산 예비 실험, 고정 깊이 비교 실험을 수행합니다.

### 4.1 시간 예산 예비 실험

```bash
python pilot_budget.py --cases 20 --budgets 0.2 0.5 1.0 --output results/pilot
```

Minimax 3과 Alpha-Beta 3이 모두 표본 상태의 75% 이상에서 목표 깊이 3까지 탐색을 완료하는 가장 짧은 후보 시간 예산을 선정합니다. 결과는 `results/pilot/depth_summary.csv`와 `results/pilot/budget_choice.json`에 저장됩니다.

### 4.2 기준선 대결 (100판)

```bash
python experiment.py --a greedy --b minimax2 --pairs 50 --time-limit 0.2 --hard-limit 0.25 --output results/baseline_p50
```

### 4.3 0.2초 리그전 (1,000판)

```bash
python league.py --include-mcts --pairs 50 --max-plies 200 --time-limit 0.2 --hard-limit 0.25 --output results/league_mcts_p50
```

### 4.4 0.5초 리그전 (1,000판)

```bash
python league.py --include-mcts --pairs 50 --max-plies 200 --time-limit 0.5 --hard-limit 0.55 --output results/league_pilot_mcts_p50
```

예비 실험에서 선정한 시간 예산을 자동으로 적용하려면 아래 명령을 사용합니다.

```bash
python league.py --include-mcts --pilot-config results/pilot/budget_choice.json --pairs 50 --max-plies 200 --output results/league_pilot_mcts_p50
```

예비 실험에서 유효한 시간 예산이 선정되어야 하며, 후보 제한 등의 설정은 예비 실험과 동일하게 유지해야 합니다. 실행 환경에 따라 예비 실험에서 선정되는 예산은 달라질 수 있으므로, 보고서의 0.5초 조건을 재현하려면 고정 시간 예산 명령을 사용합니다.

리그전에서는 5개 에이전트의 10개 대진에 대해 각 50개의 시작 표본을 사용하고 선후공을 교대합니다. `--include-mcts`를 생략하면 Minimax 및 Alpha-Beta 계열 4종만 참가합니다.

### 4.5 Minimax–Alpha-Beta 정확성 및 효율 검증

```bash
python benchmark_ab.py --cases 12 --depths 2 3 --output results/fixed_depth/ab_verification.csv
```

시간 제한을 제거한 동일한 게임 상태에서 깊이 2와 깊이 3의 Minimax 및 Alpha-Beta를 각각 비교합니다. 선택 행동, 평가값, 탐색 노드 수, BFS 호출 수 및 실행 시간을 기록합니다.

## 5. 평가 방법

### 5.1 상태 평가 함수

탐색 중 상태의 유리함을 루트 플레이어의 관점에서 평가합니다.

```text
Eval(s) = (D_opp - D_me) + 0.5 * (W_me - W_opp) + tau

D_me, D_opp : 자신과 상대의 목표 줄까지 BFS 최단거리
W_me, W_opp : 자신과 상대의 남은 벽 수
tau         : 자신의 차례 +0.5, 상대의 차례 -0.5
```

종료 상태의 평가값은 승리 시 `+(10000 + k)`, 패배 시 `-(10000 + k)`이며, `k`는 남은 탐색 깊이입니다. MCTS는 종료 상태에 ±1의 보상을 사용하고, 미종료 상태에는 `tanh(Eval(s)/4)`를 사용합니다.

BFS 최단거리 계산은 벽 배치를 고려하되 상대 말의 점유 및 점프를 반영하지 않습니다. 실제 행동의 합법성은 게임 엔진에서 별도로 처리합니다.

### 5.2 경기력 평가 지표

```text
WR       = (승리 수 + 0.5 * 무승부 수) / 전체 경기 수
S_margin = (1 + 평균 마진) / 2
Score    = 0.7 * WR + 0.3 * S_margin
```

목표 줄 도달로 종료된 경기의 승자 마진은 `min(1, 패자의 잔여 BFS 거리 / 8)`이며, 패자에게는 반대 부호의 마진을 부여합니다. 시간 초과 패배의 마진은 -1, 상대는 +1이며, 최대 진행 수에 따른 무승부는 0으로 처리합니다. 최종 순위는 Score를 기준으로 결정합니다. 판단 시간, 탐색 노드 수 및 목표 깊이 완료율을 보조 지표로 활용하며, 리그전 결과에는 가중치 민감도 분석과 선후공 쌍 단위의 설명적 Bootstrap 95% 승률 구간도 포함됩니다.

### 5.3 시간 제한 처리

| 실험 조건 | 탐색 시간 예산 | 실제 판단 시간의 허용 한계 |
|---|---:|---:|
| 0.2초 조건 | 0.2초 | 0.25초 |
| 0.5초 조건 | 0.5초 | 0.55초 |

Minimax와 Alpha-Beta는 시간 예산 내에서 마지막으로 완료한 탐색 깊이의 결과를 사용합니다. 탐색 결과를 확보하지 못한 경우에는 합법적인 대체 행동을 반환합니다. 실제 판단 시간이 허용 한계를 초과하면 선택된 행동을 적용하지 않고 시간 초과 패배로 처리합니다.

## 6. 주요 실험 결과

| 실험 항목 | 보고서 결과 |
|---|---|
| Greedy vs Minimax 2 (100판) | Minimax 2: 72승 28패 |
| 고정 깊이 Minimax–Alpha-Beta 비교 | 24건 모두 선택 행동 및 평가값 일치 |
| 고정 깊이 3 합산 실행 시간 (12개 상태) | 3.330초 → 1.724초 (Alpha-Beta 적용) |
| 0.2초 리그전 1위 | Minimax 3 |
| 0.5초 리그전 1위 | Alpha-Beta 3 |
| MCTS 승률 | 0.2초 조건 23.00%, 0.5초 조건 36.25% |

Alpha-Beta 가지치기는 고정 깊이 비교에서 탐색 효율을 개선했으나, 시간 제한 리그전에서 일관된 승률 우위는 관찰되지 않았습니다. 위 결과는 보고서의 실험 환경에서 측정된 값이며, 실행 환경에 따라 판단 시간, 완료 깊이 및 승률이 달라질 수 있습니다.

## 7. 주요 파일

| 파일 또는 디렉터리 | 설명 |
|---|---|
| `quoridor_engine.py` | 게임 규칙, 합법 행동 생성, BFS 최단거리, 상태 관리 |
| `quoridor_ai.py` | 6종 탐색 에이전트, 평가 함수 및 시간 제한 처리 |
| `experiment.py` | 두 에이전트 간 자동 대전 및 결과 기록 |
| `league.py` | 자동 리그전, Score 순위 및 성능 평가 |
| `pilot_budget.py` | 시간 예산별 목표 깊이 완료율 측정 및 예산 선정 |
| `benchmark_ab.py` | 고정 깊이 Minimax–Alpha-Beta 정확성 및 효율 검증 |
| `play_cli.py` | 터미널 기반 AI 대결 |
| `tests/` | 게임 규칙, 탐색 및 실험 처리 단위 테스트 |
| `server_adapter_example.py` | 외부 웹서버 연동을 위한 참고 예시 (실제 연동 미검증) |

### 실험 결과 파일

리그전 실행 후 지정한 출력 디렉터리에 다음 파일이 생성됩니다.

| 파일 | 내용 |
|---|---|
| `standings.csv` | 에이전트별 승률, Score, 순위 및 탐색 통계 |
| `head_to_head.csv` | 대진별 맞대결 결과 |
| `games.csv` | 경기별 결과 및 마진 |
| `moves.csv` | 행동별 판단 시간 및 탐색 통계 |
| `summary.md` | 실험 결과 요약 |
| `config.json` | 실험 설정 |

## 8. 한계

본 프로젝트는 계산 부담을 줄이기 위해 벽 설치 범위와 탐색 후보 수를 제한하므로 전체 행동 공간의 최적 행동을 보장하지 않습니다. MCTS는 신경망 학습 없이 공통 평가 함수와 제한된 롤아웃을 사용합니다. 또한 시간 제한은 탐색 중 경과 시간을 확인하는 방식으로 구현되어 실행 환경의 영향을 받습니다.
