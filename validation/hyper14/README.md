# HyperCLOVA X SEED 0.5B의 첫 보기 편향

v1.4.0 · 2027-01-01 · [영문 논문](../../paper/main.pdf) · [설계 기록](DESIGN.md)

## 실험 설계

v1.3.0에서 영어로 지문·질문·정답을 표시하면 300번 중 288번 A가 선택됐다. 같은 HyperCLOVAX-SEED-Text-Instruct-0.5B Q8_0와 한국어 Belebele 300문항으로 다시 추론했다. 모델의 가중치는 바꾸지 않았다.

| 조건 | 보기 순서 | NFC 설정 | 출력 |
|---|---|---|---|
| 영어 표제어 | 원래 순서, 무작위 | 켬 | A–D 로짓 최댓값 |
| 한국어 표제어 | 원래 순서, 무작위 | 켬 | A–D 로짓 최댓값 |
| 한국어 직접 생성 | 원래 순서, 무작위 | 켬 | 글자 없이 보기 문장 생성 |
| 한국어 표제어 | 무작위 | 키 누락 | A–D 로짓 최댓값 |
| 한국어 직접 생성 | 무작위 | 키 누락 | 글자 없이 보기 문장 생성 |

- 모든 입력을 NFD로 전송했다. NFC 활성화 조건에서는 같은 프롬프트를 NFC로 입력했을 때와 토큰 ID 전체가 일치해야 추론이 진행된다. 같은 ID에 대한 별도 NFC 추론은 세지 않는다. 키 누락 조건은 기존 파일을 그대로 썼다. 두 경우 모두 PR #30708의 고정 커밋을 사용했다.
- 영어와 한국어 표제어는 각각 Passage, Question, Answer와 지문, 질문, 정답이다. 보기와 지문 내용은 한국어로 유지했다. 두 표제어 뒤에서 공백을 붙인 A–D의 토큰 번호가 각각 362, 426, 356, 423임을 확인했다.
- 정답을 참조하지 않고 문항 번호와 원래 보기 문자로 순서를 결정했다. 시드 20270101로 24개 순열이 모두 나왔으며 14문항은 원래 순서가 유지됐다. A가 정답인 문항은 원래 68개, 섞은 후 67개였다. 정답은 원래 보기 번호로 되돌려 채점한다.
- 직접 생성에는 모델의 대화 템플릿을 사용했다. 보기 앞에 글자 대신 하이픈을 붙여 정답인 문장 하나만 그대로 쓰도록 지시했다. 제약 없는 탐욕 디코딩으로 종료 토큰이나 최대 128토큰까지 생성했다. NFC와 양끝 공백 제거 후 완전히 일치해야 한다. 길이 제한 도달, 중복 보기가 있는 한 문항, 응답 불일치 모두 오답이다. 생성 방식과 프롬프트가 함께 달라진다.
- 문항 쌍을 유지한 부트스트랩 2,000회로 95% 백분위 구간을 계산했다. 반복 사용한 300문항에 대한 탐색적 비교이고 다중비교 보정은 하지 않았다. 문항당 한 순열만 추출했으므로 순열 추출의 불확실성은 구간에 반영되지 않는다.

## 결과와 검증 범위

![영어 및 한국어 표제어와 보기 순서에 따른 A부터 D까지의 선택 횟수와 정답률](../../figs/positions.svg)

| NFD 입력 · 표제어 | 보기 순서 | NFC 키 | A 선택 | 정답 수 | 정답률 |
|---|---|---|---:|---:|---:|
| 영어 | 원래 순서 | 켬 | 288 | 72 | 24.00% |
| 영어 | 무작위 | 켬 | 287 | 72 | 24.00% |
| 한국어 | 원래 순서 | 켬 | 51 | 153 | 51.00% |
| 한국어 | 무작위 | 켬 | 55 | 165 | 55.00% |
| 한국어 | 무작위 | 누락 | 285 | 76 | 25.33% |

- **표제어 효과**는 원래 순서에서 +27.00%p였습니다. 95% 구간은 +19.00~+35.00%p입니다. 순서가 바뀐 286문항 중 같은 보기 내용을 다시 고른 횟수는 영어 66회, 한국어 169회였습니다.
- **보기 순서 효과**는 한국어에서 +4.00%p로 95% 구간이 −1.33~+9.33%p입니다. 무작위화의 추가 이득은 확정할 수 없습니다. 섞은 뒤 D가 정답인 문항은 67개였지만 D를 112번 골라 위치 편향이 남았습니다.
- **NFC 활성화 효과**는 한국어 무작위 조건에서 +29.67%p였습니다. 95% 구간은 +21.67~+37.33%p입니다. v1.3.0의 영어 표제어·원래 순서에서처럼 A에 선택이 몰리면 정규화가 주는 이득을 파악하기 어렵습니다.

### 정답 문장 직접 생성

![보기와 정확히 일치한 정답, 오답, 일치하지 않은 응답의 구분](../../figs/generation.svg)

보기 앞의 A~D를 없애고 정답 문장을 그대로 쓰도록 요청했습니다. 출력 문법을 강제하지 않았습니다. NFC를 켜면 원래 순서에서 45개, 무작위 순서에서 42개가 보기 하나와 정확히 일치했습니다. 그중 **정답 문장과 일치한 응답은 두 조건 모두 19/300개(6.33%)**였습니다. NFC 키가 빠진 무작위 조건은 299건이 128토큰 한도에 도달했고 정답과 일치한 응답이 없었습니다.

설명 속에 정답 보기 하나만 포함해도 인정하는 보조 지표로는 원래 순서 86개, 무작위 80개였습니다. 단순 문자열 포함 여부는 부정문도 인정할 수 있습니다. 문장 일치율을 독해 능력으로 일반화하기 어렵습니다.

보기 일부가 맞는 경우와 설명 속 정답을 따로 확인하기 위해 원래 네 보기 중 하나만 그대로 포함한 응답을 세었다. 이 기준을 만족한 173개와 164개 중 각각 86개, 80개가 정답을 포함했다. 명확히 일치한 응답 45개와 42개 중에서도 첫 번째 문장은 각각 22회와 20회 선택됐다. A~D 표시를 제거해도 위치 편향을 해소했다고 단정하기 어렵다.

[첫 실행](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/actions/runs/53129606041)의 20개 작업 중 18개가 성공했다. 9번과 11번은 동시 다운로드 중 캐시 파일 충돌로 실패했다. 두 작업은 데이터를 먼저 내려받도록 바꾼 뒤 [재실행](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/actions/runs/53129757376)했다. [성공한 20개 작업](runs.json)에서 문항과 조건의 고유 조합 2,400개를 얻었다. 예비 실행과 실패한 작업의 출력은 집계에서 제외했다.

- 기존 영어·고정 순서의 NFC 활성화 기준선과 이번 재실행의 선택이 300건 모두 일치했다.
- 독립 계산한 2,400건의 토큰 수와 전체 ID 해시가 추론 로그와 모두 일치했다. 원본 토크나이저를 사용하되 키 누락을 모사하는 600건에서는 정규화기를 껐다. NFC를 켠 1,800건은 모두 NFC와 NFD가 같은 ID를 냈다.
- 문장 완전 일치로 판정된 87건 모두 모델이 출력한 원래 바이트의 해시까지 선택된 보기와 일치했다.
- [수동 재실행 워크플로](../../.github/workflows/hyper14.yml)는 만료되는 기존 빌드에 의존하지 않도록 고정 커밋에서 다시 빌드한다. 아래 로컬 절차와 마찬가지로 새 실행에서는 기록된 결과와 비교한다.

## 재현

저장소 최상위에서 실행합니다. 집계 검증은 가중치나 문항 다운로드 없이 가능합니다.

```sh
uv run --locked python validation/hyper14/analyze.py
uv run --locked pytest -q validation/hyper14
uv run --locked python paper/check_numbers.py
uv run --locked python figs/make.py
```

실제 추론을 반복하려면 새 Linux 체크아웃에서 다음 명령을 실행합니다. CMake, Ninja, g++, curl, Python 3.12와 uv가 필요합니다. 빌드 스크립트는 두 커밋을 준비하고 이 실험에서는 PR 쪽 공유 라이브러리만 사용합니다. 처음 실행한 GitHub Actions는 앞선 실험의 동일한 [AVX2 빌드](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/actions/runs/53098919464)를 SHA-256 검사 후 재사용했습니다. 컴파일러와 CPU가 달라지면 일부 선택이 바뀔 수 있습니다.

```bash
set -euo pipefail
NATIVE=OFF JOBS=4 bash validation/nfc30708/build_reader.sh
mkdir -p out/headers out/inference
curl -fsSL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/1daa229079e1959310c27f60f71bcc52cddd8a62 -o out/src.tgz
tar xzf out/src.tgz --strip-components=1 -C out/headers
(cd out/headers && sha256sum --quiet -c ../../validation/nfc30708/checksums/h.sha256)
bash validation/hyper14/compile.sh out/headers
curl -fsSL 'https://huggingface.co/mradermacher/HyperCLOVAX-SEED-Text-Instruct-0.5B-GGUF/resolve/7331ed116c4dc7e23f5212f58b440b74945bd336/HyperCLOVAX-SEED-Text-Instruct-0.5B.Q8_0.gguf' -o hyper.full
curl -fsSL 'https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B/resolve/3da5046fb0195d14f2497de198136987d35fd644/tokenizer.json' -o hyper.tokenizer.json
uv run --locked python validation/hyper14/audit.py hyper.tokenizer.json >out/audit.jsonl
for mode in on off; do
  uv run --locked python validation/hyper14/run.py "$mode" 0 1 2 >"out/inference/$mode.jsonl"
done
uv run --locked python validation/hyper14/analyze.py out/inference out/audit.jsonl out/repeat
diff -u validation/hyper14/summary.json out/repeat/summary.json
```

- [설계 기록](DESIGN.md) · [추론](infer.cpp) · [채점](run.py) · [독립 토큰 대조](audit.py) · [통계](analyze.py)
- [문항별 선택](choices.csv)은 A~D를 **원래 보기 순서**로 되돌린 값입니다. `permutation`은 표시 순서대로 나열한 원래 보기입니다. `-`는 문장 완전 일치 실패입니다.
- [측정 기록](records.jsonl.gz)은 표시 위치, 원래 선택, 정오, 토큰 수와 ID 해시, 글자 로짓 또는 생성 바이트의 SHA-256과 생성 길이를 담습니다. 문항 원문, 가중치, 생성 문장은 배포하지 않습니다. 오프라인으로 집계와 매핑을 재검산할 수 있고 문장 채점 자체의 독립 재현에는 추론이 필요합니다.
- [집계](summary.json)의 `first`는 전체 300문항 중 첫 보기를 골랐거나 첫 문장을 정확히 생성한 횟수입니다. `valid`는 유효한 선택 수입니다. `mentioned`는 출력에 정확히 하나의 보기 문자열이 포함된 횟수입니다. 다른 보기의 부분 문자열이나 부정문 때문에 오판할 수 있어 보조 진단으로만 사용합니다.
