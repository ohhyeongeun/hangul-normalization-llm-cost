# 한글 정규화와 독해 점수 · llama.cpp #30708

[연구 v1.2.0](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/tree/8946ab095338e946191947ce5ac1db6d9decce13)의 두 Q8_0 파일로 [PR 직전](https://github.com/ggml-org/llama.cpp/commit/6a72ead8115d17ffe8d37bd32d49cd1135548f96)과 [PR 적용](https://github.com/ggml-org/llama.cpp/commit/1daa229079e1959310c27f60f71bcc52cddd8a62)을 비교했다. 원 연구가 사용한 b13793과 PR 직전 버전은 서로 다르다. 이 추가 실험은 v1.2.0의 저장 결과와 논문 수치를 변경하지 않는다.

## 독해 실험

**기존 GGUF 그대로는 PR 전후 답이 하나도 바뀌지 않았다.** PR에서 `tokenizer.ggml.normalizer.nfc=true`를 지정하자 두 모델 모두 NFD 입력에 대한 선택이 문항별로 NFC 기준선과 같아졌다.

| 300문항당 정답 수 | Qwen3 0.6B | HyperCLOVA X SEED 0.5B |
|---|---:|---:|
| PR 직전 · NFC | 147 (49.00%) | 72 (24.00%) |
| PR 직전 · NFD | 81 (27.00%) | 67 (22.33%) |
| PR 적용 · NFC | 147 (49.00%) | 72 (24.00%) |
| PR 적용 · NFD | 81 (27.00%) | 67 (22.33%) |
| PR 적용 및 NFC 활성화 · NFD | 147 (49.00%) | 72 (24.00%) |

총 3,000회 독립 추론을 실행했다. 원본 파일에 PR만 적용한 효과는 두 모델 모두 0%p다. 아래는 같은 NFD 입력으로 PR 직전 원본과 PR 적용 및 NFC 활성화를 함께 비교한 결과다.

- **Qwen3**는 오답 105개가 정답으로, 정답 39개가 오답으로 바뀌었다. 순증 66개로 +22.00%p였고 95% 구간은 +14.67~+29.67%p다. 원 연구의 48.3%, 26.0%는 b13793의 Vulkan 서버 측정치다. 이 표의 CPU 측정치와 분리해서 해석한다.
- **HyperCLOVA X**는 9개가 정답으로, 4개가 오답으로 바뀌었다. 순증 5개로 +1.67%p였고 95% 구간은 −0.67~+4.00%p다. 점수 개선 여부는 불확실하다. 활성화 후에도 300문항 중 288개에서 A를 골랐다. 토큰 복원이 이 문항 형식에서 독해 능력 개선을 입증하지는 않는다.

[실행 기록](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/actions/runs/53099490466) · [문항별 선택과 정오](paired.csv) · [점수와 신뢰구간](accuracy.json) · [토큰 ID 대조](tokenizer_audit.json) · [한글 11,172개 음절 회귀 검사](fixture.md)

## 기존 GGUF에서 확인한 차이

두 파일 모두 `tokenizer.ggml.normalizer.nfc`가 빠져 있었다. 반면 [고정한 원본 토크나이저](../../pins.json)는 두 모델 모두 NFC를 사용한다. 각 조합별로 같은 300문항을 처리하고 정수 ID 전체를 순서대로 직렬화한 SHA-256을 비교했다. 다음은 NFD 입력 결과다.

| 모델 | GGUF pre | 원본 파일의 토큰 수, 적용 전과 후 | NFC를 켠 PR의 토큰 수 | 원본 토크나이저와 일치한 문항 |
|---|---|---:|---:|---:|
| Qwen3 0.6B | qwen2 | 223,031 | 71,077 | 0/300에서 300/300 |
| HyperCLOVA X SEED 0.5B | dbrx | 472,347 | 53,422 | 0/300에서 300/300 |

NFC 입력은 모든 조건에서 원본 토크나이저와 일치했다. PR 직전에는 로드할 때 NFC 키를 true로 지정해도 두 BPE 토크나이저 모두 NFD를 합치지 않았다. PR에서는 명시적으로 활성화할 때만 합쳤다. 무가중치 Qwen2 GGUF의 실제 키 누락, false, true 비교도 [별도로 실행](results.json)했다.

원 토크나이저가 NFC를 사용하는 모델이라면 입력 전에 NFC로 합치거나, 설정을 포함해 재변환한 GGUF를 지원 런타임에서 확인하는 방법이 있다. 이 실험의 활성화 조건은 메모리에서 불리언 키를 지정했다. 파일은 수정하지 않았다. 다른 모델의 기본값, 재변환 도구의 정확성, Ollama와 같은 서비스의 동작은 검증 범위에 들지 않는다.

## 측정 방법과 해석

- [원래 문항 선택 코드](../../data.py)가 고른 한국어 Belebele 300문항을 사용했다. 시드는 20261229이며 지문당 한 문항이다. [원래 프롬프트](../../accuracy.py)의 영어 틀에 한국어 지문, 질문, 보기 전체를 NFC 또는 NFD로 넣었다.
- 모델은 [config.py](../../config.py)의 Qwen3-0.6B-Q8_0와 HyperCLOVAX-SEED-Text-Instruct-0.5B.Q8_0이다. [체크섬과 모델별 정답 후보 ID](tokenizer_audit.json)를 함께 기록했다. 가중치, 토크나이저 파일, 문항 원문은 배포하지 않는다.
- 독해는 llama.cpp C API로 실행했다. 모델마다 원본의 두 버전 및 두 입력 형식에 더해 PR에서 NFC를 켠 NFD 조건을 독립적으로 실행한다. 문항마다 KV 캐시를 초기화하고, 8,192토큰 한도 초과 시 중단한다. 실제 최장 입력은 Qwen3 1,777개, HyperCLOVA X 3,835개였다. BOS 등 모델 고유 특수 토큰을 허용하고 입력 문자열 내 특수 토큰 파싱은 끈다.
- 최종 위치에서 공백을 포함한 A, B, C, D 후보의 로짓 중 최댓값을 선택했다. 각 후보 ID는 원본 토크나이저로 확인했다. 정답 비교는 추론 이후에만 한다. 채팅 템플릿, 자유 생성, 외부 평가 모델을 사용하지 않았다.
- 정답률 차이의 95% 구간은 문항 쌍을 유지한 부트스트랩 2,000회로 구했다. 문항 표본 변동만 반영한다. 같은 입력에서 같은 답이 나와 구간이 0으로 좁혀져도 다른 모델이나 서비스에 대한 보장은 없다. 특히 특정 보기에 선택이 몰리면 정답률만으로 독해 능력을 단정하기 어렵다.
- 독해 측정은 GitHub Actions의 Ubuntu 24.04에서 GNU 13.3.0과 AVX2로 [빌드한](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/actions/runs/53098919464/job/164427194423) 두 CPU 바이너리를 사용했다. 첫 실행에서 공유 라이브러리 로딩이 실패해 라이브러리 경로를 지정하고 같은 바이너리로 다시 실행했다. 로컬의 별도 시험 추론은 점수 집계에서 제외했다. 원 연구의 Vulkan 서버와 실행 환경이 달라 연산 반올림과 답이 달라질 수 있다. #30708의 효과는 이 실험 내에서 같은 모델, 같은 문항에 대한 전후 차이로 읽는다.

## 재현 방법

저장소 루트, Python 3.12, uv, Linux x86-64, Bash, curl, GNU 도구, CMake, Ninja, GCC/G++가 필요하다. 빌드와 모델 다운로드에 네트워크가 필요하다. 두 모델의 라이선스 조건을 확인하고 실행한다. 출력은 새 디렉터리에 생성하며 기존 점수 파일을 덮어쓰지 않는다.

```bash
set -e
v=validation/nfc30708
NATIVE=OFF bash "$v/build_reader.sh"
bash "$v/fetch_weights.sh"
uv run --locked python "$v/measure.py" audit --audit
uv run --locked python "$v/audit.py" audit > out-audit.json
uv run --locked python "$v/measure.py" measured --shards 1
uv run --locked python "$v/measure.py" measured --shards 1 --activated
uv run --locked python "$v/summarize.py" audit measured out/recheck
uv run --locked pytest -q
```

각 평가 프로세스는 CPU 스레드 하나를 사용한다. 한 묶음에서 원본 조건 네 개를 동시에 실행하므로 메모리에 여유가 필요하다. GitHub Actions에서는 16개 묶음으로 나눴다. 작업별로 동일한 순번의 문항을 두 모델과 모든 조건에 사용한다. 결과 JSONL 96개를 한 폴더로 모은 뒤 위 집계 명령의 measured 인수로 전달할 수 있다. 집계기는 누락, 중복, 모델별 ID 차이, 비정상 로짓, 문항별 정오 오류를 검사한다. 원문 없이 배포한 CSV에서 점수를 다시 계산하려면 `uv run --locked pytest -q validation/nfc30708/test_results.py`를 실행한다.

이 연구 저장소의 코드와 문서 작성, 실행 및 검증에 Codex를 사용했다. [외부 PR의 호환성 논의](https://github.com/ggml-org/llama.cpp/pull/30708#issuecomment-7896970239)를 참고했으며 llama.cpp에 변경을 제출하지 않았다.
