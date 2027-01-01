# 한글 NFC 회귀 검사와 기존 GGUF 호환성

2027-01-01 · Qwen2 어휘 전용 검사 · [실제 Q8_0 모델 평가](README.md)

**Qwen2 BPE에서 PR #30708은 GGUF의 NFC 설정을 적용한다. 키가 빠진 파일의 의도를 자동으로 복원하지는 않는다.** 같은 파일에서 메타데이터만 바꿔 이 두 동작을 분리했다. 테스트 통과는 각 조건에서 예상한 동작과 일치했다는 뜻이다. 키 누락 상태에서 입력이 복구됐다는 뜻은 아니다.

## 1. 직접 실행한 결과

아래 수는 현대 한글 완성형 U+AC00부터 U+D7A3까지 11,172개를 한 음절씩 따로 토큰화했을 때, NFC와 NFD의 **전체 토큰 ID 배열이 일치한 음절 수**다.

| llama.cpp 소스 | 키 누락 원본 | 명시적 false | 명시적 true |
|---|---:|---:|---:|
| 연구 빌드 b13793 | 0 | 0 | 0 |
| PR 직전 6a72ead | 0 | 0 | 0 |
| PR 1daa229 | 0 | 0 | 11,172 |

- [Qwen2 어휘 GGUF](https://github.com/ggml-org/llama.cpp/blob/1daa229079e1959310c27f60f71bcc52cddd8a62/models/ggml-vocab-qwen2.gguf)는 실제 저장소 파일이다. b6000과 PR에서 Git blob이 같은 `541e475bc94532defa0bb38dfabf6dfaae1fe8ae`임을 확인했다. GGUF v3, 텐서 0개, 키 20개, `model=gpt2`, `pre=qwen2`다. GGUF API로 조회한 `tokenizer.ggml.normalizer.nfc`는 누락 상태였다.
- 원본은 그대로 두고 임시 복사본 두 개에만 BOOL 키를 하나 추가했다. 세 버전 모두 로더의 내부 NFC 값은 누락과 false에서 0, true에서 1이었다. b13793과 PR 직전 버전은 true를 읽고도 이 BPE 경로에서 정규화를 적용하지 않았다.
- ‘한글’의 NFC는 U+D55C U+AE00이며 ID는 `[23573, 83291]`이다. NFD는 U+1112 U+1161 U+11AB U+1100 U+1173 U+11AF이며 미적용 시 `[146073, 146679, 147245, 146312, 147496, 147402]`이다. PR에서 true일 때 두 배열이 2개짜리로 같아졌다. 호출 전에 NFC로 합치면 9개 조건 모두 원래 두 ID가 나왔다.
- ‘한국어 AI 비용은 3.1배인가요?’는 미적용 시 NFC 16개, NFD 33개였다. PR에서 true일 때 둘 다 동일한 16개였다. 한 단어의 3배를 말뭉치의 비율로 해석할 수 없다.
- 추가 12개 사례에 받침 유무, 이미 합쳐진 LV와 종성, 부분 분해, 라틴 악센트 혼합, 특수 토큰 양쪽 및 경계, 호환 자모, ASCII가 포함된다. 호환 자모 ‘ㅎㅏㄴㄱㅡㄹ’은 NFD와 다른 대조군이다. 특수 토큰 `<|im_start|>`의 ID 151644를 보존하고 그 경계를 넘어 자모가 합쳐지지 않는지 검사했다.
- 실패를 감지하는지 확인하기 위해 PR 자리에 직전 바이너리를 넣으면 `pr/true equality word`에서 종료 코드 1로 실패했다. 정상 실행에서는 9개 조합이 모두 통과했다.

## 2. v1.2.0 연구와 연결되는 지점

[연구 v1.2.0](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/tree/8946ab095338e946191947ce5ac1db6d9decce13)의 [저장된 결과](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/blob/8946ab095338e946191947ce5ac1db6d9decce13/results/wording.json)를 재집계했다. 해당 태그와 요청하신 main README는 조회 시 같은 Git blob이었다.

| 기존 연구의 서버 입력 | 일반 텍스트 토큰 | NFD 토큰 | 배수 | 클라이언트 NFC 후 원래 ID 복원 |
|---|---:|---:|---:|---:|
| Qwen3 0.6B | 71,077 | 223,031 | 3.138 | 300/300 |
| HyperCLOVA X SEED 0.5B | 53,422 | 472,347 | 8.842 | 300/300 |

Qwen3의 문항별 정답을 합산하면 145/300(48.3%)과 78/300(26.0%)으로 22.3%p 차이다. 이는 기존 연구의 결과다. 이 페이지의 어휘 검사는 GGUF 로더와 토큰화 단계만 다룬다. 두 Q8_0 파일을 직접 읽어 별도로 수행한 검사는 [실제 모델 평가](README.md)에 수록했다.

[PR #30708](https://github.com/ggml-org/llama.cpp/pull/30708)은 조회 당시 미병합이었다. [변경 코드](https://github.com/ggml-org/llama.cpp/commit/1daa229079e1959310c27f60f71bcc52cddd8a62)는 특수 토큰을 분리한 뒤 일반 텍스트 조각에 NFC를 적용하도록 지원 범위를 확장한다. 기존 test-unicode에는 ‘각’ 조합이 이미 있다. 여기서는 실제 BPE 로더부터 ID까지 비교한다. 7개 계열 중 Qwen2 BPE만 실행했으며 Raon 등 별도 기본값이 있는 모델로 일반화하면 안 된다.

[키 누락 논의](https://github.com/ggml-org/llama.cpp/pull/30708#issuecomment-7433243853)와 [작성자의 답변](https://github.com/ggml-org/llama.cpp/pull/30708#issuecomment-7896970239)을 고려하면, 원 토크나이저가 NFC를 요구하는지 확인한 뒤 해당 모델을 메타데이터가 기록되도록 재변환하고 지원 런타임에서 다시 검사하는 것이 좋다. 당장 필요한 경우 해당 입력에 한해 전송 전에 `unicodedata.normalize("NFC", text)`를 적용한다. pre 이름만으로 일괄 활성화하거나 명시적 false를 덮어쓰지 않는다.

## 3. 재현

Linux 또는 WSL에서 Bash, GNU coreutils, GNU xargs, GCC/G++, Python 3.10 이상이 필요하다. 실제 실행 환경은 Debian 13, GCC/G++ 14.2.0, Python 3.12.16, Unicode 15.0.0이었다. 별도 Python 패키지와 모델 가중치는 필요 없다. 소스와 GGUF는 저장소에 포함하지 않았다.

전체 소스를 받을 경우 validation/nfc30708 디렉터리에서 다음 명령을 실행한다. 이 단계는 네트워크를 사용하며 원격에 쓰지 않는다. 이미 각 소스가 있으면 건너뛴다.

```bash
set -e
git init -q source
git -C source remote add origin https://github.com/ggml-org/llama.cpp.git
for spec in old:e7cf044795a45a80a7882f2399a462ab7135e521 \
            parent:6a72ead8115d17ffe8d37bd32d49cd1135548f96 \
            pr:1daa229079e1959310c27f60f71bcc52cddd8a62
do
    dir=${spec%%:*}
    rev=${spec#*:}
    git -C source fetch --depth=1 origin "$rev"
    mkdir "$dir"
    git -C source archive "$rev" src include ggml models/ggml-vocab-qwen2.gguf | tar -x -C "$dir"
done
```

최소 실행은 PR 소스 하나와 어휘 파일만 사용한다. 실제 토큰 ID와 메타데이터를 출력한다.

```bash
bash build.sh pr ./probe
python3 repro.py ./probe pr/models/ggml-vocab-qwen2.gguf
```

세 버전 전체 검사 명령은 다음과 같다.

```bash
bash rebuild.sh old parent pr
```

소스 체크섬을 검증하고 각 버전을 따로 빌드한다. 새 hangul-check 디렉터리에 실행 파일과 결과를 만든다. 직접 실행한 빌드는 GitHub에서 읽은 필요한 소스 파일을 사용했다. 위 git 수신 예시는 이 환경에서 실행하지 않았다. build.sh는 임시 버전 헤더를 만들고 llama.cpp에서 파일 분할 경로 함수 둘을 추출한다. 변경하지 않은 GGUF 로더와 토크나이저 소스에 probe.cpp를 연결한다. `vocab.tokenize(text, false, true)`로 BOS 자동 추가를 끄고 특수 토큰 인식을 켠다. 공식 llama-tokenize나 llama-server 전체 빌드는 실행하지 않았다.

검증하려는 다른 신뢰할 수 있는 단일 GGUF는 `python3 repro.py ./probe MODEL.gguf`로 읽을 수 있다. 일반 파일을 수정하지 않는다. pre가 없는 모델이나 이 버전이 지원하지 않는 모델에서는 제한이 있을 수 있다. 전체 회귀 검사는 고정된 무가중치 파일만 허용한다. 기존 연구 저장소를 v1.2.0으로 준비한 경우 `python3 check_study.py /path/to/results/wording.json`으로 저장된 수치를 대조할 수 있다.

## 4. 검토 자료

- results.json에 조합별 키 상태, 로더 설정, 12개 사례별 ID, 전체 음절 일치 수, 입력 파일 및 ID 결과의 SHA-256을 저장했다. run.log는 GGUF 로더 출력이다.
- negative-control.log는 직전 버전을 대신 넣은 실패 기록의 끝부분이다. study.json은 원 연구 결과의 재집계다. checksums에는 빌드에 사용한 원본 소스별 해시가 있다.
