## HyperCLOVA X의 A 선택 편향

[영문 논문 5절](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/blob/v1.4.0/paper/main.pdf#page=8)에 한국어 Belebele 300문항과 8개 조건으로 수행한 실제 추론 2,400건을 추가했습니다. 기존 모델 가중치를 그대로 썼습니다.

| NFD 입력 | 보기 순서 | NFC | A 선택률 | 정답률 |
|---|---|---|---:|---:|
| 영어 표제어 | 고정 | 켬 | 96.00% | 24.00% |
| 영어 표제어 | 무작위 | 켬 | 95.67% | 24.00% |
| 한국어 표제어 | 고정 | 켬 | 17.00% | 51.00% |
| 한국어 표제어 | 무작위 | 켬 | 18.33% | 55.00% |
| 한국어 표제어 | 무작위 | 키 누락 | 95.00% | 25.33% |

- NFC를 켜고 순서를 고정한 뒤 표제어를 한국어로 바꾸자 정답률이 27.00%p 상승했습니다. 95% 구간은 19.00~35.00%p입니다.
- 한국어에서 보기 무작위화의 추가 효과는 +4.00%p로 구간이 0을 포함했습니다. 무작위 순서에서 D가 정답인 경우는 67개였지만 모델은 112번 D를 택했습니다.
- 한국어 무작위 조건에서 NFC를 켰을 때의 차이는 +29.67%p였습니다. 95% 구간은 21.67~37.33%p입니다.
- 문법 제약 없는 정답 문장 직접 생성은 NFC 활성화 후 두 순서 모두 19/300개만 정답 문장과 정확히 일치했습니다. 키 누락 조건은 0/300개였습니다. 형식 준수의 영향을 받는 지표입니다.

[선택 분포](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/blob/v1.4.0/figs/positions.svg) · [직접 생성](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/blob/v1.4.0/figs/generation.svg) · [측정 기록과 재현 절차](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/tree/v1.4.0/validation/hyper14)

## English summary

A fresh HyperCLOVA X SEED 0.5B Q8_0 evaluation reproduced all 300 baseline choices. Korean field labels with NFC reduced A selection and improved letter accuracy. Shuffling exposed residual position sensitivity. The free-generation study distinguishes exact option matches from nonmatching responses and includes a separate diagnostic for verbatim mentions. These exploratory comparisons reuse the same questions and one sampled order per item.

The initial run completed 18 shards. The other two completed after a dataset cache fix. All 2,400 input fingerprints matched the independent token audit. The archive contains eight vector figures and derived records. We omit weights, source passages and generated text. AI-assisted research draft. No peer review.
