## 한글 NFC와 기존 GGUF 호환성

[영문 논문 4절](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/blob/v1.3.0/paper/main.pdf#page=7)에 두 실제 모델의 CPU 실험을 추가했습니다. 기존 GGUF 두 파일에 NFC 키가 없어 llama.cpp PR #30708 적용만으로는 한 문항도 선택이 바뀌지 않았습니다. PR에서 NFC를 명시적으로 켜자 두 모델 모두 NFD 입력에서 NFC 기준선의 토큰 ID와 선택을 300문항 전부 복원했습니다.

| NFD 입력 | PR 직전 | PR 적용 | PR 및 NFC 활성화 | 직전 대비 차이와 95% 구간 |
|---|---:|---:|---:|---:|
| Qwen3 0.6B | 27.00% | 27.00% | 49.00% | +22.00%p [14.67, 29.67] |
| HyperCLOVA X SEED 0.5B | 22.33% | 22.33% | 24.00% | +1.67%p [−0.67, 4.00] |

HyperCLOVA X는 활성화 후에도 288/300문항에서 A를 선택했습니다. 정답률 차이의 구간이 0을 포함합니다. 별도 Qwen2 어휘 검사에서는 PR과 NFC 키가 참인 조합에서만 한글 11,172음절이 모두 일치했습니다.

[실제 추론 실행](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/actions/runs/53099490466) · [문항별 결과 및 재현 절차](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/tree/v1.3.0/validation/nfc30708) · [그림 6종](https://github.com/ohhyeongeun/hangul-normalization-llm-cost/tree/v1.3.0/figs)

## English summary

Section 4 separates a runtime update from explicit NFC activation. The two original Q8_0 files lack the NFC key. Only the patched build with the override recovered reference IDs for all decomposed prompts. The paired accuracy gain is clear for Qwen3. For HyperCLOVA X the interval includes zero and choices heavily favor A.

This revision reaggregated 3,000 recorded CPU inferences over 300 shared items and checked 4,800 token records. No new inference was performed for the manuscript revision. The original b13793 Vulkan results remain separate. The release includes the English paper, vector figures, paired results and SHA-256 checksums. Model weights and benchmark text are excluded. AI-assisted research draft, not peer reviewed.
