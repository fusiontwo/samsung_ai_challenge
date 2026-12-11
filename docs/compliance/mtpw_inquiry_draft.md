# Inquiry to the organizers: restricted draft with the model's own MTP head (DRAFT, not posted)

Status: **prepared 2026-12-12, NOT POSTED**. Posting on the official Q&A board (GitHub Discussion #1 of
AISystemChallenge/AISystemChallenge.github.io, account fusiontwo) happens only on the user's word.
Compliance row 4c stays `RULE_UNCERTAIN` until an answer exists; a user decision is not an organizer permission.
Until then MTP-W is measured as a research arm only and is not an official submission candidate.

## Text to post (Korean)

**제목: 모델 내장 MTP head를 이용한 speculative decoding에서 draft 단계의 연산 범위 제한 허용 여부**

12월 10일 Q&A에서 지정 모델에 내장된 MTP head를 이용한 speculative decoding이 허용된다고 답변해 주셨습니다.
이와 관련하여 구현 세부 사항 두 가지의 허용 여부를 확인하고자 합니다.

구성은 다음과 같습니다.

1. Draft는 지정 모델(Qwen3.5-9B) 체크포인트에 포함된 MTP head(`mtp.*` weight)만 사용합니다. 별도의 draft/proxy
   모델, 추가 학습, weight 변경·양자화는 없습니다.
2. 최종 출력되는 **모든 토큰**은 수정하지 않은 전체 target 모델(BF16 weight, 전체 context에 대한 full attention,
   전체 vocabulary)이 검증하여 확정합니다. Draft 토큰이 target 모델의 결과와 다르면 폐기하고 target 모델의 토큰을
   사용합니다. 즉 draft는 "제안"만 하며, 출력 내용은 target 모델이 결정합니다.

질문:

- **(a) Draft의 context window 제한**: draft 단계에서 MTP head의 attention이 프롬프트 전체가 아니라 프롬프트의
  마지막 N개 토큰(예: 약 2천 개)과 이후 생성된 토큰만 참조하도록 해도 됩니까?
- **(b) Draft의 vocabulary 제한**: draft 단계에서 MTP head의 출력 logit을 전체 vocabulary가 아니라 일부 token id
  범위(예: 앞쪽 약 98K개 + special token)에 대해서만 계산해도 됩니까?

두 경우 모두 target 모델의 연산(attention 범위, vocabulary, weight)과 최종 토큰 선택에는 어떠한 제한도 두지
않으며, 제한은 채택 여부가 target 모델에 의해 검증되는 draft 제안에만 적용됩니다.

(a), (b) 중 일부만 허용되는 경우 어느 쪽이 허용되는지 알려주시면 그에 맞추어 구성하겠습니다. 감사합니다.

## What the answer decides

| Answer | Consequence |
|---|---|
| (a) and (b) allowed | row 4c -> ALLOWED*; `v1.3.6-rc1-mtpw` may become an official candidate once its A100 gates pass |
| only (a) | drop `HERMES_MTP_VOCAB` (draft scores the full vocabulary: one more 2.0 GB LM-head read per draft pass); re-measure |
| only (b) | the draft layer must run over the whole prompt: +1/8 attention work and KV in prefill (measured 2026-12-11: prefill 154 -> 169 s on T2; context limit below 262,144 under the 24 GiB plan) -> not a release configuration |
| neither | MTP-W stays research only; native MTP does not fit the 24 GiB plan at full context |
| no answer | as "neither" for submissions |

English gloss of the two questions: (a) may the draft head's attention see only the last N prompt tokens plus the
generated tokens; (b) may the draft head score only a subset of token ids. In both cases the unmodified full model
verifies every emitted token, and no separate model is used.
