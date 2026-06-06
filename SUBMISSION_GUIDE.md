# 리더보드 제출 가이드

## 1. 업로드된 모델
- **HF 저장소**: https://huggingface.co/ION-Communications/gemma-3n-E2B-ko
- **베이스 모델**: google/gemma-3n-E2B-it
- **학습**: KoAlpaca v1.1a, QLoRA(bf16) 500 steps, H100

## 2. Horangi 한국어 LLM 리더보드 (현재 활성, 권장)
- **제출 폼**: https://forms.gle/MsWLGvNZJ8sHWF9m9
- **문의 메일**: contact-kr@wandb.com
- 폼에 입력할 내용(예상 항목):
  - 모델 이름: `ION-Communications/gemma-3n-E2B-ko`
  - Hugging Face 링크: https://huggingface.co/ION-Communications/gemma-3n-E2B-ko
  - 모델 유형: Open source / fine-tuned (Gemma 3n E2B 기반)
  - 라이선스: Gemma Terms of Use
  - 연락처: (본인 이메일)
- 제출 후 W&B 측에서 평가를 실행하고 리더보드(Horangi 4)에 반영합니다.

## 3. (선택) 자체 평가 프레임워크 실행
- GitHub: https://github.com/wandb/llm-leaderboard-korean
- `configs/models/`에 모델 YAML 추가 후 `run_eval.py` 실행 → 결과가 W&B에 업로드.

## 4. (참고) 공식 Open Ko-LLM Leaderboard
- 현재 스페이스가 다운(504)/유지보수 상태로 신규 평가가 처리되지 않는 것으로 확인됨.
- 복구 시 동일 모델로 제출 가능: https://huggingface.co/spaces/upstage/open-ko-llm-leaderboard
