# gemma-3n-E2B-ko

`google/gemma-3n-E2B-it` 를 한국어 instruction 데이터로 **QLoRA(bf16) 추가 학습**하기 위한 코드 모음입니다.
단일 GPU(검증 환경: NVIDIA H100 80GB)에서 학습 → 병합 → 검증 → Hugging Face 업로드까지 전 과정을 다룹니다.

- 학습된 모델: https://huggingface.co/ION-Communications/gemma-3n-E2B-ko
- 베이스 모델: `google/gemma-3n-E2B-it` (유효 파라미터 약 2B / 총 raw 약 5.46B)
- 데이터: [KoAlpaca v1.1a](https://huggingface.co/datasets/beomi/KoAlpaca-v1.1a)

## 구성

| 파일 | 설명 |
|---|---|
| `train_qlora.py` | Gemma 3n E2B를 한국어 데이터로 QLoRA(bf16) 파인튜닝 |
| `merge_and_test.py` | LoRA 어댑터를 베이스에 병합하고 16bit 모델로 저장 |
| `test_inference.py` | 병합 모델을 plain transformers로 로드해 한국어 생성 검증 |
| `upload_to_hub.py` | 병합 모델을 Hugging Face Hub에 업로드 |
| `serve_api.py` | FastAPI REST 서버 (Swagger UI 포함) |
| `SUBMISSION_GUIDE.md` | 한국어 LLM 리더보드 제출 안내 |

## 설치

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## 사용법

```bash
# 1) 학습 (베이스 모델/데이터 경로는 환경변수로 지정)
export TORCHDYNAMO_DISABLE=1 UNSLOTH_COMPILE_DISABLE=1 LOAD_IN_4BIT=0
MODEL_DIR=/path/to/gemma-3n-E2B-it DATA_PATH=/path/to/koalpaca_train.parquet \
  MAX_STEPS=500 python train_qlora.py

# 2) 병합 + 저장
ADAPTER_DIR=./outputs/gemma3n-e2b-ko-lora python merge_and_test.py

# 3) 추론 검증
MERGED_DIR=./outputs/gemma3n-e2b-ko-merged python test_inference.py

# 4) 업로드 (Write 토큰 필요)
HF_WRITE_TOKEN=hf_xxx REPO_ID=youraccount/gemma-3n-E2B-ko python upload_to_hub.py
```

## REST API 서버 (FastAPI + Swagger)

```bash
pip install "fastapi" "uvicorn[standard]"
# 로컬 병합 모델 또는 HF repo id 지정
MODEL_ID=./outputs/gemma3n-e2b-ko-merged python serve_api.py
# 또는: uvicorn serve_api:app --host 0.0.0.0 --port 8000
```

- **Swagger UI**: http://localhost:8000/docs
- **OpenAPI 스키마**: http://localhost:8000/openapi.json
- **ReDoc**: http://localhost:8000/redoc

엔드포인트:

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET  | `/health` | 상태/모델/디바이스 확인 |
| POST | `/generate` | 단일 프롬프트 생성 |
| POST | `/chat` | 멀티턴 대화(system/user/assistant) |

호출 예시:

```bash
curl -X POST http://localhost:8000/generate -H "Content-Type: application/json" \
  -d '{"prompt":"한국의 수도는 어디인가요?","max_new_tokens":64,"do_sample":false}'
```

## ⚠️ 알아둘 점 (Gemma 3n 특이사항)

- **4-bit 양자화와 충돌**: Gemma 3n의 AltUp 모듈이 forward 중 `prediction_coefs` 가중치를 `clamp_` 하는데, bitsandbytes 4-bit 로딩 시 이 가중치가 uint8가 되어 `RuntimeError: result type Float can't be cast to ... unsigned char` 가 발생합니다. → **`LOAD_IN_4BIT=0` (bf16 LoRA)** 로 우회합니다. E2B는 80GB GPU에 bf16 LoRA로 들어갑니다.
- **torch.compile 비활성화**: `TORCHDYNAMO_DISABLE=1 UNSLOTH_COMPILE_DISABLE=1` 권장.
- **멀티모달 processor**: 토크나이저가 멀티모달 processor라, 생성 시 메시지 content를 `[{"type":"text","text": ...}]` 형식으로 넣어야 합니다.

## 라이선스

이 저장소의 코드는 **CC BY-NC-SA 4.0**([LICENSE](LICENSE))로 배포됩니다 (비영리·동일조건변경허락).
베이스 모델과 학습된 모델은 별도로 **Gemma Terms of Use** 를 따릅니다.
