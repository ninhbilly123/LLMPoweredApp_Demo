# Issue Triage Mini-App (BTVN#1)

Mini-app phân loại software issue sử dụng **Google Gemini API (`gemini-3.5-flash-lite`)** và **Pydantic v2**, đáp ứng đầy đủ yêu cầu của BTVN#1:

- Tách biệt `SYSTEM_INSTRUCTION` và user input (`<issue_description>`) trong `src/issue_triage/prompts.py`.
- Structured Output theo schema `IssueTriage` (`status`, `severity`, `component`, `needs_urgent_response`, `reason`) và validate ở phía application bằng Pydantic (`src/issue_triage/schemas.py`) — **không parse severity bằng substring hoặc regex**.
- Khai báo 1 tool đơn giản `lookup_component_sla(component)` (`src/issue_triage/tools.py`) và tắt auto-calling để ứng dụng tự thực thi.
- In rõ trace 4 bước tuyến tính: `tool_call` → `application executes` → `tool_result` → `final response` (`src/issue_triage/triage.py`).
- Không dùng agent loop / ReAct / retry-backoff / RAG / memory / multi-tool orchestration.
- Báo cáo đo token và ước tính chi phí 10.000 issue/tháng tại `docs/uoc_tinh_chi_phi.html`.

## Cài đặt

```bash
# 1. Cài dependencies bằng uv
uv sync

# 2. Tạo file .env từ mẫu và điền GEMINI_API_KEY thật (KHÔNG commit .env)
cp .env.example .env
```

## Cách chạy

```bash
# Chạy demo offline (không cần API key, vẫn chạy tool và Pydantic validation thật)
uv run python main.py --mock

# Chạy với Gemini API thật (cần GEMINI_API_KEY trong .env)
uv run python main.py

# Phân loại 1 issue cụ thể
uv run python main.py --issue "Production checkout returns HTTP 500 for all users after deploy."

# Đo token cho input mẫu
uv run python main.py --count-tokens

# Chạy unit tests
uv run pytest -v
```
