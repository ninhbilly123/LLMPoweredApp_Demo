"""Token measurement utility for the Issue Triage sample input."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass

from dotenv import load_dotenv
from google import genai
from google.genai import types

from .prompts import SYSTEM_INSTRUCTION, build_user_prompt
from .schemas import IssueTriage
from .tools import TRIAGE_TOOLS, lookup_component_sla

SAMPLE_ISSUE = (
    "Production checkout API is returning HTTP 500 for 100% of users since 14:05 UTC "
    "after release v2.18.0. Customers cannot complete payments on web or mobile, "
    "and Stripe webhook retries are failing with database connection timeout errors."
)

SAMPLE_TOOL_CALL_JSON = json.dumps(
    {"name": "lookup_component_sla", "args": {"component": "payments"}},
    ensure_ascii=False,
)

SAMPLE_TOOL_RESULT_JSON = json.dumps(
    lookup_component_sla("payments"),
    ensure_ascii=False,
)

SAMPLE_FINAL_OUTPUT_JSON = json.dumps(
    {
        "status": "classified",
        "severity": "P0",
        "component": "payments",
        "needs_urgent_response": True,
        "reason": (
            "100% of users cannot complete checkout on production due to HTTP 500 and DB timeout "
            "errors in the tier-0 payments component (15-minute SLA)."
        ),
    },
    ensure_ascii=False,
)


@dataclass
class TokenMeasurement:
    """Measured token counts for each component of a sample triage request."""

    method: str
    model: str
    system_instruction_tokens: int
    user_prompt_tokens: int
    tool_declaration_tokens: int
    response_schema_tokens: int
    tool_call_output_tokens: int
    tool_result_input_tokens: int
    final_output_tokens: int

    @property
    def call1_input_tokens(self) -> int:
        return self.system_instruction_tokens + self.user_prompt_tokens + self.tool_declaration_tokens

    @property
    def call1_output_tokens(self) -> int:
        return self.tool_call_output_tokens

    @property
    def call2_input_tokens(self) -> int:
        return (
            self.system_instruction_tokens
            + self.user_prompt_tokens
            + self.tool_call_output_tokens
            + self.tool_result_input_tokens
            + self.response_schema_tokens
        )

    @property
    def call2_output_tokens(self) -> int:
        return self.final_output_tokens

    @property
    def total_input_tokens(self) -> int:
        return self.call1_input_tokens + self.call2_input_tokens

    @property
    def total_output_tokens(self) -> int:
        return self.call1_output_tokens + self.call2_output_tokens


def estimate_tokens_offline(text: str) -> int:
    """Deterministic SentencePiece-like token estimator (~1.3 tokens/word or ~4 chars/token)."""
    if not text:
        return 0
    # Split words and punctuation roughly like subword tokenizers
    pieces = re.findall(r"\w+|[^\w\s]", text)
    char_based = math.ceil(len(text) / 3.8)
    piece_based = math.ceil(len(pieces) * 1.15)
    return max(1, round((char_based + piece_based) / 2))


def measure_sample_tokens(model: str = "gemini-3.5-flash-lite") -> TokenMeasurement:
    """Measure tokens via Gemini count_tokens API if GEMINI_API_KEY is set, else offline estimator."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    user_prompt = build_user_prompt(SAMPLE_ISSUE)
    schema_json = json.dumps(IssueTriage.model_json_schema(), ensure_ascii=False)
    tool_decl_json = json.dumps(
        {
            "name": "lookup_component_sla",
            "description": (
                "Tra cuu SLA, doi phu trach (owner_team), tier va danh sach muc severity can on-call "
                "cua mot component phan mem trong he thong."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "component": {
                        "type": "string",
                        "description": (
                            "Ten component can tra cuu, vi du: auth, payments, database, api, "
                            "frontend, notifications, infra."
                        ),
                    }
                },
                "required": ["component"],
            },
        },
        ensure_ascii=False,
    )

    if api_key and api_key != "your_gemini_api_key_here":
        client = genai.Client(api_key=api_key)

        def api_count(text: str) -> int:
            res = client.models.count_tokens(model=model, contents=text)
            return int(res.total_tokens or 0)

        # Count with tool declarations using full GenerateContentConfig when supported
        sys_tok = api_count(SYSTEM_INSTRUCTION)
        user_tok = api_count(user_prompt)
        tool_decl_tok = api_count(tool_decl_json)
        schema_tok = api_count(schema_json)
        call_out_tok = api_count(SAMPLE_TOOL_CALL_JSON)
        result_in_tok = api_count(SAMPLE_TOOL_RESULT_JSON)
        final_out_tok = api_count(SAMPLE_FINAL_OUTPUT_JSON)
        method = "Gemini API count_tokens()"
    else:
        sys_tok = estimate_tokens_offline(SYSTEM_INSTRUCTION)
        user_tok = estimate_tokens_offline(user_prompt)
        tool_decl_tok = estimate_tokens_offline(tool_decl_json)
        schema_tok = estimate_tokens_offline(schema_json)
        call_out_tok = estimate_tokens_offline(SAMPLE_TOOL_CALL_JSON)
        result_in_tok = estimate_tokens_offline(SAMPLE_TOOL_RESULT_JSON)
        final_out_tok = estimate_tokens_offline(SAMPLE_FINAL_OUTPUT_JSON)
        method = "Offline subword estimator (chua co GEMINI_API_KEY)"

    return TokenMeasurement(
        method=method,
        model=model,
        system_instruction_tokens=sys_tok,
        user_prompt_tokens=user_tok,
        tool_declaration_tokens=tool_decl_tok,
        response_schema_tokens=schema_tok,
        tool_call_output_tokens=call_out_tok,
        tool_result_input_tokens=result_in_tok,
        final_output_tokens=final_out_tok,
    )


if __name__ == "__main__":
    m = measure_sample_tokens()
    print(f"Method : {m.method}")
    print(f"Model  : {m.model}")
    print(f"System instruction tokens : {m.system_instruction_tokens}")
    print(f"User prompt tokens        : {m.user_prompt_tokens}")
    print(f"Tool declaration tokens   : {m.tool_declaration_tokens}")
    print(f"Response schema tokens    : {m.response_schema_tokens}")
    print(f"Call 1 input / output     : {m.call1_input_tokens} / {m.call1_output_tokens}")
    print(f"Call 2 input / output     : {m.call2_input_tokens} / {m.call2_output_tokens}")
    print(f"TOTAL input / output      : {m.total_input_tokens} / {m.total_output_tokens}")
