"""Linear Issue Triage execution flow with explicit tool trace and Pydantic validation.

No agent loop, no ReAct/planning, no retry/backoff, no RAG, no memory/state, no multi-tool orchestration.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

from .prompts import SYSTEM_INSTRUCTION, build_user_prompt
from .schemas import IssueTriage, validate_triage_output
from .tools import TRIAGE_TOOLS, execute_tool

DEFAULT_MODEL = "gemini-3.5-flash-lite"


@dataclass
class TraceEvent:
    """Single step in the linear triage execution trace."""

    stage: str
    payload: Any


@dataclass
class TriageRunResult:
    """Result of a single issue triage run, including validated output, trace, and token usage."""

    triage: IssueTriage
    trace: list[TraceEvent] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = DEFAULT_MODEL


def _print_trace(stage: str, payload: Any, printer: Callable[[str], None] = print) -> None:
    """Format and print a single trace step."""
    if isinstance(payload, (dict, list)):
        formatted = json.dumps(payload, ensure_ascii=False, indent=2)
    else:
        formatted = str(payload)
    printer(f"\n[{stage}]\n{formatted}")


def _extract_usage(response: Any) -> tuple[int, int]:
    """Safely extract prompt and candidate token counts from a Gemini response."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0
    prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
    output_tokens = getattr(usage, "candidates_token_count", 0) or 0
    return int(prompt_tokens), int(output_tokens)


def create_gemini_client() -> tuple[genai.Client, str]:
    """Load environment variables and instantiate the Gemini API client."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "Thieu GEMINI_API_KEY hop le. Hay sao chep .env.example thanh .env "
            "va dien GEMINI_API_KEY that, hoac chay voi co --mock de xem demo offline."
        )
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return genai.Client(api_key=api_key), model


def triage_issue(
    issue_description: str,
    *,
    client: Optional[genai.Client] = None,
    model: Optional[str] = None,
    printer: Callable[[str], None] = print,
) -> TriageRunResult:
    """Run linear Issue Triage against Gemini API with explicit 4-step trace."""
    if client is None:
        client, resolved_model = create_gemini_client()
        model = model or resolved_model
    else:
        model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    trace: list[TraceEvent] = []
    total_input_tokens = 0
    total_output_tokens = 0

    user_prompt = build_user_prompt(issue_description)
    user_content = types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])

    # Buoc 1: Goi LLM voi system_instruction tach biet input + 1 tool duy nhat (tat auto-calling)
    first_response = client.models.generate_content(
        model=model,
        contents=[user_content],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=TRIAGE_TOOLS,
            temperature=0.0,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        ),
    )
    in_tok, out_tok = _extract_usage(first_response)
    total_input_tokens += in_tok
    total_output_tokens += out_tok

    function_calls = first_response.function_calls or []

    if function_calls:
        # Chi xu ly 1 tool call don gian (khong agent loop, khong multi-tool orchestration)
        call = function_calls[0]
        tool_name = call.name or ""
        tool_args = dict(call.args or {})

        # Trace 1: tool_call
        call_payload = {"tool_name": tool_name, "arguments": tool_args}
        trace.append(TraceEvent(stage="TRACE 1/4: tool_call", payload=call_payload))
        _print_trace("TRACE 1/4: tool_call", call_payload, printer=printer)

        # Trace 2: application executes
        exec_msg = f"Application executing {tool_name}({json.dumps(tool_args, ensure_ascii=False)})"
        trace.append(TraceEvent(stage="TRACE 2/4: application executes", payload=exec_msg))
        _print_trace("TRACE 2/4: application executes", exec_msg, printer=printer)

        tool_result = execute_tool(tool_name, tool_args)

        # Trace 3: tool_result
        trace.append(TraceEvent(stage="TRACE 3/4: tool_result", payload=tool_result))
        _print_trace("TRACE 3/4: tool_result", tool_result, printer=printer)

        # Gui ket qua tool lai cho model de sinh Structured Output (IssueTriage)
        model_call_content = first_response.candidates[0].content
        tool_response_part = types.Part.from_function_response(
            name=tool_name,
            response={"result": tool_result},
        )
        tool_response_content = types.Content(role="tool", parts=[tool_response_part])

        final_response = client.models.generate_content(
            model=model,
            contents=[user_content, model_call_content, tool_response_content],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=IssueTriage,
            ),
        )
        in_tok, out_tok = _extract_usage(final_response)
        total_input_tokens += in_tok
        total_output_tokens += out_tok
        raw_json = final_response.text or ""
    else:
        # Khong co tool call (vd: out_of_scope hoac insufficient_data)
        trace.append(TraceEvent(stage="TRACE 1/4: tool_call", payload="None (model skipped tool call)"))
        _print_trace("TRACE 1/4: tool_call", "None (model skipped tool call)", printer=printer)

        trace.append(TraceEvent(stage="TRACE 2/4: application executes", payload="None"))
        _print_trace("TRACE 2/4: application executes", "None", printer=printer)

        trace.append(TraceEvent(stage="TRACE 3/4: tool_result", payload="None"))
        _print_trace("TRACE 3/4: tool_result", "None", printer=printer)

        final_response = client.models.generate_content(
            model=model,
            contents=[user_content],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=IssueTriage,
            ),
        )
        in_tok, out_tok = _extract_usage(final_response)
        total_input_tokens += in_tok
        total_output_tokens += out_tok
        raw_json = final_response.text or ""

    # Validate output o phia application bang Pydantic (khong dung regex/substring)
    triage = validate_triage_output(raw_json)

    # Trace 4: final response
    final_payload = triage.model_dump()
    trace.append(TraceEvent(stage="TRACE 4/4: final response", payload=final_payload))
    _print_trace("TRACE 4/4: final response", final_payload, printer=printer)

    return TriageRunResult(
        triage=triage,
        trace=trace,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        model=model,
    )


def triage_issue_mock(
    issue_description: str,
    *,
    printer: Callable[[str], None] = print,
) -> TriageRunResult:
    """Offline demo mode simulating LLM tool_call and structured JSON without calling network.

    Executes the real application tool and real Pydantic validation so the full trace can be verified.
    """
    trace: list[TraceEvent] = []
    lowered = issue_description.lower()

    if any(word in lowered for word in ("coffee", "lunch", "nha ve sinh", "tra sua", "nghi phep")):
        tool_call = None
        simulated_json = json.dumps(
            {
                "status": "out_of_scope",
                "severity": None,
                "component": None,
                "needs_urgent_response": False,
                "reason": "Yeu cau khong lien quan den loi phan mem hay van hanh he thong.",
            },
            ensure_ascii=False,
        )
    elif len(issue_description.strip().split()) < 6:
        tool_call = None
        simulated_json = json.dumps(
            {
                "status": "insufficient_data",
                "severity": None,
                "component": None,
                "needs_urgent_response": False,
                "reason": "Mo ta qua ngan, thieu buoc tai hien, pham vi anh huong va thanh phan loi.",
            },
            ensure_ascii=False,
        )
    else:
        component = "payments" if any(k in lowered for k in ("checkout", "payment", "thanh toan", "stripe")) else (
            "auth" if any(k in lowered for k in ("login", "oauth", "dang nhap", "token")) else "frontend"
        )
        tool_call = {"tool_name": "lookup_component_sla", "arguments": {"component": component}}

        trace.append(TraceEvent(stage="TRACE 1/4: tool_call", payload=tool_call))
        _print_trace("TRACE 1/4: tool_call", tool_call, printer=printer)

        exec_msg = f"Application executing lookup_component_sla({json.dumps(tool_call['arguments'], ensure_ascii=False)})"
        trace.append(TraceEvent(stage="TRACE 2/4: application executes", payload=exec_msg))
        _print_trace("TRACE 2/4: application executes", exec_msg, printer=printer)

        tool_result = execute_tool(tool_call["tool_name"], tool_call["arguments"])

        trace.append(TraceEvent(stage="TRACE 3/4: tool_result", payload=tool_result))
        _print_trace("TRACE 3/4: tool_result", tool_result, printer=printer)

        is_outage = any(k in lowered for k in ("500", "down", "all users", "toan bo", "crash", "cannot pay"))
        severity = "P0" if (is_outage and tool_result["tier"] == "tier-0") else ("P1" if is_outage else "P3")
        needs_urgent = severity in tool_result["on_call_required_for"]

        simulated_json = json.dumps(
            {
                "status": "classified",
                "severity": severity,
                "component": component,
                "needs_urgent_response": needs_urgent,
                "reason": (
                    f"Component '{component}' thuoc {tool_result['tier']} "
                    f"(owner: {tool_result['owner_team']}, SLA {tool_result['sla_response_minutes']}m). "
                    f"Phan loai muc {severity} dua tren pham vi anh huong."
                ),
            },
            ensure_ascii=False,
        )

    if tool_call is None:
        trace.append(TraceEvent(stage="TRACE 1/4: tool_call", payload="None (model skipped tool call)"))
        _print_trace("TRACE 1/4: tool_call", "None (model skipped tool call)", printer=printer)
        trace.append(TraceEvent(stage="TRACE 2/4: application executes", payload="None"))
        _print_trace("TRACE 2/4: application executes", "None", printer=printer)
        trace.append(TraceEvent(stage="TRACE 3/4: tool_result", payload="None"))
        _print_trace("TRACE 3/4: tool_result", "None", printer=printer)

    triage = validate_triage_output(simulated_json)
    final_payload = triage.model_dump()
    trace.append(TraceEvent(stage="TRACE 4/4: final response", payload=final_payload))
    _print_trace("TRACE 4/4: final response", final_payload, printer=printer)

    return TriageRunResult(
        triage=triage,
        trace=trace,
        input_tokens=0,
        output_tokens=0,
        model=f"{DEFAULT_MODEL} (mock)",
    )
