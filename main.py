"""CLI entrypoint for the Issue Triage mini-app (BTVN#1)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running `python main.py` directly without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from issue_triage.token_counter import SAMPLE_ISSUE, measure_sample_tokens
from issue_triage.triage import triage_issue, triage_issue_mock

DEMO_ISSUES: list[tuple[str, str]] = [
    ("Case 1 - Production Outage (P0)", SAMPLE_ISSUE),
    (
        "Case 2 - Minor UI Typo (P3)",
        "On the Settings > Profile page, the 'Save Changes' button label has a small typo: 'Svae Changes'. "
        "Clicking the button still saves the user profile normally.",
    ),
    ("Case 3 - Insufficient Data", "App bi loi roi"),
    ("Case 4 - Out of Scope", "Chieu nay cong ty co dat tra sua khong?"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Issue Triage mini-app (Gemini + Pydantic)")
    parser.add_argument(
        "--issue",
        type=str,
        default=None,
        help="Mo ta issue phan mem can phan loai. Neu bo trong se chay bo 4 sample issues.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Chay che do offline demo (khong goi API) nhung van chay tool va Pydantic validation that.",
    )
    parser.add_argument(
        "--count-tokens",
        action="store_true",
        help="Do so token cua input mau va in bang tong hop.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.count_tokens:
        m = measure_sample_tokens()
        print("=== DO TOKEN INPUT MAU ===")
        print(f"Phuong phap             : {m.method}")
        print(f"Model                   : {m.model}")
        print(f"System instruction      : {m.system_instruction_tokens} tokens")
        print(f"User prompt (sample)    : {m.user_prompt_tokens} tokens")
        print(f"Tool declaration        : {m.tool_declaration_tokens} tokens")
        print(f"Response JSON schema    : {m.response_schema_tokens} tokens")
        print(f"Turn 1 (tool decision)  : {m.call1_input_tokens} in / {m.call1_output_tokens} out")
        print(f"Turn 2 (final triage)   : {m.call2_input_tokens} in / {m.call2_output_tokens} out")
        print(f"TONG CONG / 1 ISSUE     : {m.total_input_tokens} in / {m.total_output_tokens} out")
        return

    runner = triage_issue_mock if args.mock else triage_issue

    if args.issue:
        cases = [("Custom Issue", args.issue)]
    else:
        cases = DEMO_ISSUES

    for title, text in cases:
        print("=" * 72)
        print(f"INPUT ({title}):")
        print(text)
        print("-" * 72)
        result = runner(text)
        if result.input_tokens or result.output_tokens:
            print(
                f"\n[USAGE] model={result.model} | "
                f"input_tokens={result.input_tokens} | output_tokens={result.output_tokens}"
            )


if __name__ == "__main__":
    main()
