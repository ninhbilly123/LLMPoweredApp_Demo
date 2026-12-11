"""Pydantic schema and application-level validation for Issue Triage."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

IssueStatus = Literal["classified", "insufficient_data", "out_of_scope"]
SeverityLevel = Literal["P0", "P1", "P2", "P3"]


class TriageValidationError(ValueError):
    """Raised when LLM output fails schema or application-level business validation."""


class IssueTriage(BaseModel):
    """Structured triage output returned by the LLM and validated by the application."""

    model_config = ConfigDict(extra="forbid")

    status: IssueStatus = Field(
        description=(
            "Trang thai phan loai issue: "
            "'classified' (du thong tin de phan loai), "
            "'insufficient_data' (thieu thong tin de danh gia), "
            "hoac 'out_of_scope' (khong phai issue phan mem)."
        )
    )
    severity: Optional[SeverityLevel] = Field(
        default=None,
        description=(
            "Muc do nghiem trong: P0 (sanh/downtime nghiem trong), P1 (loi chuc nang chinh), "
            "P2 (loi trung binh/co workaround), P3 (loi nho/UI/typo), "
            "hoac null neu status khac 'classified'."
        ),
    )
    component: Optional[str] = Field(
        default=None,
        description="Ten thanh phan/module bi anh huong (vd: auth, payments, database, api, frontend, infra).",
    )
    needs_urgent_response: bool = Field(
        description="True neu can doi on-call xu ly khan cap (P0 hoac P1 anh huong rong), nguoc lai False."
    )
    reason: str = Field(
        min_length=5,
        description="Giai thich ngan gon, ro rang ly do chon status, severity va component.",
    )

    @model_validator(mode="after")
    def validate_business_rules(self) -> "IssueTriage":
        """Application-level cross-field consistency checks."""
        if not self.reason.strip():
            raise ValueError("reason khong duoc de trong.")

        if self.status == "classified":
            if self.severity is None:
                raise ValueError("Khi status='classified', severity bat buoc phai la P0, P1, P2 hoac P3.")
            if not self.component or not self.component.strip():
                raise ValueError("Khi status='classified', component khong duoc de trong.")
        else:
            if self.severity is not None:
                raise ValueError(f"Khi status='{self.status}', severity bat buoc phai la null.")
            if self.needs_urgent_response:
                raise ValueError(f"Khi status='{self.status}', needs_urgent_response phai la false.")

        if self.severity == "P0" and not self.needs_urgent_response:
            raise ValueError("Issue muc P0 bat buoc phai co needs_urgent_response=true.")

        if self.severity == "P3" and self.needs_urgent_response:
            raise ValueError("Issue muc P3 khong duoc dat needs_urgent_response=true.")

        return self


def validate_triage_output(raw_json: str) -> IssueTriage:
    """Validate raw JSON text from the LLM strictly using Pydantic (no regex/substring parsing)."""
    if not raw_json or not raw_json.strip():
        raise TriageValidationError("Output tu LLM rong, khong the validate.")

    try:
        return IssueTriage.model_validate_json(raw_json)
    except ValidationError as exc:
        raise TriageValidationError(f"Output tu LLM khong hop le theo schema/business rules:\n{exc}") from exc
