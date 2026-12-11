"""Simple single tool declaration and application-side execution for Issue Triage."""

from __future__ import annotations

from typing import Any

from google.genai import types

# Danh muc SLA noi bo cua he thong (application-owned data)
COMPONENT_SLA_CATALOG: dict[str, dict[str, Any]] = {
    "auth": {
        "owner_team": "Identity & Security",
        "tier": "tier-0",
        "on_call_required_for": ["P0", "P1"],
        "sla_response_minutes": 15,
    },
    "payments": {
        "owner_team": "Billing & Checkout",
        "tier": "tier-0",
        "on_call_required_for": ["P0", "P1"],
        "sla_response_minutes": 15,
    },
    "database": {
        "owner_team": "Data Platform",
        "tier": "tier-0",
        "on_call_required_for": ["P0", "P1"],
        "sla_response_minutes": 15,
    },
    "api": {
        "owner_team": "Core Backend",
        "tier": "tier-1",
        "on_call_required_for": ["P0", "P1"],
        "sla_response_minutes": 30,
    },
    "infra": {
        "owner_team": "SRE / Cloud Infra",
        "tier": "tier-0",
        "on_call_required_for": ["P0", "P1"],
        "sla_response_minutes": 15,
    },
    "notifications": {
        "owner_team": "Messaging",
        "tier": "tier-2",
        "on_call_required_for": ["P0"],
        "sla_response_minutes": 60,
    },
    "frontend": {
        "owner_team": "Web Experience",
        "tier": "tier-2",
        "on_call_required_for": ["P0"],
        "sla_response_minutes": 60,
    },
}


def lookup_component_sla(component: str) -> dict[str, Any]:
    """Tra cuu thong tin SLA va muc do uu tien on-call cua mot component phan mem."""
    normalized = component.strip().lower()
    if normalized in COMPONENT_SLA_CATALOG:
        return {
            "found": True,
            "component": normalized,
            **COMPONENT_SLA_CATALOG[normalized],
        }
    return {
        "found": False,
        "component": normalized,
        "owner_team": "General Engineering",
        "tier": "tier-2",
        "on_call_required_for": ["P0"],
        "sla_response_minutes": 120,
    }


LOOKUP_COMPONENT_SLA_DECLARATION = types.FunctionDeclaration(
    name="lookup_component_sla",
    description=(
        "Tra cuu SLA, doi phu trach (owner_team), tier va danh sach muc severity can on-call "
        "cua mot component phan mem trong he thong."
    ),
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "component": types.Schema(
                type=types.Type.STRING,
                description=(
                    "Ten component can tra cuu, vi du: auth, payments, database, api, "
                    "frontend, notifications, infra."
                ),
            )
        },
        required=["component"],
    ),
)

TRIAGE_TOOLS = [types.Tool(function_declarations=[LOOKUP_COMPONENT_SLA_DECLARATION])]


def execute_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Application-side dispatcher executing the single declared tool."""
    if tool_name != "lookup_component_sla":
        raise ValueError(f"Unsupported tool requested by model: {tool_name}")

    component = arguments.get("component")
    if not isinstance(component, str) or not component.strip():
        raise ValueError("Tool 'lookup_component_sla' requires a non-empty string argument 'component'.")

    return lookup_component_sla(component=component)
