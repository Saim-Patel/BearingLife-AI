"""SCADA-styled KPI cards, stage badges, and maintenance advisories."""

from __future__ import annotations

from typing import Dict

import streamlit as st

STAGE_STYLE: Dict[int, Dict[str, str]] = {
    0: {
        "label": "HEALTHY",
        "color": "#2EE59D",
        "bg": "rgba(46, 229, 157, 0.14)",
        "border": "rgba(46, 229, 157, 0.45)",
        "action": "Continue scheduled condition monitoring (normal lubrication & load).",
    },
    1: {
        "label": "EARLY DEGRADATION",
        "color": "#00D4FF",
        "bg": "rgba(0, 212, 255, 0.14)",
        "border": "rgba(0, 212, 255, 0.45)",
        "action": "Increase inspection cadence; check lubricant viscosity and bearing housing temperature.",
    },
    2: {
        "label": "MODERATE FAULT",
        "color": "#FFB84D",
        "bg": "rgba(255, 184, 77, 0.16)",
        "border": "rgba(255, 184, 77, 0.50)",
        "action": "Schedule bearing replacement during next planned maintenance window; order spares.",
    },
    3: {
        "label": "CRITICAL FAILURE",
        "color": "#FF4D6D",
        "bg": "rgba(255, 77, 109, 0.18)",
        "border": "rgba(255, 77, 109, 0.55)",
        "action": "IMMEDIATE INTERVENTION REQUIRED: reduce load/RPM and initiate controlled shutdown.",
    },
}


def inject_custom_css() -> None:
    """Inject clean industrial-precision dark SCADA styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        .scada-header {
            background: linear-gradient(135deg, #0F1A2E 0%, #15253E 60%, #0E2239 100%);
            border: 1px solid #233754;
            border-radius: 12px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .scada-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F0F6FC;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .scada-subtitle {
            font-size: 0.88rem;
            color: #9BB0C9;
            margin: 0.2rem 0 0 0;
        }
        .kpi-card {
            background: #131C2E;
            border: 1px solid #22324D;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            height: 100%;
        }
        .kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #8BA1BC;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F0F6FC;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
        }
        .kpi-delta {
            font-size: 0.78rem;
            color: #9BB0C9;
            margin-top: 0.25rem;
        }
        .stage-pill {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
        }
        .advisory-box {
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-top: 0.6rem;
            font-size: 0.88rem;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "", accent: str = "#00D4FF") -> None:
    """Render a compact SCADA telemetry KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 2px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stage_advisory(stage_id: int, fault_hint: str = "") -> None:
    """Render degradation stage status banner and maintenance action advisory."""
    style = STAGE_STYLE.get(int(stage_id), STAGE_STYLE[0])
    extra = f"<br/><strong>Fault Signature:</strong> {fault_hint}" if fault_hint else ""
    st.markdown(
        f"""
        <div class="advisory-box" style="background:{style['bg']}; border:1px solid {style['border']}; color:#E8F1FA;">
            <span class="stage-pill" style="background:{style['bg']}; color:{style['color']}; border:1px solid {style['border']};">
                STAGE {stage_id}: {style['label']}
            </span>
            <div style="margin-top:0.5rem;">
                <strong>Recommended Maintenance Action:</strong> {style['action']}{extra}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
