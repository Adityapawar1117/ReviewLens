"""Interactive claim-to-evidence viewer for Streamlit (Feature F1)."""
from __future__ import annotations

import html
import logging
from typing import List, Optional

from core.contracts import EvidencePayload, KPIStore
from llm.schemas import Claim, ClaimCheck, GuardrailIssue, VerificationSummary

logger = logging.getLogger(__name__)


def render_verification_header(
    verification: VerificationSummary,
    structural_issues: Optional[List[GuardrailIssue]] = None,
) -> None:
    """Render the primary 'N of M claims verified' header with accessible metric badges."""
    import streamlit as st

    total = verification.total_claims
    verified = verification.verified
    flagged = verification.flagged
    struct_count = len(structural_issues or [])

    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        st.markdown(
            f"""
            <div style="background-color: #19191C; border: 1px solid #303036; border-radius: 8px; padding: 16px 20px;">
                <div style="color: #A1A1AA; font-size: 0.85rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em;">
                    Verification Summary
                </div>
                <div style="font-size: 1.75rem; font-weight: 700; color: #F5F5F5; margin-top: 4px;">
                    {verified} of {total} claims verified
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        badge_bg = "#064E3B" if flagged == 0 else "#78350F"
        badge_border = "#059669" if flagged == 0 else "#D97706"
        badge_text = "#A7F3D0" if flagged == 0 else "#FDE68A"
        flagged_label = "0 Flagged Claims" if flagged == 0 else f"{flagged} Flagged Claims"

        st.markdown(
            f"""
            <div style="background-color: #19191C; border: 1px solid #303036; border-radius: 8px; padding: 16px 20px;">
                <div style="color: #A1A1AA; font-size: 0.85rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em;">
                    Claim Status
                </div>
                <div style="margin-top: 6px;">
                    <span style="background-color: {badge_bg}; border: 1px solid {badge_border}; color: {badge_text}; font-size: 0.95rem; font-weight: 600; padding: 4px 10px; border-radius: 6px;">
                        {flagged_label}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        struct_bg = "#141416" if struct_count == 0 else "#78350F"
        struct_border = "#303036" if struct_count == 0 else "#D97706"
        struct_text = "#A1A1AA" if struct_count == 0 else "#FDE68A"
        struct_label = "0 Structural Issues" if struct_count == 0 else f"{struct_count} Structural Issue(s)"

        st.markdown(
            f"""
            <div style="background-color: #19191C; border: 1px solid #303036; border-radius: 8px; padding: 16px 20px;">
                <div style="color: #A1A1AA; font-size: 0.85rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em;">
                    Report Structure
                </div>
                <div style="margin-top: 6px;">
                    <span style="background-color: {struct_bg}; border: 1px solid {struct_border}; color: {struct_text}; font-size: 0.95rem; font-weight: 600; padding: 4px 10px; border-radius: 6px;">
                        {struct_label}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if structural_issues:
        st.markdown("<div style='margin-top: 12px;'></div>", unsafe_allow_html=True)
        for issue in structural_issues:
            st.warning(f"Structural Issue: {issue.message}", icon="⚠️")


def render_claim_evidence(
    claim: Claim,
    payload: EvidencePayload,
    kpi_store: KPIStore,
    claim_check: Optional[ClaimCheck] = None,
) -> None:
    """Render a claim card with verification badges and an evidence traceability expander."""
    import streamlit as st

    is_verified = claim_check.status == "verified" if claim_check else True

    # Accessible semantic badges (independent of red branding)
    if is_verified:
        status_bg = "#064E3B"
        status_border = "#059669"
        status_color = "#A7F3D0"
        status_label = "Verified"
    else:
        status_bg = "#78350F"
        status_border = "#D97706"
        status_color = "#FDE68A"
        status_label = "Flagged"

    claim_type_label = claim.claim_type.value.capitalize()

    # Claim Card header
    st.markdown(
        f"""
        <div style="background-color: #19191C; border: 1px solid #303036; border-radius: 8px 8px 0 0; padding: 12px 16px; display: flex; justify-content: space-between; align-items: center; margin-top: 12px;">
            <div>
                <span style="color: #E53935; font-family: monospace; font-weight: 700; font-size: 0.95rem;">{claim.claim_id}</span>
                <span style="background-color: #141416; border: 1px solid #303036; color: #A1A1AA; font-size: 0.8rem; padding: 2px 8px; border-radius: 4px; margin-left: 8px;">
                    {claim_type_label}
                </span>
            </div>
            <span style="background-color: {status_bg}; border: 1px solid {status_border}; color: {status_color}; font-size: 0.8rem; font-weight: 600; padding: 2px 10px; border-radius: 6px;">
                {status_label}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # If flagged, display issues box
    if not is_verified and claim_check and claim_check.issues:
        for issue in claim_check.issues:
            st.markdown(
                f"""
                <div style="background-color: #241414; border-left: 4px solid #F59E0B; border-right: 1px solid #303036; padding: 8px 16px; color: #FDE68A; font-size: 0.85rem;">
                    <strong>[{issue.code.value}]:</strong> {html.escape(issue.message)}
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Traceability expander
    with st.expander(f"Traceability & Evidence ({claim.claim_id})"):
        # 1. KPI Evidence
        st.markdown("<div style='color: #F5F5F5; font-weight: 600; font-size: 0.9rem; margin-bottom: 6px;'>Supporting KPI References</div>", unsafe_allow_html=True)
        if claim.kpi_refs:
            kpi_cols = st.columns(min(len(claim.kpi_refs), 3))
            for i, key in enumerate(claim.kpi_refs):
                col = kpi_cols[i % len(kpi_cols)]
                with col:
                    if kpi_store.has(key):
                        kpi_obj = kpi_store.get(key)
                        st.markdown(
                            f"""
                            <div style="background-color: #141416; border: 1px solid #303036; border-radius: 6px; padding: 8px 12px; margin-bottom: 8px;">
                                <div style="color: #A1A1AA; font-size: 0.75rem;">{html.escape(kpi_obj.label)}</div>
                                <div style="color: #F5F5F5; font-size: 1.1rem; font-weight: 700; margin-top: 2px;">{kpi_obj.display()}</div>
                                <div style="color: #71717A; font-family: monospace; font-size: 0.7rem; margin-top: 2px;">{html.escape(key)}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div style="background-color: #241414; border: 1px solid #D97706; border-radius: 6px; padding: 8px 12px; margin-bottom: 8px;">
                                <div style="color: #FDE68A; font-size: 0.8rem; font-weight: 600;">Unknown KPI Key</div>
                                <div style="color: #A1A1AA; font-family: monospace; font-size: 0.7rem;">{html.escape(key)}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
        else:
            st.markdown("<div style='color: #71717A; font-size: 0.85rem; font-style: italic; margin-bottom: 8px;'>No KPI references declared for this claim.</div>", unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)

        # 2. Review Evidence
        st.markdown("<div style='color: #F5F5F5; font-weight: 600; font-size: 0.9rem; margin-bottom: 6px;'>Cited Review Evidence Items</div>", unsafe_allow_html=True)
        if claim.evidence_ids:
            evidence_map = {e.evidence_id: e for e in payload.evidence_items}
            for eid in claim.evidence_ids:
                if eid in evidence_map:
                    item = evidence_map[eid]
                    pol_color = "#10B981" if str(item.polarity).lower() == "positive" else ("#EF4444" if str(item.polarity).lower() == "negative" else "#A1A1AA")
                    rating_display = f"{item.rating:.1f} ★" if item.rating is not None else "N/A"
                    escaped_snippet = html.escape(item.snippet)

                    st.markdown(
                        f"""
                        <div style="background-color: #141416; border: 1px solid #303036; border-radius: 6px; padding: 10px 14px; margin-bottom: 8px;">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                                <div>
                                    <span style="color: #E53935; font-family: monospace; font-weight: 600; font-size: 0.85rem;">{item.evidence_id}</span>
                                    <span style="color: #71717A; font-size: 0.8rem; margin-left: 8px;">Review ID: {html.escape(item.review_id)}</span>
                                    <span style="color: #A1A1AA; font-size: 0.8rem; margin-left: 8px;">Aspect: <strong>{html.escape(item.aspect_id or 'General')}</strong></span>
                                </div>
                                <div>
                                    <span style="color: {pol_color}; font-size: 0.8rem; font-weight: 600; text-transform: capitalize;">{html.escape(str(item.polarity.value if hasattr(item.polarity, 'value') else item.polarity))}</span>
                                    <span style="color: #F5F5F5; font-size: 0.8rem; margin-left: 8px;">{rating_display}</span>
                                </div>
                            </div>
                            <div style="color: #D4D4D8; font-size: 0.85rem; font-style: italic; line-height: 1.4; border-left: 2px solid #E53935; padding-left: 8px;">
                                "{escaped_snippet}"
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div style="background-color: #241414; border: 1px solid #D97706; border-radius: 6px; padding: 10px 14px; margin-bottom: 8px;">
                            <div style="color: #FDE68A; font-size: 0.85rem; font-weight: 600;">
                                Unresolved Evidence ID: <span style="font-family: monospace;">{html.escape(eid)}</span> (not found in EvidencePayload)
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.markdown("<div style='color: #71717A; font-size: 0.85rem; font-style: italic;'>No review evidence items cited for this claim.</div>", unsafe_allow_html=True)
