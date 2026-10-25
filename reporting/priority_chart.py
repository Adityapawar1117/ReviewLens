"""Aspect priority matrix charts in Plotly and sortable tables (Feature F3)."""
from __future__ import annotations

import logging
from typing import Any, List, Optional

import pandas as pd

from core.contracts import AspectStat

logger = logging.getLogger(__name__)

MANDATORY_FOOTNOTE = "Rating impact reflects association, not causation."


def create_priority_chart(
    aspects: List[AspectStat],
    interactive: bool = True,
    negative_threshold: Optional[float] = None,
) -> Any:
    """Create an interactive Plotly figure for the aspect priority matrix.

    X-axis: mention_pct (Frequency)
    Y-axis: negative_pct (Negative Share)
    Quadrant thresholds: median mention_pct among eligible aspects and configured negative_threshold.
    Low-support aspects are visually greyed out without removing them.
    If fewer than two eligible aspects exist, no quadrant lines or quadrant labels are shown.
    """
    import plotly.graph_objects as go

    if negative_threshold is None:
        from config.settings import get_settings

        negative_threshold = get_settings().priority_negative_pct_threshold

    if not aspects:
        fig = go.Figure()
        fig.update_layout(
            paper_bgcolor="#19191C",
            plot_bgcolor="#19191C",
            font=dict(color="#A1A1AA"),
            annotations=[
                dict(
                    text="No aspect data available",
                    xref="paper",
                    yref="paper",
                    showarrow=False,
                    font=dict(size=14, color="#A1A1AA"),
                )
            ],
        )
        return fig

    eligible_aspects = [a for a in aspects if not a.low_support]
    low_support_aspects = [a for a in aspects if a.low_support]

    fig = go.Figure()

    # Rule 3: If fewer than two eligible aspects remain, do not draw quadrant lines
    # or invent quadrant labels. Show points with factual data only.
    if len(eligible_aspects) < 2:
        if eligible_aspects:
            x_vals = [a.mention_pct for a in eligible_aspects]
            y_vals = [a.negative_pct for a in eligible_aspects]
            labels = [a.label for a in eligible_aspects]
            custom_data = [
                (
                    a.mentions,
                    f"{a.mention_pct:.1f}%",
                    f"{a.negative_pct:.1f}%",
                    f"{a.rating_impact:+.2f}" if a.rating_impact is not None else "N/A",
                    "Unassigned (Fewer than 2 eligible aspects)",
                )
                for a in eligible_aspects
            ]
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="markers+text",
                    name="Aspects",
                    text=labels,
                    textposition="top center",
                    textfont=dict(color="#F5F5F5", size=11),
                    customdata=custom_data,
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        "Status: Unassigned (&lt; 2 eligible aspects)<br>"
                        "Mentions: %{customdata[0]} (%{customdata[1]})<br>"
                        "Negative Share: %{customdata[2]}<br>"
                        "Rating Impact: %{customdata[3]}<extra></extra>"
                    ),
                    marker=dict(
                        size=14,
                        color="#3B82F6",
                        line=dict(color="#F5F5F5", width=1.5),
                    ),
                )
            )

        if low_support_aspects:
            _add_low_support_trace(fig, go, low_support_aspects)

        _apply_chart_layout(fig, aspects, median_freq=None, negative_threshold=None)
        return fig

    # len(eligible_aspects) >= 2: follow backend median rules
    freqs = sorted(a.mention_pct for a in eligible_aspects)
    all_equal = len(set(freqs)) == 1
    n = len(freqs)
    if n % 2 == 1:
        median_freq = freqs[n // 2]
    else:
        median_freq = (freqs[n // 2 - 1] + freqs[n // 2]) / 2.0

    # Color palette for quadrants matching red/black styling
    quadrant_colors = {
        "fix_first": "#E53935",         # Red accent
        "monitor": "#F59E0B",           # Amber
        "protect_strength": "#10B981",  # Emerald
        "low_priority": "#3B82F6",      # Subtle Blue
    }

    # 1. Add eligible aspects grouped strictly by their backend-computed quadrant
    for q_key, q_label in [
        ("fix_first", "Fix First"),
        ("monitor", "Monitor"),
        ("protect_strength", "Protect Strength"),
        ("low_priority", "Low Priority"),
    ]:
        q_asps = [a for a in eligible_aspects if a.quadrant and a.quadrant.value == q_key]
        if q_asps:
            x_vals = [a.mention_pct for a in q_asps]
            y_vals = [a.negative_pct for a in q_asps]
            labels = [a.label for a in q_asps]
            custom_data = [
                (
                    a.mentions,
                    f"{a.mention_pct:.1f}%",
                    f"{a.negative_pct:.1f}%",
                    f"{a.rating_impact:+.2f}" if a.rating_impact is not None else "N/A",
                    q_label,
                )
                for a in q_asps
            ]

            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="markers+text",
                    name=q_label,
                    text=labels,
                    textposition="top center",
                    textfont=dict(color="#F5F5F5", size=11),
                    customdata=custom_data,
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        "Quadrant: %{customdata[4]}<br>"
                        "Mentions: %{customdata[0]} (%{customdata[1]})<br>"
                        "Negative Share: %{customdata[2]}<br>"
                        "Rating Impact: %{customdata[3]}<extra></extra>"
                    ),
                    marker=dict(
                        size=14,
                        color=quadrant_colors.get(q_key, "#E53935"),
                        line=dict(color="#F5F5F5", width=1.5),
                    ),
                )
            )

    # 2. Add low-support aspects (greyed out)
    if low_support_aspects:
        _add_low_support_trace(fig, go, low_support_aspects)

    # 3. Add quadrant boundary lines (only when eligible >= 2)
    _apply_chart_layout(
        fig,
        aspects,
        median_freq=median_freq,
        negative_threshold=negative_threshold,
        all_equal=all_equal,
    )
    return fig


def _add_low_support_trace(fig: Any, go: Any, low_support_aspects: List[AspectStat]) -> None:
    """Render visually muted markers for aspects below minimum support."""
    x_vals = [a.mention_pct for a in low_support_aspects]
    y_vals = [a.negative_pct for a in low_support_aspects]
    labels = [f"{a.label} (Low Support)" for a in low_support_aspects]
    custom_data = [
        (
            a.mentions,
            f"{a.mention_pct:.1f}%",
            f"{a.negative_pct:.1f}%",
            f"{a.rating_impact:+.2f}" if a.rating_impact is not None else "N/A",
            "Low Support (Excluded from Quadrants)",
        )
        for a in low_support_aspects
    ]

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="markers+text",
            name="Low Support",
            text=labels,
            textposition="top center",
            textfont=dict(color="#71717A", size=10),
            customdata=custom_data,
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Status: Low Support (&lt; required mentions)<br>"
                "Mentions: %{customdata[0]} (%{customdata[1]})<br>"
                "Negative Share: %{customdata[2]}<br>"
                "Rating Impact: %{customdata[3]}<extra></extra>"
            ),
            marker=dict(
                size=10,
                color="#303036",
                symbol="diamond",
                line=dict(color="#71717A", width=1.5),
            ),
        )
    )


def _apply_chart_layout(
    fig: Any,
    aspects: List[AspectStat],
    median_freq: Optional[float] = None,
    negative_threshold: Optional[float] = None,
    all_equal: bool = False,
) -> None:
    """Configure axis scaling, background colors, and optional quadrant guideline lines."""
    max_x = max([a.mention_pct for a in aspects] + [25.0]) * 1.15
    max_y = max([a.negative_pct for a in aspects] + [50.0]) * 1.15

    if median_freq is not None and negative_threshold is not None:
        v_annot = "Median Frequency (All Equal)" if all_equal else "Median Frequency"
        fig.add_vline(
            x=median_freq,
            line_width=1.5,
            line_dash="dash",
            line_color="#45454E",
            annotation_text=v_annot,
            annotation_position="top right",
            annotation_font=dict(size=10, color="#A1A1AA"),
        )
        fig.add_hline(
            y=negative_threshold,
            line_width=1.5,
            line_dash="dash",
            line_color="#45454E",
            annotation_text=f"Negative Threshold ({negative_threshold:.0f}%)",
            annotation_position="top right",
            annotation_font=dict(size=10, color="#A1A1AA"),
        )

    fig.update_layout(
        paper_bgcolor="#19191C",
        plot_bgcolor="#141416",
        font=dict(color="#A1A1AA", family="sans-serif"),
        xaxis=dict(
            title="Mention Frequency (%)",
            gridcolor="#26262B",
            zerolinecolor="#303036",
            range=[0, max_x],
            tickfont=dict(color="#A1A1AA"),
        ),
        yaxis=dict(
            title="Negative Sentiment Share (%)",
            gridcolor="#26262B",
            zerolinecolor="#303036",
            range=[0, max_y],
            tickfont=dict(color="#A1A1AA"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color="#F5F5F5"),
        ),
        margin=dict(l=40, r=40, t=60, b=40),
        height=480,
    )


def render_priority_table(aspects: List[AspectStat]) -> None:
    """Render an interactive, sortable table of aspect metrics."""
    import streamlit as st

    if not aspects:
        st.info("No aspect data available for table display.")
        return

    table_rows = []
    for a in aspects:
        if a.quadrant:
            quad_display = a.quadrant.value.replace("_", " ").title()
        elif a.low_support:
            quad_display = "Low Support"
        else:
            quad_display = "Unassigned"

        table_rows.append(
            {
                "Aspect": a.label,
                "Mentions": a.mentions,
                "Mention %": f"{a.mention_pct:.1f}%",
                "Positive %": f"{a.positive_pct:.1f}%",
                "Neutral %": f"{a.neutral_pct:.1f}%",
                "Negative %": f"{a.negative_pct:.1f}%",
                "Priority %": f"{a.priority_pct:.1f}%",
                "Quadrant": quad_display,
                "Low Support": "Yes" if a.low_support else "No",
                "Rating Impact": f"{a.rating_impact:+.2f}" if a.rating_impact is not None else "N/A",
            }
        )

    df_table = pd.DataFrame(table_rows)
    st.dataframe(df_table, use_container_width=True, hide_index=True)


def render_priority_section(
    aspects: List[AspectStat],
    negative_threshold: Optional[float] = None,
) -> None:
    """Render the full priority matrix section: scatter plot, sortable table, and association footnote."""
    import streamlit as st

    from analytics.priority import priority_note

    if negative_threshold is None:
        from config.settings import get_settings

        negative_threshold = get_settings().priority_negative_pct_threshold

    st.markdown(
        """
        <div style="margin-bottom: 12px;">
            <h3 style="color: #F5F5F5; margin-bottom: 4px;">Aspect Priority Matrix</h3>
            <p style="color: #A1A1AA; font-size: 0.9rem;">
                Frequency versus negative sentiment share across product aspects. Low-support aspects are greyed out.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    note = priority_note(aspects)
    if note:
        st.info(note, icon="ℹ️")

    fig = create_priority_chart(aspects, interactive=True, negative_threshold=negative_threshold)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div style='margin-top: 16px;'></div>", unsafe_allow_html=True)
    render_priority_table(aspects)

    # Mandatory exact explanatory footnote
    st.markdown(
        f"""
        <div style="color: #71717A; font-size: 0.8rem; font-style: italic; margin-top: 8px;">
            * {MANDATORY_FOOTNOTE}
        </div>
        """,
        unsafe_allow_html=True,
    )


def create_static_priority_chart(
    aspects: List[AspectStat],
    negative_threshold: Optional[float] = None,
) -> bytes:
    """Generate a high-resolution static PNG of the priority matrix using Matplotlib.

    Uses backend-computed quadrant assignments and configured thresholds.
    Mutes low-support aspects and respects the fewer-than-two eligible aspects rule.
    """
    import io
    import os
    import tempfile
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if negative_threshold is None:
        from config.settings import get_settings

        negative_threshold = get_settings().priority_negative_pct_threshold

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
    fig.patch.set_facecolor("#19191C")
    ax.set_facecolor("#141416")

    eligible = [a for a in aspects if not a.low_support]
    low_support = [a for a in aspects if a.low_support]

    if not aspects:
        ax.text(
            0.5,
            0.5,
            "No aspect data available",
            color="#A1A1AA",
            ha="center",
            va="center",
            fontsize=12,
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png", facecolor=fig.get_facecolor(), edgecolor="none")
        plt.close(fig)
        return buf.getvalue()

    max_x = max([a.mention_pct for a in aspects] + [25.0]) * 1.15
    max_y = max([a.negative_pct for a in aspects] + [50.0]) * 1.15

    # Check fewer than 2 eligible aspects rule
    if len(eligible) < 2:
        if eligible:
            x_vals = [a.mention_pct for a in eligible]
            y_vals = [a.negative_pct for a in eligible]
            labels = [a.label for a in eligible]
            ax.scatter(
                x_vals,
                y_vals,
                color="#3B82F6",
                s=80,
                edgecolors="#F5F5F5",
                linewidth=1.2,
                label="Aspects",
                zorder=4,
            )
            for x, y, lab in zip(x_vals, y_vals, labels):
                ax.annotate(
                    lab,
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=8,
                    color="#F5F5F5",
                )
        if low_support:
            x_vals = [a.mention_pct for a in low_support]
            y_vals = [a.negative_pct for a in low_support]
            labels = [f"{a.label} (Low Support)" for a in low_support]
            ax.scatter(
                x_vals,
                y_vals,
                color="#303036",
                s=60,
                marker="D",
                edgecolors="#71717A",
                linewidth=1.2,
                label="Low Support",
                zorder=3,
            )
            for x, y, lab in zip(x_vals, y_vals, labels):
                ax.annotate(
                    lab,
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=7.5,
                    color="#71717A",
                )

        from analytics.priority import priority_note

        note = priority_note(aspects)
        if note:
            ax.text(
                0.5,
                0.05,
                note,
                color="#F59E0B",
                ha="center",
                va="bottom",
                fontsize=8,
                style="italic",
                transform=ax.transAxes,
            )
    else:
        # Eligible >= 2
        freqs = sorted(a.mention_pct for a in eligible)
        all_equal = len(set(freqs)) == 1
        n = len(freqs)
        if n % 2 == 1:
            median_freq = freqs[n // 2]
        else:
            median_freq = (freqs[n // 2 - 1] + freqs[n // 2]) / 2.0

        quadrant_colors = {
            "fix_first": "#E53935",
            "monitor": "#F59E0B",
            "protect_strength": "#10B981",
            "low_priority": "#3B82F6",
        }
        quadrant_labels = {
            "fix_first": "Fix First",
            "monitor": "Monitor",
            "protect_strength": "Protect Strength",
            "low_priority": "Low Priority",
        }

        for q_key, q_label in quadrant_labels.items():
            q_asps = [a for a in eligible if a.quadrant and a.quadrant.value == q_key]
            if q_asps:
                x_vals = [a.mention_pct for a in q_asps]
                y_vals = [a.negative_pct for a in q_asps]
                labels = [a.label for a in q_asps]
                ax.scatter(
                    x_vals,
                    y_vals,
                    color=quadrant_colors[q_key],
                    s=80,
                    edgecolors="#F5F5F5",
                    linewidth=1.2,
                    label=q_label,
                    zorder=4,
                )
                for x, y, lab in zip(x_vals, y_vals, labels):
                    ax.annotate(
                        lab,
                        (x, y),
                        textcoords="offset points",
                        xytext=(0, 7),
                        ha="center",
                        fontsize=8,
                        color="#F5F5F5",
                    )

        if low_support:
            x_vals = [a.mention_pct for a in low_support]
            y_vals = [a.negative_pct for a in low_support]
            labels = [f"{a.label} (Low Support)" for a in low_support]
            ax.scatter(
                x_vals,
                y_vals,
                color="#303036",
                s=60,
                marker="D",
                edgecolors="#71717A",
                linewidth=1.2,
                label="Low Support",
                zorder=3,
            )
            for x, y, lab in zip(x_vals, y_vals, labels):
                ax.annotate(
                    lab,
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 7),
                    ha="center",
                    fontsize=7.5,
                    color="#71717A",
                )

        # Threshold lines
        v_annot = "Median Frequency (All Equal)" if all_equal else "Median Frequency"
        ax.axvline(median_freq, color="#45454E", linestyle="--", linewidth=1.2, zorder=2)
        ax.text(
            median_freq + 0.3,
            max_y * 0.95,
            v_annot,
            color="#A1A1AA",
            fontsize=7.5,
            rotation=90,
            va="top",
        )

        ax.axhline(negative_threshold, color="#45454E", linestyle="--", linewidth=1.2, zorder=2)
        ax.text(
            max_x * 0.02,
            negative_threshold + 1.0,
            f"Negative Threshold ({negative_threshold:.0f}%)",
            color="#A1A1AA",
            fontsize=7.5,
        )

    ax.set_xlim(0, max_x)
    ax.set_ylim(0, max_y)
    ax.set_xlabel("Mention Frequency (%)", color="#A1A1AA", fontsize=9, labelpad=6)
    ax.set_ylabel("Negative Sentiment Share (%)", color="#A1A1AA", fontsize=9, labelpad=6)
    ax.grid(True, color="#26262B", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.tick_params(colors="#A1A1AA", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#303036")

    handles, leg_labels = ax.get_legend_handles_labels()
    if handles:
        leg = ax.legend(
            handles,
            leg_labels,
            loc="upper right",
            frameon=True,
            facecolor="#19191C",
            edgecolor="#303036",
            fontsize=8,
            labelcolor="#F5F5F5",
        )
        leg.get_frame().set_alpha(0.9)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", facecolor=fig.get_facecolor(), edgecolor="none", dpi=300)
    plt.close(fig)
    return buf.getvalue()
