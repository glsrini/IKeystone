"""Plotly chart builders using the validated brand-neutral categorical
palette (see the dataviz skill's references/palette.md) so charts across
the app read as one consistent system."""
from __future__ import annotations

import plotly.graph_objects as go

# Fixed-order categorical palette (light mode) - never cycled or re-sorted.
CATEGORICAL = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]
OTHER_GREY = "#898781"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"
SEQUENTIAL_BLUE = "#2a78d6"


def _base_layout(title: str | None = None) -> dict:
    return dict(
        title=title,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(color=INK_PRIMARY, family="system-ui, -apple-system, 'Segoe UI', sans-serif"),
        margin=dict(l=40, r=20, t=40 if title else 20, b=40),
        xaxis=dict(gridcolor=GRIDLINE, linecolor=BASELINE, zeroline=False),
        yaxis=dict(gridcolor=GRIDLINE, linecolor=BASELINE, zeroline=False),
    )


def allocation_donut(labels: list[str], values: list[float]) -> go.Figure:
    """Portfolio allocation by ticker. Caps at the first 7 categorical slots
    and folds the rest into 'Other' (grey) per the palette's series cap."""
    pairs = sorted(zip(labels, values), key=lambda p: p[1], reverse=True)
    if len(pairs) > 8:
        head, tail = pairs[:7], pairs[7:]
        head.append(("Other", sum(v for _, v in tail)))
        pairs = head

    plot_labels = [p[0] for p in pairs]
    plot_values = [p[1] for p in pairs]
    colors = [
        OTHER_GREY if label == "Other" else CATEGORICAL[i % len(CATEGORICAL)]
        for i, label in enumerate(plot_labels)
    ]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=plot_labels,
                values=plot_values,
                hole=0.55,
                marker=dict(colors=colors, line=dict(color=SURFACE, width=2)),
                textinfo="label+percent",
                textfont=dict(color=INK_PRIMARY),
            )
        ]
    )
    fig.update_layout(**_base_layout("Portfolio Allocation"))
    return fig


def price_history_line(dates, prices, ticker: str) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Scatter(
                x=dates,
                y=prices,
                mode="lines",
                line=dict(color=SEQUENTIAL_BLUE, width=2, shape="spline", smoothing=0.3),
                hovertemplate="%{x|%b %d, %Y}<br>$%{y:.2f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(**_base_layout(f"{ticker} Price History"))
    fig.update_yaxes(title_text="Price ($)")
    return fig


def goal_projection_line(
    months: list[int], balances: list[float], target_amount: float
) -> go.Figure:
    years = [m / 12 for m in months]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=years,
            y=balances,
            mode="lines",
            name="Projected balance",
            line=dict(color=SEQUENTIAL_BLUE, width=2),
            hovertemplate="Year %{x:.1f}<br>$%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=target_amount,
        line=dict(color=BASELINE, width=2, dash="dash"),
        annotation_text=f"Target: ${target_amount:,.0f}",
        annotation_position="top left",
        annotation_font_color=INK_SECONDARY,
    )
    layout = _base_layout("Goal Projection")
    layout["showlegend"] = False
    fig.update_layout(**layout)
    fig.update_xaxes(title_text="Years")
    fig.update_yaxes(title_text="Balance ($)")
    return fig
