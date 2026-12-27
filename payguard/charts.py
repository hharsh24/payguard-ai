"""Plotly charts. Colors have fixed jobs, so the same thing always looks the same:

* the three models use blue, orange and aqua, a set checked for color blindness;
* risk bands use their own colors and always appear with their name;
* red means "raises risk" and blue means "lowers risk" in explanations.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve, roc_curve

from payguard.config import REVIEW_SCORE

MODEL_COLORS = {
    "XGBoost": "#257de0",
    "Logistic regression": "#f47230",
    "Isolation Forest": "#00b894",
}
BAND_COLORS = {"Low": "#8fa3b5", "Watch": "#fbb315", "Review": "#f18a59", "Hold": "#dc3c3d"}
RAISES, LOWERS = "#dc3c3d", "#257de0"
BLUE = "#257de0"
GRID = "rgba(128,128,128,0.18)"
MUTED = "rgba(128,128,128,0.55)"


def _finish(fig: go.Figure, height: int, x_title: str = "", y_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=16, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text=""),
        barcornerradius=4,
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def alerts_per_day(scored: pd.DataFrame) -> go.Figure:
    """Payments at or above the review threshold, by day and band."""
    days = (scored["step"] - 1) // 24 + 1
    table = pd.crosstab(days, scored["band"])
    table = table.reindex(range(int(days.min()), int(days.max()) + 1), fill_value=0)
    fig = go.Figure()
    for band in ("Hold", "Review"):
        values = table[band] if band in table else pd.Series(0, index=table.index)
        fig.add_bar(
            x=table.index, y=values, name=band, width=0.45,
            marker=dict(color=BAND_COLORS[band], line=dict(width=2, color="white")),
            hovertemplate=f"Day %{{x}}<br>{band}: %{{y}}<extra></extra>",
        )
    fig.update_layout(barmode="stack")
    fig = _finish(fig, 280, "Day of the simulation", "Payments")
    fig.update_xaxes(dtick=1 if len(table) <= 12 else None, showgrid=False)
    return fig


def explanation(reasons: pd.DataFrame, top: int = 8) -> go.Figure:
    """What pushed one risk score up or down."""
    rows = reasons.head(top).iloc[::-1]
    fig = go.Figure()
    for name, color, mask in (
        ("Raises risk", RAISES, rows["shap"] >= 0),
        ("Lowers risk", LOWERS, rows["shap"] < 0),
    ):
        part = rows[mask]
        fig.add_bar(
            y=part["label"] + ": " + part["value"], x=part["shap"], orientation="h",
            name=name, marker_color=color, width=0.6,
            hovertemplate="%{y}<br>Effect: %{x:+.2f} log-odds<extra></extra>",
        )
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    fig = _finish(fig, 40 * len(rows) + 90, "Effect on the model's output (log-odds)")
    fig.update_yaxes(
        showgrid=False, categoryorder="array",
        categoryarray=(rows["label"] + ": " + rows["value"]).tolist(),
    )
    return fig


def importance(values: dict[str, float], labels: dict[str, str]) -> go.Figure:
    """Average size of each input's effect over the test period."""
    items = sorted(values.items(), key=lambda item: item[1])
    fig = go.Figure(go.Bar(
        x=[v for _, v in items], y=[labels[k] for k, _ in items], orientation="h",
        marker_color=BLUE, width=0.6,
        hovertemplate="%{y}<br>Average effect: %{x:.2f} log-odds<extra></extra>",
    ))
    fig = _finish(fig, 400, "Average effect on the model's output (log-odds)")
    fig.update_yaxes(showgrid=False)
    return fig


def _thin(x: np.ndarray, y: np.ndarray, points: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Draw fewer points, spaced evenly along the axes so that no part looks cut off.

    ``x`` must be increasing. If ``y`` is too, steep parts are also covered evenly.
    """
    keep = np.searchsorted(x, np.linspace(x[0], x[-1], points))
    if (np.diff(y) >= 0).all():
        keep = np.concatenate([keep, np.searchsorted(y, np.linspace(y[0], y[-1], points))])
    keep = np.unique(np.concatenate([keep, [0, len(x) - 1]]))
    return x[keep], y[keep]


def precision_recall(scored: pd.DataFrame, columns: dict[str, str], metrics: dict) -> go.Figure:
    y = scored["isFraud"].to_numpy()
    fig = go.Figure()
    for name, column in columns.items():
        precision, recall, _ = precision_recall_curve(y, scored[column])
        recall, precision = _thin(recall[::-1], precision[::-1])
        # Steps, not slopes: straight lines between points would flatter the model. The area
        # under these steps is the PR-AUC in the legend.
        fig.add_scatter(
            x=recall, y=precision, mode="lines",
            line=dict(color=MODEL_COLORS[name], width=2, shape="vh"),
            name=f"{name} ({metrics[name]['pr_auc']:.3f})",
            hovertemplate=f"{name}<br>Recall %{{x:.0%}}, precision %{{y:.0%}}<extra></extra>",
        )
    fig.add_hline(y=float(y.mean()), line=dict(color=MUTED, width=1.5, dash="6px,4px"),
                  annotation_text=f"Random guess ({y.mean():.3f})",
                  annotation_position="top left")
    fig = _finish(fig, 380, "Recall: share of fraud caught", "Precision: share of alerts right")
    fig.update_xaxes(tickformat=".0%", range=[0, 1.01])
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return fig


def roc(scored: pd.DataFrame, columns: dict[str, str], metrics: dict) -> go.Figure:
    y = scored["isFraud"].to_numpy()
    fig = go.Figure()
    for name, column in columns.items():
        fpr, tpr, _ = roc_curve(y, scored[column])
        fpr, tpr = _thin(fpr, tpr)
        fig.add_scatter(
            x=fpr, y=tpr, mode="lines", line=dict(color=MODEL_COLORS[name], width=2),
            name=f"{name} ({metrics[name]['roc_auc']:.3f})",
            hovertemplate=f"{name}<br>False alarms %{{x:.1%}}, caught %{{y:.0%}}<extra></extra>",
        )
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess (0.500)",
                    line=dict(color=MUTED, width=1.5, dash="6px,4px"), hoverinfo="skip")
    fig = _finish(fig, 380, "Share of normal payments flagged", "Share of fraud caught")
    fig.update_xaxes(tickformat=".0%", range=[0, 1.01])
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return fig


def caught_by_pattern(rows: list[dict], names: dict[str, str]) -> go.Figure:
    """Share of each planted fraud pattern that reached the review threshold."""
    rows = sorted(rows, key=lambda row: row["caught"] / row["total"])
    share = [row["caught"] / row["total"] for row in rows]
    fig = go.Figure(go.Bar(
        x=share, y=[names.get(row["pattern"], row["pattern"]) for row in rows],
        orientation="h", marker_color=BLUE, width=0.5,
        text=[f"{value:.0%}" for value in share], textposition="outside", cliponaxis=False,
        customdata=[[row["caught"], row["total"]] for row in rows],
        hovertemplate="%{y}<br>Caught %{customdata[0]} of %{customdata[1]}<extra></extra>",
    ))
    fig = _finish(fig, 60 * len(rows) + 60, "Share caught")
    fig.update_xaxes(tickformat=".0%", range=[0, 1.08])
    fig.update_yaxes(showgrid=False)
    return fig


def network(graph: nx.DiGraph, focus: str | None = None) -> go.Figure:
    """Accounts and payments. Flagged payments are red, the account in focus is dark blue."""
    layout = nx.spring_layout(graph, seed=7, k=1.6 / max(len(graph), 1) ** 0.5, iterations=80)
    fig = go.Figure()
    # Plotly draws arrows as annotations. Each one points at the middle of its line.
    for flagged, color, name, width in (
        (False, "rgba(128,128,128,0.45)", "Other payment", 1.2),
        (True, BAND_COLORS["Hold"], "Flagged payment", 2),
    ):
        xs, ys, mid_x, mid_y, texts = [], [], [], [], []
        for a, b, data in graph.edges(data=True):
            if (data["score"] >= REVIEW_SCORE) != flagged:
                continue
            (x0, y0), (x1, y1) = layout[a], layout[b]
            xs += [x0, x1, None]
            ys += [y0, y1, None]
            tip = (x0 + 0.62 * (x1 - x0), y0 + 0.62 * (y1 - y0))
            mid_x.append(tip[0])
            mid_y.append(tip[1])
            count = f"{data['count']} payments" if data["count"] > 1 else "1 payment"
            texts.append(f"{a} to {b}<br>{count}, {data['value']:,.0f} in total"
                         f"<br>Highest risk score {data['score']:.0f}")
            fig.add_annotation(
                x=tip[0], y=tip[1], ax=x0 + 0.5 * (x1 - x0), ay=y0 + 0.5 * (y1 - y0),
                xref="x", yref="y", axref="x", ayref="y", showarrow=True, text="",
                arrowhead=2, arrowsize=1.4, arrowwidth=width, arrowcolor=color,
            )
        if xs:
            fig.add_scatter(x=xs, y=ys, mode="lines", name=name, hoverinfo="skip",
                            line=dict(color=color, width=width))
            fig.add_scatter(x=mid_x, y=mid_y, mode="markers", showlegend=False, text=texts,
                            hovertemplate="%{text}<extra></extra>",
                            marker=dict(size=16, color="rgba(0,0,0,0)"))

    received = {node: graph.in_degree(node, weight="value") for node in graph}
    largest = max(received.values(), default=0) or 1
    labelled = set(sorted(received, key=received.get, reverse=True)[:3]) | {focus}
    for in_focus, color, name in ((False, "#6f86a0", "Account"),
                                  (True, "#0f4a96", "Account in focus")):
        nodes = [n for n in graph if (n == focus) == in_focus]
        if not nodes:
            continue
        fig.add_scatter(
            x=[layout[n][0] for n in nodes], y=[layout[n][1] for n in nodes],
            mode="markers+text", name=name,
            text=[n if n in labelled else "" for n in nodes], textposition="top center",
            customdata=[[n, graph.in_degree(n), graph.out_degree(n), received[n]] for n in nodes],
            hovertemplate="%{customdata[0]}<br>Receives from %{customdata[1]} accounts"
                          "<br>Sends to %{customdata[2]} accounts"
                          "<br>Received %{customdata[3]:,.0f}<extra></extra>",
            marker=dict(color=color, opacity=1, line=dict(width=2, color="white"),
                        size=[12 + 20 * (received[n] / largest) ** 0.5 for n in nodes]),
        )
    fig = _finish(fig, 520)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig
