import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st


def render_echarts_severity_donut():
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Class 0: No Injury (60.12%)", "Class 1: Injury (39.63%)", "Class 2: Fatal (0.25%)"],
                values=[8845, 5831, 37],
                hole=0.58,
                marker=dict(
                    colors=["#10B981", "#F59E0B", "#FF3B5C"],
                    line=dict(color="#0C1322", width=3),
                ),
                textinfo="percent",
                textfont=dict(family="JetBrains Mono", size=12, color="#F8FAFC"),
                hovertemplate="<b>%{label}</b><br>Count: %{value:,}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=330,
        margin=dict(l=10, r=10, t=15, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(color="#94A3B8", family="IBM Plex Sans", size=11),
        ),
        annotations=[
            dict(
                text="<b>14,713</b><br><span style='font-size:10px;color:#94A3B8'>VAL SET</span>",
                x=0.5,
                y=0.5,
                font=dict(size=16, family="JetBrains Mono", color="#F8FAFC"),
                showarrow=False,
            )
        ],
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_echarts_model_radar(comp_df: pd.DataFrame):
    if comp_df.empty:
        return

    models_to_plot = ["Random Forest", "XGBoost (Exp 6)", "Decision Tree", "Logistic Regression"]
    colors = ["#00E5FF", "#F59E0B", "#10B981", "#94A3B8"]
    categories = ["Macro F1", "Balanced Acc", "Accuracy", "Injury Recall", "Injury Precision"]

    fig = go.Figure()
    for idx, m_name in enumerate(models_to_plot):
        row = comp_df[comp_df["Model"] == m_name]
        if not row.empty:
            r = row.iloc[0]
            vals = [
                round(float(r["Macro F1"]), 4),
                round(float(r["Balanced Acc"]), 4),
                round(float(r["Accuracy"]), 4),
                round(float(r["R1"]), 4),
                round(float(r["P1"]), 4),
            ]
            fig.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=categories + [categories[0]],
                    fill="toself" if m_name == "Random Forest" else "none",
                    fillcolor="rgba(0, 229, 255, 0.14)",
                    name=m_name,
                    line=dict(color=colors[idx], width=2.5 if m_name == "Random Forest" else 1.6),
                )
            )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=370,
        margin=dict(l=40, r=40, t=25, b=45),
        polar=dict(
            bgcolor="rgba(12, 19, 34, 0.85)",
            radialaxis=dict(
                visible=True,
                range=[0, 0.75],
                gridcolor="rgba(56, 189, 248, 0.16)",
                tickfont=dict(color="#64748B", size=10, family="JetBrains Mono"),
            ),
            angularaxis=dict(
                gridcolor="rgba(56, 189, 248, 0.16)",
                tickfont=dict(color="#CBD5E1", size=11, family="IBM Plex Sans"),
            ),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(color="#94A3B8", size=11),
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_echarts_feature_importance(fi_df: pd.DataFrame, top_n: int = 12):
    if fi_df.empty:
        return

    sub = fi_df.sort_values("Importance", ascending=False).head(top_n).iloc[::-1]
    fig = go.Figure(
        data=[
            go.Bar(
                x=sub["Importance"],
                y=sub["Feature"],
                orientation="h",
                marker=dict(
                    color=sub["Importance"],
                    colorscale=[[0, "#0284C7"], [1, "#00E5FF"]],
                    line=dict(color="rgba(0,229,255,0.4)", width=1),
                ),
                text=[f"{v:.4f}" for v in sub["Importance"]],
                textposition="outside",
                textfont=dict(family="JetBrains Mono", size=11, color="#CBD5E1"),
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.5f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=420,
        margin=dict(l=10, r=45, t=10, b=20),
        xaxis=dict(
            gridcolor="rgba(56, 189, 248, 0.12)",
            tickfont=dict(color="#94A3B8", family="JetBrains Mono"),
            zeroline=False,
        ),
        yaxis=dict(
            tickfont=dict(color="#E2E8F0", family="JetBrains Mono", size=11),
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_echarts_probability_gauge(risk_score: float, probs: dict):
    labels = ["Fatal (Class 2)", "Injury (Class 1)", "No Injury (Class 0)"]
    values = [
        round(probs["Fatal (2)"], 4),
        round(probs["Injury (1)"], 4),
        round(probs["No Injury (0)"], 4),
    ]
    colors = ["#FF3B5C", "#F59E0B", "#10B981"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker=dict(color=colors, line=dict(color="#0C1322", width=1.5)),
                text=[f"{v * 100:.1f}%" for v in values],
                textposition="outside",
                textfont=dict(family="JetBrains Mono", size=12, color="#F8FAFC"),
                hovertemplate="<b>%{y}</b><br>Probability: %{x:.4f}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=230,
        margin=dict(l=10, r=50, t=10, b=20),
        xaxis=dict(
            range=[0, 1.08],
            gridcolor="rgba(56, 189, 248, 0.12)",
            tickfont=dict(color="#94A3B8", family="JetBrains Mono"),
            zeroline=False,
        ),
        yaxis=dict(
            tickfont=dict(color="#F1F5F9", family="JetBrains Mono", size=12),
        ),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def build_pydeck_risk_map(df: pd.DataFrame, mode: str = "3D Priority Columns", pitch: int = 38):
    if df.empty or "latitude" not in df.columns:
        return None

    plot_df = df.dropna(subset=["latitude", "longitude"]).copy()

    # Normalize elevation safely to 80m - 1200m so columns sit cleanly on NYC streets
    if "priority_score" in plot_df.columns:
        s = plot_df["priority_score"].astype(float)
        norm = (s - s.min()) / (s.max() - s.min() + 1e-9)
        plot_df["elevation_val"] = 100 + norm * 1100
    elif "accidents" in plot_df.columns:
        s = plot_df["accidents"].astype(float)
        norm = (s - s.min()) / (s.max() - s.min() + 1e-9)
        plot_df["elevation_val"] = 100 + norm * 1100
    else:
        plot_df["elevation_val"] = 250

    def get_rgba(row):
        lvl = str(row.get("risk_level", "")).lower()
        if lvl == "high":
            return [255, 59, 92, 220]
        if lvl == "medium":
            return [245, 158, 11, 200]
        return [0, 229, 255, 180]

    plot_df["fill_color"] = plot_df.apply(get_rgba, axis=1)

    if mode == "Hexagon Density":
        layer = pdk.Layer(
            "HexagonLayer",
            data=plot_df,
            get_position=["longitude", "latitude"],
            radius=320,
            elevation_scale=8,
            elevation_range=[0, 1200],
            pickable=True,
            extruded=True,
            coverage=0.85,
        )
    else:
        layer = pdk.Layer(
            "ColumnLayer",
            data=plot_df,
            get_position=["longitude", "latitude"],
            get_elevation="elevation_val",
            elevation_scale=1,
            radius=140,
            get_fill_color="fill_color",
            pickable=True,
            auto_highlight=True,
        )

    view_state = pdk.ViewState(
        latitude=40.7150,
        longitude=-73.9500,
        zoom=10.0,
        pitch=pitch,
        bearing=-10,
    )

    tooltip = {
        "html": (
            "<div style='font-family:JetBrains Mono,monospace;font-size:12px;'>"
            "<b>CELL ID:</b> {cell_id}<br/>"
            "<b>ACCIDENTS:</b> {accidents}<br/>"
            "<b>INJURY RATE:</b> {injury_rate}<br/>"
            "<b>RISK LEVEL:</b> {risk_level}"
            "</div>"
        ),
        "style": {"backgroundColor": "#0C1322", "color": "#F8FAFC", "border": "1px solid #00E5FF"},
    }

    return pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip=tooltip,
    )


def build_confusion_matrix_figure():
    cm = [[6148, 2691, 6], [3527, 2303, 1], [21, 16, 0]]
    labels = ["No Injury (0)", "Injury (1)", "Fatal (2)"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Pred: {l}" for l in labels],
            y=[f"Actual: {l}" for l in labels],
            text=cm,
            texttemplate="<b>%{text}</b>",
            textfont={"size": 14, "family": "JetBrains Mono"},
            colorscale=[[0, "#0C1322"], [0.5, "#0369A1"], [1, "#00E5FF"]],
            showscale=False,
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0", family="IBM Plex Sans"),
        height=350,
        margin=dict(l=20, r=20, t=20, b=20),
        yaxis=dict(autorange="reversed"),
    )
    return fig