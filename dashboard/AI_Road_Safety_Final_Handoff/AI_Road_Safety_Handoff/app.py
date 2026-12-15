import json
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.charts import (
    build_confusion_matrix_figure,
    build_pydeck_risk_map,
    render_echarts_feature_importance,
    render_echarts_model_radar,
    render_echarts_probability_gauge,
    render_echarts_severity_donut,
)
from src.data_loader import get_all_artifacts, load_html_map
from src.geo_utils import find_nearest_hospitals
from src.predictor import run_prediction
from src.ui_components import (
    inject_command_center_theme,
    render_fatal_limitation_banner,
    render_mandatory_footer,
    render_map_legend,
    render_page_banner,
    render_section_header,
    render_telemetry_kpi,
    render_top_navigation,
)

st.set_page_config(
    page_title="ROADGUARD AI // Geospatial Risk Command",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_command_center_theme()
artifacts = get_all_artifacts()
data_report = artifacts["data_report"]
active_page = render_top_navigation()

# ==============================================================================
# 01. COMMAND OVERVIEW
# ==============================================================================
if active_page == "overview":
    render_page_banner(
        "01",
        "Executive Intelligence Overview",
        "Operational telemetry across 93,080 merged NYC 2022 collision records and 14,713 chronological validation cases.",
    )
    render_fatal_limitation_banner()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_telemetry_kpi("SOURCE RECORDS", f"{data_report.get('source_rows', 93080):,}", "Merged Crash + Weather + Road", "cyan")
    with k2:
        render_telemetry_kpi("VALIDATION SPLIT", "14,713", "Chronological Day Split (70/15/15)", "emerald")
    with k3:
        render_telemetry_kpi("SELECTED MACRO F1", "0.3627", "Class-Weighted Random Forest", "amber")
    with k4:
        render_telemetry_kpi("FATAL CLASS RECALL", "0.00", "37 Fatal Cases | Severe Imbalance", "crimson")

    col_a, col_b, col_c = st.columns([1.05, 1.35, 1.1])

    with col_a:
        render_section_header("Validation Class Split", "14,713 RECORDS")
        render_echarts_severity_donut()

    with col_b:
        render_section_header("Spatial Risk Priority Preview", "PYDECK 3D TELEMETRY")
        deck = build_pydeck_risk_map(artifacts["high_risk"].head(600), mode="3D Priority Columns", pitch=40)
        if deck:
            st.pydeck_chart(deck, use_container_width=True, height=330)

    with col_c:
        render_section_header("Verification Gates", "BENCHMARK STATUS")
        if not artifacts["kpis"].empty:
            st.dataframe(artifacts["kpis"], use_container_width=True, hide_index=True, height=165)
        if not artifacts["risk_summary"].empty:
            st.dataframe(artifacts["risk_summary"], use_container_width=True, hide_index=True, height=150)

# ==============================================================================
# 02. GEOSPATIAL INTELLIGENCE
# ==============================================================================
elif active_page == "geo":
    render_page_banner(
        "02",
        "Geospatial Risk & Hotspot Intelligence",
        "Multi-layer spatial exploration of historical severity burden, density clusters, and high-priority NYC grid cells.",
    )

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.2, 1.3, 1.0])
    with ctrl1:
        engine_choice = st.selectbox(
            "Geospatial Engine",
            ["PyDeck 3D Interactive Command Map", "Folium High-Risk Priority Layer", "Folium Accident Hotspots Layer"],
        )
    with ctrl2:
        layer_style = st.selectbox("3D Layer Mode", ["3D Priority Columns", "Hexagon Density"])
    with ctrl3:
        hr_df = artifacts["high_risk"]
        levels = hr_df["risk_level"].unique().tolist() if not hr_df.empty else []
        selected_levels = st.multiselect("Risk Tier Filter", options=levels, default=levels)
    with ctrl4:
        map_pitch = st.slider("Camera Pitch (°)", 0, 60, 40)

    render_map_legend()
    filtered_hr = hr_df[hr_df["risk_level"].isin(selected_levels)] if not hr_df.empty else pd.DataFrame()

    if "PyDeck" in engine_choice:
        deck = build_pydeck_risk_map(filtered_hr, mode=layer_style, pitch=map_pitch)
        if deck:
            st.pydeck_chart(deck, use_container_width=True, height=560)
    else:
        fname = "high_risk_areas_map.html" if "Priority" in engine_choice else "accident_hotspots_map.html"
        html_map = load_html_map(fname)
        if html_map:
            components.html(html_map, height=560, scrolling=True)

    render_section_header("Filtered High-Priority Grid Cells", f"{len(filtered_hr):,} CELLS")
    if not filtered_hr.empty:
        st.dataframe(filtered_hr.head(150), use_container_width=True, hide_index=True)

# ==============================================================================
# 03. DATA EXPLORER
# ==============================================================================
elif active_page == "explorer":
    render_page_banner(
        "03",
        "Analytical Data Workspace",
        "Structured query, distribution profiling, and record-level inspection across spatial and hospital datasets.",
    )

    ds_map = {
        "High-Risk Priority Areas (1,624 Grid Cells)": artifacts["high_risk"],
        "Accident Hotspots (3,025 Clusters)": artifacts["hotspots"],
        "NYC Hospital Directory (88 Facilities)": artifacts["hospitals"],
    }
    c1, c2, c3 = st.columns([1.4, 1.4, 1.0])
    with c1:
        selected_ds = st.selectbox("Target Dataset", list(ds_map.keys()))
    df = ds_map[selected_ds]

    with c2:
        query = st.text_input("Keyword / Cell ID / Facility Filter", placeholder="e.g., 28074, Brooklyn, Trauma...")
    with c3:
        min_acc = 0
        if "accidents" in df.columns:
            min_acc = st.slider("Minimum Crashes", 0, int(df["accidents"].max()), 0)

    view_df = df.copy()
    if "accidents" in view_df.columns and min_acc > 0:
        view_df = view_df[view_df["accidents"] >= min_acc]
    if query:
        mask = view_df.astype(str).apply(lambda s: s.str.contains(query, case=False, na=False)).any(axis=1)
        view_df = view_df[mask]

    m1, m2, m3 = st.columns(3)
    with m1:
        render_telemetry_kpi("MATCHING RECORDS", f"{len(view_df):,}", f"Out of {len(df):,} total rows", "cyan")
    with m2:
        completeness = f"{(1 - view_df.isna().mean().mean()) * 100:.1f}%" if not view_df.empty else "0%"
        render_telemetry_kpi("DATA COMPLETENESS", completeness, "Non-null field coverage", "emerald")
    with m3:
        avg_inj = f"{view_df['injury_rate'].mean():.3f}" if "injury_rate" in view_df.columns and not view_df.empty else "N/A"
        render_telemetry_kpi("MEAN INJURY RATE", avg_inj, "Filtered spatial subset", "amber")

    render_section_header("Filtered Telemetry Records", "SORTABLE TABLE")
    st.dataframe(view_df, use_container_width=True, hide_index=True, height=440)

# ==============================================================================
# 04. WEATHER & TEMPORAL ANALYSIS
# ==============================================================================
elif active_page == "temporal":
    render_page_banner(
        "04",
        "Weather & Temporal Dynamics",
        "Diurnal collision patterns, borough-level sensitivity shifts, and meteorological interaction diagnostics.",
    )

    col1, col2 = st.columns(2)
    with col1:
        render_section_header("Performance by Diurnal Window", "TIME OF DAY")
        et_df = artifacts["error_time"]
        if not et_df.empty:
            fig_t = px.line(
                et_df,
                x="time_of_day",
                y=["Accuracy", "Injury recall"],
                markers=True,
                template="plotly_dark",
                color_discrete_sequence=["#00E5FF", "#F59E0B"],
            )
            fig_t.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0C1322", height=320)
            st.plotly_chart(fig_t, use_container_width=True)
            st.dataframe(et_df, use_container_width=True, hide_index=True)

    with col2:
        render_section_header("Performance by NYC Borough", "SPATIAL STRATIFICATION")
        eb_df = artifacts["error_borough"]
        if not eb_df.empty:
            fig_b = px.bar(
                eb_df,
                x="borough",
                y=["Accuracy", "Injury recall"],
                barmode="group",
                template="plotly_dark",
                color_discrete_sequence=["#00E5FF", "#F59E0B"],
            )
            fig_b.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0C1322", height=320)
            st.plotly_chart(fig_b, use_container_width=True)
            st.dataframe(eb_df, use_container_width=True, hide_index=True)

    if artifacts["charts"]:
        render_section_header("Pipeline Diagnostic Visuals", "VALIDATED ARTIFACTS")
        chart_cols = st.columns(2)
        for i, p in enumerate(artifacts["charts"]):
            with chart_cols[i % 2]:
                st.image(str(p), caption=p.stem.replace("_", " ").upper(), use_container_width=True)

# ==============================================================================
# 05. MODEL EVALUATION
# ==============================================================================
elif active_page == "models":
    render_page_banner(
        "05",
        "Model Benchmark & Error Diagnostics",
        "Transparent evaluation across candidate classifiers, class-imbalance behavior, and test-set generalization.",
    )
    render_fatal_limitation_banner()

    c1, c2 = st.columns([1.05, 1.15])
    with c1:
        render_section_header("Multi-Metric Classifier Radar", "BENCHMARK COMPARISON")
        render_echarts_model_radar(artifacts["model_comparison"])
    with c2:
        render_section_header("Validation Confusion Matrix", "RANDOM FOREST (N=14,713)")
        st.plotly_chart(build_confusion_matrix_figure(), use_container_width=True)

    render_section_header("Full Candidate Benchmark Matrix", "VALIDATION METRICS")
    if not artifacts["model_comparison"].empty:
        st.dataframe(artifacts["model_comparison"], use_container_width=True, hide_index=True)

    g1, g2 = st.columns(2)
    with g1:
        render_section_header("Validation vs. Held-Out Test", "GENERALIZATION")
        if not artifacts["final_test"].empty:
            st.dataframe(artifacts["final_test"], use_container_width=True, hide_index=True)
    with g2:
        render_section_header("Pipeline Integrity Checks", "AUDIT LOG")
        if not artifacts["model_checks"].empty:
            st.dataframe(artifacts["model_checks"], use_container_width=True, hide_index=True)

# ==============================================================================
# 06. PREDICTION STUDIO
# ==============================================================================
elif active_page == "predict":
    render_page_banner(
        "06",
        "Interactive Severity Prediction Studio",
        "Live 29-feature inference using the fitted Random Forest pipeline with conditional risk scoring and hospital triage.",
    )
    render_fatal_limitation_banner()

    if "preset_vals" not in st.session_state:
        st.session_state.preset_vals = {
            "lat": 40.6770, "lon": -73.8976, "borough": "BROOKLYN", "day": "Friday",
            "hour": 17, "month": 7, "temp": 24.0, "hum": 62, "wind": 12.0, "speed": 25.0,
        }

    p1, p2, _ = st.columns([1.2, 1.2, 1.6])
    with p1:
        if st.button("LOAD HIGH-RISK RUSH HOUR PRESET", use_container_width=True):
            st.session_state.preset_vals = {
                "lat": 40.6770, "lon": -73.8976, "borough": "BROOKLYN", "day": "Friday",
                "hour": 19, "month": 8, "temp": 28.0, "hum": 75, "wind": 18.0, "speed": 35.0,
            }
            st.rerun()
    with p2:
        if st.button("LOAD LOW-RISK MORNING PRESET", use_container_width=True):
            st.session_state.preset_vals = {
                "lat": 40.5795, "lon": -74.1502, "borough": "STATEN ISLAND", "day": "Tuesday",
                "hour": 9, "month": 4, "temp": 15.0, "hum": 45, "wind": 8.0, "speed": 20.0,
            }
            st.rerun()

    pv = st.session_state.preset_vals
    boroughs = ["BROOKLYN", "QUEENS", "MANHATTAN", "BRONX", "STATEN ISLAND"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    left_panel, right_panel = st.columns([1.15, 1.0])

    with left_panel:
        render_section_header("Scenario Telemetry Parameters", "29 SCHEMA FEATURES")
        with st.form("rf_prediction_studio"):
            s1, s2 = st.columns(2)
            with s1:
                latitude = st.number_input("Latitude", value=pv["lat"], min_value=40.45, max_value=40.95, format="%.4f")
                longitude = st.number_input("Longitude", value=pv["lon"], min_value=-74.30, max_value=-73.65, format="%.4f")
                borough = st.selectbox("NYC Borough", boroughs, index=boroughs.index(pv["borough"]))
                crash_weekday = st.selectbox("Day of Week", days, index=days.index(pv["day"]))
            with s2:
                crash_hour = st.slider("Crash Hour (0–23)", 0, 23, pv["hour"])
                crash_month = st.slider("Crash Month (1–12)", 1, 12, pv["month"])
                temperature_2m = st.number_input("Air Temperature (°C)", value=pv["temp"], min_value=-25.0, max_value=45.0)
                relative_humidity = st.slider("Relative Humidity (%)", 0, 100, pv["hum"])
                wind_speed = st.number_input("Wind Speed (km/h)", value=pv["wind"], min_value=0.0, max_value=120.0)

            with st.expander("Roadway Geometry & Meteorological Schema Inputs (20 Additional Features)"):
                r1, r2 = st.columns(2)
                with r1:
                    mean_speed = st.number_input("Mean Speed Limit (mph)", value=pv["speed"], min_value=5.0, max_value=70.0)
                    max_speed = st.number_input("Max Speed Limit (mph)", value=30.0, min_value=5.0, max_value=75.0)
                    mean_travel_lanes = st.number_input("Mean Travel Lanes", value=2.0, min_value=1.0, max_value=10.0)
                    mean_street_width = st.number_input("Mean Street Width (ft)", value=34.0, min_value=10.0, max_value=150.0)
                    road_length_ft = st.number_input("Road Length (ft)", value=1200.0, min_value=10.0, max_value=50000.0)
                    n_segments = st.number_input("Segment Count", value=4.0, min_value=1.0, max_value=100.0)
                    highway_share = st.slider("Highway Share", 0.0, 1.0, 0.0)
                    bridge_tunnel_share = st.slider("Bridge/Tunnel Share", 0.0, 1.0, 0.0)
                    bike_lane_share = st.slider("Bike Lane Share", 0.0, 1.0, 0.15)
                    truck_route_share = st.slider("Truck Route Share", 0.0, 1.0, 0.10)
                with r2:
                    two_way_share = st.slider("Two-Way Share", 0.0, 1.0, 0.65)
                    snow_critical_share = st.slider("Snow Critical Share", 0.0, 1.0, 0.50)
                    speed_missing_share = st.slider("Speed Missing Share", 0.0, 1.0, 0.05)
                    precipitation = st.number_input("Precipitation (mm)", value=0.0, min_value=0.0, max_value=100.0)
                    rain = st.number_input("Rain (mm)", value=0.0, min_value=0.0, max_value=100.0)
                    rain_3h = st.number_input("Rain 3h (mm)", value=0.0, min_value=0.0, max_value=150.0)
                    snowfall = st.number_input("Snowfall (cm)", value=0.0, min_value=0.0, max_value=100.0)
                    snow_24h = st.number_input("Snow 24h (cm)", value=0.0, min_value=0.0, max_value=150.0)
                    weather_code = st.number_input("WMO Weather Code", value=1.0, min_value=0.0, max_value=99.0)
                    black_ice = st.selectbox("Black Ice Flag", [0.0, 1.0], index=0)

            st.form_submit_button("EXECUTE SEVERITY INFERENCE", type="primary", use_container_width=True)

    with right_panel:
        render_section_header("Inference Output & Risk Triage", "LIVE MODEL RESPONSE")
        payload = {
            "latitude": latitude,
            "longitude": longitude,
            "crash_hour": crash_hour,
            "crash_month": crash_month,
            "road_length_ft": road_length_ft,
            "n_segments": n_segments,
            "mean_speed": mean_speed,
            "max_speed": max_speed,
            "highway_share": highway_share,
            "bridge_tunnel_share": bridge_tunnel_share,
            "bike_lane_share": bike_lane_share,
            "truck_route_share": truck_route_share,
            "mean_travel_lanes": mean_travel_lanes,
            "mean_street_width": mean_street_width,
            "two_way_share": two_way_share,
            "snow_critical_share": snow_critical_share,
            "speed_missing_share": speed_missing_share,
            "temperature_2m": temperature_2m,
            "relative_humidity": relative_humidity,
            "precipitation": precipitation,
            "rain": rain,
            "snowfall": snowfall,
            "weather_code": weather_code,
            "wind_speed": wind_speed,
            "rain_3h": rain_3h,
            "snow_24h": snow_24h,
            "black_ice": black_ice,
            "borough": borough,
            "crash_weekday": crash_weekday,
        }

        try:
            res = run_prediction(payload)
            tier_tone = {"Low": "emerald", "Medium": "amber", "High": "crimson"}.get(res["risk_tier"], "cyan")
            o1, o2, o3 = st.columns(3)
            with o1:
                render_telemetry_kpi("PREDICTED CLASS", res["predicted_label"], f"Class Index: {res['predicted_class']}", "cyan")
            with o2:
                render_telemetry_kpi("RISK SCORE", f"{res['risk_score']:.4f}", "P(Injury) + P(Fatal)", tier_tone)
            with o3:
                render_telemetry_kpi("RISK TIER", res["risk_tier"].upper(), "Validation Tertile", tier_tone)

            render_echarts_probability_gauge(res["risk_score"], res["probabilities"])
            st.caption(
                "Uncertainty Note: A low predicted fatal probability reflects extreme training class rarity (0.25%), not guaranteed collision safety."
            )

            render_section_header("Nearest Candidate Hospitals", "THEORETICAL ESTIMATE")
            nearest = find_nearest_hospitals(latitude, longitude, artifacts["hospitals"], top_n=3)
            if not nearest.empty:
                st.dataframe(nearest, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Inference error: {exc}")

# ==============================================================================
# 07. EXPLAINABLE AI
# ==============================================================================
elif active_page == "xai":
    render_page_banner(
        "07",
        "Explainable AI & Feature Attribution",
        "Global Random Forest impurity-reduction rankings and feature behavior boundaries.",
    )

    st.info(
        "Correlation vs. Causation Notice: Tree-based Gini importance measures how frequently features split collision severity "
        "in historical NYC records. High importance does not establish causal impact."
    )

    fi_df = artifacts["feature_importance"]
    if not fi_df.empty:
        top_n = st.slider("Top Features Displayed", 6, min(30, len(fi_df)), 14)
        c1, c2 = st.columns([1.4, 1.0])
        with c1:
            render_section_header("Global Impurity Importance", f"TOP {top_n} FEATURES")
            render_echarts_feature_importance(fi_df, top_n=top_n)
        with c2:
            render_section_header("Complete Feature Ranking Table", f"{len(fi_df)} ENCODED FEATURES")
            st.dataframe(fi_df, use_container_width=True, hide_index=True, height=420)

# ==============================================================================
# 08. EMERGENCY ROUTING
# ==============================================================================
elif active_page == "emergency":
    render_page_banner(
        "08",
        "Emergency Hospital Proximity & Routing",
        "Theoretical spatial proximity between high-priority collision cells and NYC hospital facilities.",
    )

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        render_section_header("Emergency Route Trajectory Map", "FOLIUM NETWORK LAYER")
        route_html = load_html_map("emergency_route_map.html")
        if route_html:
            components.html(route_html, height=470, scrolling=True)
    with c2:
        render_section_header("Cell-to-Hospital Lookup", "PRECOMPUTED RECOMMENDATIONS")
        recs = artifacts["hospital_recs"]
        if not recs.empty:
            cell_id = st.selectbox("Inspect Grid Cell ID", sorted(recs["cell_id"].unique().tolist()))
            st.dataframe(recs[recs["cell_id"] == cell_id], use_container_width=True, hide_index=True)

        render_section_header("Evaluated Sample Routes", "THEORETICAL TRAVEL TIME")
        if not artifacts["emergency_routes"].empty:
            st.dataframe(artifacts["emergency_routes"], use_container_width=True, hide_index=True)

# ==============================================================================
# 09. REPORTS & EXPORTS
# ==============================================================================
elif active_page == "reports":
    render_page_banner(
        "09",
        "Analytical Reports & Data Exports",
        "Export verified model evaluation tables, priority grid rankings, and pipeline metadata.",
    )

    exports = [
        ("High-Risk Priority Areas", "high_risk_areas.csv", artifacts["high_risk"], "1,624 spatial cells ranked by composite historical severity burden."),
        ("Accident Hotspots", "accident_hotspots.csv", artifacts["hotspots"], "3,025 spatial clusters with crash frequency and injury rates."),
        ("Model Benchmark Comparison", "model_comparison.csv", artifacts["model_comparison"], "Validation metrics across Random Forest, XGBoost, Decision Tree, and Logistic Regression."),
        ("Feature Importance Matrix", "forest_feature_importance.csv", artifacts["feature_importance"], "Gini importance weights across all 52 preprocessed features."),
        ("NYC Hospital Directory", "hospitals.csv", artifacts["hospitals"], "88 mapped NYC hospital facilities with coordinates and emergency flags."),
    ]

    for title, fname, df, desc in exports:
        if not df.empty:
            r1, r2 = st.columns([3.5, 1])
            with r1:
                st.markdown(f"**{title}** (`{fname}`) — {desc}")
            with r2:
                st.download_button(
                    label=f"EXPORT CSV ({len(df):,})",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name=fname,
                    mime="text/csv",
                    key=f"dl_{fname}",
                    use_container_width=True,
                )
            st.divider()

    if data_report:
        st.download_button(
            label="EXPORT PIPELINE AUDIT REPORT (data_report.json)",
            data=json.dumps(data_report, indent=2).encode("utf-8"),
            file_name="data_report.json",
            mime="application/json",
        )

# ==============================================================================
# 10. METHODOLOGY & LIMITATIONS
# ==============================================================================
elif active_page == "about":
    render_page_banner(
        "10",
        "Methodology, Architecture & Scientific Limitations",
        "Editorial documentation of dataset construction, leakage controls, and operational boundaries.",
    )

    m1, m2 = st.columns(2)
    with m1:
        render_section_header("Data Engineering & Leakage Prevention", "PIPELINE DESIGN")
        st.markdown(
            """
            - **Source Integration:** 93,080 NYC 2022 motor-vehicle collision records joined with hourly meteorological telemetry and NYC LION street-network geometry.
            - **Chronological Splitting:** Partitioned strictly by calendar day (~70% train, ~15% validation, ~15% test; 14,713 validation rows) to eliminate temporal data leakage.
            - **Target Formulation:** Outcome-derived severity classes (`0 = No Injury`, `1 = Injury`, `2 = Fatal`) without post-accident leakage variables.
            """
        )
    with m2:
        render_section_header("Known Scientific & Operational Limits", "MANDATORY DISCLOSURE")
        st.markdown(
            """
            - **Fatal Class Blindness (`Recall = 0.0`):** Only 37 fatal cases exist in the 14,713-record validation split; the classifier does not reliably detect Class 2 collisions.
            - **Conditional Probability Meaning:** `Risk Score = P(Injury) + P(Fatal)` quantifies severity likelihood *given a crash has occurred*, not baseline crash occurrence probability.
            - **Static Routing Estimates:** Hospital travel times use theoretical distance heuristics without real-time traffic congestion or emergency room capacity feeds.
            """
        )

render_mandatory_footer()