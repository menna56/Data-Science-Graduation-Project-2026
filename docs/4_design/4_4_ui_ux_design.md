# 4.4 UI/UX Design & Dashboard Architecture — ROADGUARD AI

## 1. Design Identity & Color System
- **Theme:** Dark Geospatial-Intelligence UI (`#0B1120` deep slate background, `#0F172A` sidebar/cards, `#38BDF8` sky-blue accents) to ensure high contrast for heatmaps, Folium geospatial layers, and telemetry charts.
- **Semantic Severity Color Encoding:**
  - `Class 0 (No Injury)`: `#10B981` (Emerald Green)
  - `Class 1 (Injury)`: `#F59E0B` (Amber)
  - `Class 2 (Fatal)`: `#EF4444` (Crimson Red)

## 2. Information Architecture (10 Platform Modules)
1. **Executive Overview:** Top-level KPIs (93,080 source records, 14,713 validation records, 0.3627 Macro F1, 0.00 Fatal Recall), class distribution, and risk tier summary.
2. **Geographic Intelligence:** Interactive Folium maps (`high_risk_areas_map.html` & `accident_hotspots_map.html`) with risk-level filtering.
3. **Data Explorer:** Searchable and filterable tables for priority cells, hotspots, and NYC hospitals.
4. **Weather & Temporal Analysis:** Time-of-day and borough error breakdowns alongside analytical charts.
5. **Model Performance:** Candidate classifier benchmark table, validation confusion matrix, and generalization checks.
6. **Prediction Playground:** Real-time inference form covering all 29 schema features (`forest_fitted.joblib`), probability breakdown, composite risk score (`P(Injury) + P(Fatal)`), and top-3 nearest candidate hospitals.
7. **Explainable AI:** Interactive global Random Forest feature importance ranking with correlation-vs-causation scientific notice.
8. **Emergency Intelligence:** Sample emergency route map (`emergency_route_map.html`), evaluated routes, and cell-to-hospital recommendations.
9. **Reports & Exports:** One-click CSV and JSON downloads for all analytical datasets.
10. **About & Limitations:** Chronological split methodology, `Fatal Recall = 0.0` disclosure, and mandatory safety disclaimer.

## 3. Safety & Scientific Integrity Guardrails
- Persistent `Fatal Recall = 0.0` warning banner across overview, evaluation, and prediction views.
- Mandatory safety disclaimer displayed across all pages clarifying that hospital travel times are theoretical estimates and not live emergency dispatch.