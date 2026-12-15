# 4.2 Database Design & Data Modeling

## 4.2.1 How the data is stored

The project does not use a database server (such as MySQL or PostgreSQL). All data is stored in **files**: CSV for tables, JSON for settings and reports, GeoJSON for road shapes, HTML for saved maps, and joblib for the trained model.

We chose files because:

- The notebooks process the data **once** and save the results. The dashboard only **reads** these files and never writes to them.
- The data is small enough for pandas to load in memory (the largest table has 93,080 rows).
- The dashboard runs on one machine and on Streamlit Community Cloud without a database server to set up.

Even without a database, the tables are linked with keys, like database tables. The three keys used to join the data are:

| Key | Links | Example |
|---|---|---|
| `cell_id` | A crash, its road features, and the geo results to one ~500 m grid cell | 28074 |
| `datetime` | A crash to the weather in the same hour | 2022-08-19 19:00 |
| `hospital_id` | A hospital to its recommendations and routes | 12 |

**How `cell_id` is built:** New York City is divided into a grid of squares of 0.005 degrees (about 500 m), starting from latitude 40.49 and longitude -74.26. A point's `row` and `col` are its square's position in the grid, and `cell_id = row × 1000 + col`.

## 4.2.2 Entity Relationship Diagram (ERD)

The main columns are shown for each entity. The full columns are in the logical schema (4.2.3).

```mermaid
erDiagram
    GRID_CELL ||--o{ CRASH : contains
    WEATHER_HOUR ||--o{ CRASH : "weather at crash hour"
    GRID_CELL ||--o{ ROAD_SEGMENT : contains
    GRID_CELL ||--o| CELL_ROAD_FEATURES : has
    GRID_CELL ||--o| HOTSPOT : "summarized as"
    GRID_CELL ||--o| HIGH_RISK_AREA : "ranked as"
    GRID_CELL ||--o{ HOSPITAL_RECOMMENDATION : gets
    HOSPITAL ||--o{ HOSPITAL_RECOMMENDATION : "recommended in"
    GRID_CELL ||--o{ EMERGENCY_ROUTE : "starts from"
    HOSPITAL ||--o{ EMERGENCY_ROUTE : "ends at"

    GRID_CELL {
        int cell_id PK
        int row
        int col
        float center_lat
        float center_lon
    }
    CRASH {
        int collision_id PK
        datetime datetime FK
        int cell_id FK
        float latitude
        float longitude
        string borough
        int severity_target
    }
    WEATHER_HOUR {
        datetime datetime PK
        float temperature_2m
        float rain_3h
        float snow_24h
        float black_ice
    }
    ROAD_SEGMENT {
        string physicalid
        int cell_id FK
        int rw_type
        float posted_speed
        float segmentlength
    }
    CELL_ROAD_FEATURES {
        int cell_id PK, FK
        float road_length_ft
        float mean_speed
        float highway_share
    }
    HOTSPOT {
        int cell_id PK, FK
        int accidents
        float injury_rate
    }
    HIGH_RISK_AREA {
        int cell_id PK, FK
        int accidents
        float injury_rate
        string risk_level
    }
    HOSPITAL {
        int hospital_id PK
        string hospital_name
        string hospital_type
        string emergency
        float latitude
        float longitude
    }
    HOSPITAL_RECOMMENDATION {
        int cell_id FK
        int hospital_id FK
        int rank
    }
    EMERGENCY_ROUTE {
        int cell_id FK
        int hospital_id FK
        float road_km
        float travel_min
    }
```

**Relationships:**

| Relationship | Type | Meaning |
|---|---|---|
| Grid cell to crash | One to many | Each crash is in one grid cell. A cell can have many crashes. |
| Weather hour to crash | One to many | Each crash gets the weather of its hour. One hour can have many crashes. |
| Grid cell to road segment | One to many | Each road segment is placed in the cell of its midpoint. |
| Grid cell to road features | One to one | The road segments of a cell are summarized into one row of 13 road features. |
| Grid cell to hotspot / high-risk area | One to zero or one | Only cells with crashes appear in these tables. |
| Grid cell and hospital to recommendation | Many to many | A cell gets several nearby hospitals, and a hospital can be recommended for many cells. |
| Grid cell and hospital to route | Many to many | A sample route goes from a cell to a hospital. |

## 4.2.3 Logical Schema

### GRID_CELL

| Column | Type | Key | Description |
|---|---|---|---|
| `cell_id` | int | PK | `row × 1000 + col` |
| `row`, `col` | int | | Position of the square in the grid |
| `center_lat`, `center_lon` | float | | Center of the square |
| `n_segments` | int | | Number of road segments in the cell |

### CRASH

One row per crash from NYC Open Data (Motor Vehicle Collisions, 2022), after removing crashes without coordinates.

| Column | Type | Key | Description |
|---|---|---|---|
| `collision_id` | int | PK | Crash ID from the source data |
| `datetime` | datetime | FK → WEATHER_HOUR | Crash time rounded down to the hour |
| `cell_id` | int | FK → GRID_CELL | Grid cell of the crash location |
| `latitude`, `longitude` | float | | Crash location |
| `borough` | string | | BROOKLYN, QUEENS, MANHATTAN, BRONX or STATEN ISLAND |
| `crash_hour` | int | | 0 to 23 |
| `crash_weekday` | string | | Monday to Sunday |
| `crash_month` | int | | 1 to 12 |
| `severity_target` | int | | 0 = No Injury, 1 = Injury, 2 = Fatal |

### WEATHER_HOUR

One row per hour of 2022.

| Column | Type | Key | Description |
|---|---|---|---|
| `datetime` | datetime | PK | The hour |
| `temperature_2m` | float | | Air temperature (°C) |
| `relative_humidity` | float | | Humidity (%) |
| `precipitation`, `rain` | float | | Precipitation and rain in the hour (mm) |
| `snowfall` | float | | Snowfall in the hour (cm) |
| `weather_code` | float | | WMO weather code |
| `wind_speed` | float | | Wind speed (km/h) |
| `rain_3h` | float | | Rain in the last 3 hours (mm) |
| `snow_24h` | float | | Snowfall in the last 24 hours (cm) |
| `black_ice` | float | | 1 if black ice was likely, otherwise 0 |

### ROAD_SEGMENT

One row per street segment from the NYC road centerline file, after cleaning.

| Column | Type | Key | Description |
|---|---|---|---|
| `physicalid` | string | | Street segment ID from the source data |
| `cell_id` | int | FK → GRID_CELL | Cell of the segment's midpoint |
| `rw_type` | int | | Road type (street, highway, bridge, tunnel, ramp...) |
| `posted_speed` | float | | Speed limit (mph) |
| `segmentlength` | float | | Length (feet) |
| `number_travel_lanes` | float | | Travel lanes |
| `streetwidth` | float | | Street width (feet) |
| `trafdir` | string | | Traffic direction (TW = two-way) |
| `geometry` | line | | Shape of the street on the map |

### CELL_ROAD_FEATURES

One row per grid cell. Each value is weighted by segment length.

| Column | Type | Key | Description |
|---|---|---|---|
| `cell_id` | int | PK, FK → GRID_CELL | |
| `road_length_ft` | float | | Total road length in the cell |
| `n_segments` | int | | Number of segments |
| `mean_speed`, `max_speed` | float | | Average and highest speed limit |
| `highway_share`, `bridge_tunnel_share`, `bike_lane_share`, `truck_route_share`, `two_way_share`, `snow_critical_share`, `speed_missing_share` | float | | Share of the road length with this property (0 to 1) |
| `mean_travel_lanes` | float | | Average travel lanes |
| `mean_street_width` | float | | Average street width (feet) |

### HOTSPOT and HIGH_RISK_AREA

Results of the geo analysis, one row per grid cell.

| Column | Type | Key | Description |
|---|---|---|---|
| `cell_id` | int | PK, FK → GRID_CELL | |
| `accidents` | int | | Number of crashes in the cell |
| `injury_rate` | float | | Share of crashes with injuries |
| Priority score | float | | High-risk areas only: score used to rank the cells |
| `risk_level` | string | | High-risk areas only: High, Medium or Low |

### HOSPITAL

Downloaded from OpenStreetMap with OSMnx (`amenity = hospital`), then the coordinates were cleaned and duplicates removed, leaving 88 hospitals.

| Column | Type | Key | Description |
|---|---|---|---|
| `hospital_id` | int | PK | |
| `hospital_name` | string | | |
| `hospital_type` | string | | For example general or psychiatric |
| `emergency` | string | | Whether the hospital has an emergency department |
| `beds` | int | | Number of beds |
| `latitude`, `longitude` | float | | Location |

### HOSPITAL_RECOMMENDATION and EMERGENCY_ROUTE

| Entity | Main columns | Description |
|---|---|---|
| HOSPITAL_RECOMMENDATION | `cell_id`, `hospital_id`, rank, distance | The nearest emergency hospitals for each grid cell |
| EMERGENCY_ROUTE | `cell_id`, `hospital_id`, road distance, travel time | Sample routes on the road network from a cell to a hospital |

## 4.2.4 Physical Schema

The table below lists the real files. The `dashboard/` files are in `dashboard/AI_Road_Safety_Final_Handoff/`, and their paths are set in `dashboard/src/config.py`.

| File | Format | Folder | Rows | What it holds | Used by |
|---|---|---|---|---|---|
| Crash records 2022 | CSV | `data/raw/` | 103,887 | Original NYC crash data (not on GitHub because of its size) | Notebooks |
| `Centerline_20261017.geojson` | GeoJSON | `data/raw/` | 122,329 | Original NYC road centerline (not on GitHub because of its size) | Roads notebook |
| `roads_clean.geojson` | GeoJSON | `data/processed/` | 112,711 | ROAD_SEGMENT after cleaning, 23 columns | Roads notebook |
| `cells_with_roads.csv` | CSV | `data/processed/` | 3,404 | GRID_CELL for cells that have roads | Notebooks |
| `cell_features.csv` | CSV | `data/processed/` | 3,404 | CELL_ROAD_FEATURES, 14 columns | Data merge |
| Hourly weather | CSV | `data/processed/` | One per hour of 2022 | WEATHER_HOUR | Data merge |
| Train / validation / test | CSV | `data/processed/` | 64,916 / 14,713 / 13,451 | CRASH joined with its road and weather features: the 29 model features and `severity_target`, split by date | Model notebooks |
| `data_report.json` | JSON | `.../data_reports/` | | Feature list, split dates and row counts | Notebooks, dashboard |
| `forest_fitted.joblib` | joblib | `.../model/` | | Final Random Forest pipeline with its preprocessing (about 54 MB) | Dashboard |
| `prediction_config.json` | JSON | `.../dashboard_integration/` | | Feature order, risk tier thresholds and class names | Dashboard |
| `model_input_schema.json` | JSON | `.../dashboard_integration/` | | Data type of each of the 29 features | Dashboard |
| `accident_hotspots.csv` | CSV | `.../geospatial/` | 3,025 | HOTSPOT | Dashboard |
| `high_risk_areas.csv` | CSV | `.../geospatial/` | 1,624 | HIGH_RISK_AREA | Dashboard |
| `risk_summary.csv` | CSV | `.../geospatial/` | | Count of cells per risk level | Dashboard |
| `hospitals.csv` | CSV | `.../geospatial/` | 88 | HOSPITAL, downloaded from OpenStreetMap | Dashboard |
| `hospital_recommendations.csv` | CSV | `.../geospatial/` | | HOSPITAL_RECOMMENDATION | Dashboard |
| `emergency_routes.csv` | CSV | `.../geospatial/` | | EMERGENCY_ROUTE | Dashboard |
| `*_map.html` | HTML | `.../geospatial/` | | Saved Folium maps (hotspots, high-risk areas, emergency route) | Dashboard |
| Model reports (`model_comparison.csv`, `final_test_results.csv`, `forest_feature_importance.csv`, ...) | CSV, PNG | `.../model_evaluation/`, `.../model/` | | Metrics, comparison, feature importance and charts | Dashboard |

**Data types in the files:** whole numbers are stored as `int64`, decimals as `float64`, and text as `object` (string). The data type of each model feature is written in `model_input_schema.json`, and the prediction function uses it to convert the inputs before sending them to the model.
