# Trajectory Prediction with Uncertainty — inD Dataset

## Overview

This project builds a trajectory-prediction and conflict-detection pipeline over the **inD (Intersection Drone) dataset** — naturalistic road-user trajectories recorded by UAV at four German urban intersections. The pipeline:

1. Loads raw data and parses OpenDRIVE + Lanelet2 maps
2. Annotates every vehicle track with a map-derived entering direction and maneuver
3. Filters pedestrians/cyclists by crosswalk containment
4. Clusters trajectories by `(entering_direction × maneuver)` or crosswalk membership
5. Trains a **Sparse Variational GP (SVGP)** per cluster for trajectory prediction with uncertainty
6. At runtime, detects vehicle-pedestrian conflicts inside the junction and outputs TTC, PET, and a composite risk score

---

## Dataset Summary

| Property | Value |
|---|---|
| Recordings | 33 (IDs 00–32) |
| Unique locations | 4 |
| Total unique tracks | 13,599 |
| Total duration | ~9.82 hours (35,349 s) |
| Frame rate | 25 fps (all recordings) |
| Speed limit | 50 km/h (13.89 m/s) |
| Country | Germany |
| Coordinate system | UTM zone 32N (EPSG:32632) |

---

## Agent Class Distribution

| Raw class | Trajectory label | Count | Share |
|---|---|---|---|
| `car` | `vehicle` | 7,876 | 57.9 % |
| `pedestrian` | `pedestrian` | 3,107 | 22.8 % |
| `bicycle` | `cyclist` | 2,259 | 16.6 % |
| `truck_bus` | `vehicle` | 357 | 2.6 % |
| **Total** | | **13,599** | |

- **Vehicles (`car` + `truck_bus`):** 8,233 tracks (60.5 %)
- **VRUs (`pedestrian` + `bicycle`):** 5,366 tracks (39.5 %)

The raw class string `truck_bus` is kept as a single token and must not be split. Both `car` and `truck_bus` map to the `vehicle` label; anything outside the four known classes maps to `misc`.

---

## Recording Locations

| Location ID | Intersection | Lat | Lon | UTM offset (x, y) | Recordings | Arms |
|---|---|---|---|---|---|---|
| 1 | Bendplatz | 50.78207 | 6.07117 | 293487.12, 5629711.58 | 11 (07–17) | 4 |
| 2 | Frankenburg | 50.76837 | 6.10228 | 295620.90, 5628102.00 | 12 (18–29) | 4 |
| 3 | Heckstraße | 50.77883 | 6.16553 | 300127.09, 5629091.06 | 3 (30–32) | 4 |
| 4 | ASEAG | 50.78505 | 6.13070 | 297631.32, 5629917.34 | 7 (00–06) | 3 |

The UTM offset is the `<offset>` value in the OpenDRIVE header for that location. It is **also** the `xUtmOrigin`/`yUtmOrigin` stored in each recording's `recordingMeta.csv` and is used to convert track-local coordinates to absolute UTM.

---

## Per-Recording Breakdown

| ID | Location | Duration (s) | Tracks | Cars | Trucks/Buses | Pedestrians | Bicycles | Day | Hour |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 4 | 961 | 384 | 296 | 28 | 29 | 31 | Wednesday | 16 |
| 01 | 4 | 1032 | 385 | 318 | 37 | 19 | 11 | Tuesday | 15 |
| 02 | 4 | 906 | 392 | 299 | 42 | 36 | 15 | Tuesday | 15 |
| 03 | 4 | 1027 | 304 | 244 | 30 | 23 | 7 | Monday | 12 |
| 04 | 4 | 648 | 182 | 162 | 15 | 4 | 1 | Monday | 12 |
| 05 | 4 | 941 | 312 | 259 | 28 | 15 | 10 | Monday | 13 |
| 06 | 4 | 1096 | 388 | 297 | 43 | 37 | 11 | Monday | 14 |
| 07 | 1 | 1055 | 212 | 140 | 10 | 43 | 19 | Tuesday | — |
| 08 | 1 | 1066 | 415 | 281 | 3 | 87 | 44 | Tuesday | — |
| 09 | 1 | 784 | 236 | 166 | 2 | 37 | 31 | Tuesday | — |
| 10 | 1 | 854 | 253 | 185 | 5 | 40 | 23 | Tuesday | — |
| 11 | 1 | 902 | 305 | 210 | 4 | 62 | 29 | Monday | 16 |
| 12 | 1 | 1127 | 410 | 262 | 6 | 91 | 51 | Monday | 16 |
| 13 | 1 | 995 | 357 | 226 | 5 | 80 | 46 | Monday | 16 |
| 14 | 1 | 1005 | 379 | 222 | 4 | 100 | 53 | Monday | 17 |
| 15 | 1 | 1083 | 345 | 222 | 8 | 67 | 48 | Tuesday | 15 |
| 16 | 1 | 1201 | 450 | 275 | 5 | 119 | 51 | Tuesday | 15 |
| 17 | 1 | 1050 | 376 | 255 | 7 | 75 | 39 | Tuesday | 16 |
| 18 | 2 | 1120 | 427 | 181 | 0 | 154 | 92 | Tuesday | 16 |
| 19 | 2 | 993 | 370 | 151 | 5 | 122 | 92 | Tuesday | 16 |
| 20 | 2 | 1302 | 499 | 210 | 0 | 155 | 134 | Tuesday | 16 |
| 21 | 2 | 1244 | 550 | 217 | 1 | 187 | 145 | Tuesday | 17 |
| 22 | 2 | 1232 | 562 | 218 | 0 | 182 | 162 | Tuesday | 17 |
| 23 | 2 | 1264 | 575 | 204 | 1 | 189 | 181 | Tuesday | 18 |
| 24 | 2 | 955 | 423 | 147 | 0 | 147 | 129 | Tuesday | 18 |
| 25 | 2 | 1248 | 539 | 222 | 5 | 193 | 119 | Wednesday | 16 |
| 26 | 2 | 1299 | 547 | 231 | 1 | 160 | 155 | Wednesday | 16 |
| 27 | 2 | 1328 | 594 | 201 | 2 | 221 | 170 | Wednesday | 17 |
| 28 | 2 | 1269 | 536 | 210 | 1 | 166 | 159 | Wednesday | 17 |
| 29 | 2 | 1299 | 613 | 228 | 0 | 223 | 162 | Wednesday | 17 |
| 30 | 3 | 1025 | 411 | 368 | 13 | 16 | 14 | Thursday | 13 |
| 31 | 3 | 1026 | 401 | 354 | 23 | 14 | 10 | Thursday | 13 |
| 32 | 3 | 1013 | 467 | 415 | 23 | 14 | 15 | Thursday | 14 |

---

## File Structure

```
trajectory_prediction_collision/
├── data/
│   ├── {ID}_tracks.csv              # Frame-by-frame positions, velocities, accelerations
│   ├── {ID}_tracksMeta.csv          # Per-agent metadata (class, dimensions, lifespan)
│   ├── {ID}_recordingMeta.csv       # Recording-level metadata (location, duration, fps)
│   ├── {ID}_background.png          # Aerial orthophoto of the scene
│   └── Data/
│       ├── drone-dataset-tools/     # Official inD Python toolkit
│       ├── inD-dataset-v1/          # v1 dataset (maps only; data files removed as duplicates)
│       │   └── maps/
│       │       ├── lanelets/        # Lanelet2 .osm files (v1)
│       │       └── opendrive/       # OpenDRIVE .xodr files (v1)
│       └── inD-dataset-v1.1/
│           └── maps/
│               ├── lanelets/        # Lanelet2 .osm files (used by pipeline)
│               │   ├── 01_bendplatz/location1.osm
│               │   ├── 02_frankenburg/location2.osm
│               │   ├── 03_heckstrasse/location3.osm
│               │   └── 04_aseag/location4.osm
│               └── opendrive/       # OpenDRIVE .xodr files (used by pipeline)
│                   ├── 01_bendplatz/bendplatz.xodr
│                   ├── 02_frankenburg/frankenburg.xodr
│                   ├── 03_heckstrasse/heckstrasse.xodr
│                   └── 04_aseag/aseag.xodr
├── src/
│   ├── loader.py                    # Steps 1–9: data loading and annotation pipeline
│   ├── sgpr.py                      # SVGP training and evaluation
│   └── conflict.py                  # Runtime conflict detection (TTC, PET, risk score)
├── visualization/
│   ├── tracks/
│   │   └── {ID}_tracks.png              # All-track plots (one per recording)
│   └── conflicts/
│       ├── {ID}_overview.png            # Junction map with all conflict points (risk heatmap)
│       └── {ID}_pair_{V}_{A}.png        # Per-pair detail: trajectories + GP predictions
├── visualize_tracks.py              # Generate all-track PNGs
├── visualize_conflicts.py           # Generate conflict overview + per-pair detail PNGs
└── README.md
```

---

## Data Schema

### `{ID}_tracks.csv`
Frame-by-frame state for every agent. One row = one frame of one track.

| Column | Unit | Description |
|---|---|---|
| `recordingId` | — | Recording index |
| `trackId` | — | Agent ID within the recording |
| `frame` | — | Frame number |
| `trackLifetime` | frames | Frames since agent entered the scene |
| `xCenter` | m | X position in local coordinate frame |
| `yCenter` | m | Y position in local coordinate frame |
| `heading` | deg | Agent heading angle |
| `width` | m | Bounding box width |
| `length` | m | Bounding box length |
| `xVelocity` | m/s | X velocity |
| `yVelocity` | m/s | Y velocity |
| `xAcceleration` | m/s² | X acceleration |
| `yAcceleration` | m/s² | Y acceleration |
| `lonVelocity` | m/s | Longitudinal velocity |
| `latVelocity` | m/s | Lateral velocity |
| `lonAcceleration` | m/s² | Longitudinal acceleration |
| `latAcceleration` | m/s² | Lateral acceleration |

The pipeline uses `xCenter`, `yCenter`, `xVelocity`, `yVelocity`, and `heading` directly. No derived differencing is applied.

### `{ID}_tracksMeta.csv`
One row per agent.

| Column | Description |
|---|---|
| `recordingId` | Recording index |
| `trackId` | Agent ID |
| `initialFrame` | First frame the agent appears |
| `finalFrame` | Last frame the agent appears |
| `numFrames` | Track duration in frames (`finalFrame − initialFrame + 1`) |
| `width` | Bounding box width (m) |
| `length` | Bounding box length (m) |
| `class` | Raw agent class: `car`, `truck_bus`, `pedestrian`, `bicycle` |

### `{ID}_recordingMeta.csv`
One row per recording.

| Column | Description |
|---|---|
| `recordingId` | Recording index |
| `locationId` | Location identifier (1–4) |
| `frameRate` | Frames per second (25 for all recordings) |
| `speedLimit` | Posted speed limit (m/s) |
| `weekday` | Day of week |
| `startTime` | Hour of day the recording started |
| `duration` | Recording duration (s) |
| `numTracks` | Total unique agents |
| `numVehicles` | Count of `car` + `truck_bus` agents |
| `numVRUs` | Count of `pedestrian` + `bicycle` agents |
| `latLocation` | Latitude of scene origin |
| `lonLocation` | Longitude of scene origin |
| `xUtmOrigin` | UTM easting of track local-frame origin (m) |
| `yUtmOrigin` | UTM northing of track local-frame origin (m) |
| `orthoPxToMeter` | Scale of the orthophoto (meters per pixel) |

---

## Coordinate Systems

Three coordinate frames are in use. Converting between them requires only addition (no rotation, since `<offset hdg="0">`).

| Frame | Used in | To reach UTM |
|---|---|---|
| **Track local** | `xCenter`, `yCenter` in `*_tracks.csv` | add `xUtmOrigin`, `yUtmOrigin` from `recordingMeta` |
| **xodr local** | geometry `x`, `y` in `.xodr` planView | add `<header><offset x=… y=…>` from the `.xodr` file |
| **UTM zone 32N** | Lanelet2 `.osm` nodes (projected from WGS84), junction polygon, maneuver paths, crosswalk polygons | already in UTM |

All map outputs from `src/loader.py` are expressed in **absolute UTM**. When testing whether a track position falls inside the junction polygon or a crosswalk polygon, add `x_utm_origin` / `y_utm_origin` to `xCenter` / `yCenter` first.

---

## Map Data

Both map formats cover the same four intersections. The pipeline reads exclusively from `inD-dataset-v1.1/maps/`.

### OpenDRIVE (`.xodr`)

| Location | File | Approach roads | Junction connections | Junction area |
|---|---|---|---|---|
| 1 Bendplatz | `bendplatz.xodr` | 4 | 16 | ~879 m² |
| 2 Frankenburg | `frankenburg.xodr` | 4 | 16 | ~893 m² |
| 3 Heckstraße | `heckstrasse.xodr` | 4 | 14 | ~1729 m² |
| 4 ASEAG | `aseag.xodr` | 3 | 9 | ~2315 m² |

**Road arm headings per location:**

| Location | Road arms → compass direction |
|---|---|
| 1 | `0`→S, `1`→W, `3`→N, `4`→E |
| 2 | `0`→SE, `2`→N, `5`→S, `6`→NW |
| 3 | `0`→N, `1`→S, `2`→S, `3`→NW |
| 4 | `0`→E, `5`→SE, `6`→SW |

Heading conversion: OpenDRIVE uses radians from East, CCW-positive. The pipeline converts to an 8-point compass label via `compass = (90° − hdg_deg) mod 360°`.

**Maneuver classification** is derived purely from the map, not from trajectory angle heuristics. For each `<connection>` element in a `<junction>`, the total heading change along the connecting road is computed as `Σ (curvature × segment_length)` over all `<geometry>` elements of that road:

| Heading change | Maneuver |
|---|---|
| \|Δhdg\| < 30° | `straight` |
| Δhdg > +30° | `left_turn` |
| Δhdg < −30° | `right_turn` |

The maneuver table is keyed on `(incomingRoad, linkedRoad)` where `linkedRoad` is resolved from the connecting road's `<link>` element: `contactPoint="start"` → successor is the exit road; `contactPoint="end"` → predecessor is the exit road.

### Lanelet2 (`.osm`)

| Location | Source | Count |
|---|---|---|
| 1 Bendplatz | `multipolygon/walkway` (fallback — no crosswalk lanelets present) | 10 |
| 2 Frankenburg | `lanelet/crosswalk` | 4 |
| 3 Heckstraße | `lanelet/crosswalk` | 4 |
| 4 ASEAG | `lanelet/crosswalk` | 10 |

For explicit crosswalk lanelets, the polygon ring is formed from the `left` boundary way (forward) concatenated with the `right` boundary way (reversed). OSM nodes are stored in WGS84 lat/lon and projected to UTM zone 32N (EPSG:32632) using pyproj.

---

## Pipeline

### `src/loader.py` — Steps 1–9

The entry point is `load_recording(rec_id)`, which runs all nine steps and returns a dict.

#### Step 1 — Load recording metadata

```python
meta = load_recording_meta(rec_id)
# → {frame_rate, location_id, x_utm_origin, y_utm_origin}
```

#### Step 2 — Parse maps

```python
opendrive  = parse_opendrive(location_id)
# → {junction_polygon, maneuver_table, approach_directions,
#    approach_road_geometries, xodr_offset}

crosswalks = parse_lanelet2(location_id)
# → [Shapely Polygon, ...]  (UTM, one per crosswalk)
```

`junction_polygon` is built as the union of all connecting-road centrelines buffered by 4 m. `maneuver_table` maps `(incomingRoad, linkedRoad) → {maneuver, path, heading_change_rad}`. `approach_directions` maps `road_id → compass_str`.

#### Steps 3–5 — Load tracks and assign labels

```python
tracks_df = load_tracks(rec_id, frame_rate)
# → DataFrame: recordingId, trackId, frame, xCenter, yCenter,
#              heading, xVelocity, yVelocity, xAcceleration,
#              yAcceleration, class, trajectory_label
```

Tracks shorter than `2.0 s × frame_rate` are dropped. Raw class is mapped to `trajectory_label`:

| Raw class | `trajectory_label` |
|---|---|
| `car` | `vehicle` |
| `truck_bus` | `vehicle` |
| `pedestrian` | `pedestrian` |
| `bicycle` | `cyclist` |
| anything else | `misc` |

#### Steps 6–7 — Assign entering direction and maneuver (vehicles)

```python
tracks_df = assign_vehicle_route(tracks_df, meta, opendrive_result)
# adds columns: entering_direction, maneuver
```

**Entering direction** is the compass label of the approach road the vehicle enters from — looked up from `approach_directions`. **Not** computed by differencing positions.

**Maneuver** is looked up from `maneuver_table[(incomingRoad, linkedRoad)]`. **No angle thresholds** are applied to the observed trajectory; the maneuver is a structural property of the OpenDRIVE connecting road geometry.

#### Step 8 — Filter pedestrian/cyclist trajectories by crosswalk

```python
tracks_df = filter_crosswalk_agents(tracks_df, meta, crosswalk_polygons)
# adds column: crosswalk_id
# keeps only VRU tracks that have ≥1 frame inside a crosswalk polygon
```

Track positions are converted to UTM before the containment test.

#### Step 9 — Cluster for SparseGPR

```python
clusters = build_clusters(tracks_df)
# → {"N_straight": DataFrame, "E_left_turn": DataFrame,
#    "pedestrian_cw2": DataFrame, ...}
```

Cluster keys follow the scheme:
- Vehicles: `"{entering_direction}_{maneuver}"` e.g. `"N_straight"`, `"W_left_turn"`
- Pedestrians: `"pedestrian_cw{id}"` e.g. `"pedestrian_cw2"`
- Cyclists: `"cyclist_cw{id}"` e.g. `"cyclist_cw0"`

Each cluster DataFrame has columns `track_id, t, x, y, vx, vy, heading` where `t ∈ [0, 1]` is normalised time within the track.

#### Full pipeline in one call

```python
import sys; sys.path.insert(0, "src")
from loader import load_recording

result = load_recording(0)   # recording 00 (location 4)

meta                = result["meta"]                # frame_rate, location_id, utm origin
junction_polygon    = result["junction_polygon"]    # Shapely geometry, UTM
maneuver_table      = result["maneuver_table"]      # {(in_road, linked_road): {...}}
approach_directions = result["approach_directions"] # {road_id: compass_str}
xodr_offset         = result["xodr_offset"]         # (dx, dy) metres
crosswalk_polygons  = result["crosswalk_polygons"]  # [Shapely Polygon, ...]
tracks              = result["tracks"]              # annotated pd.DataFrame
clusters            = result["clusters"]            # {cluster_key: pd.DataFrame}
```

---

### `src/sgpr.py` — SVGP Training and Evaluation

One `ClusterGP` (a pair of SVGP models, one for x, one for y) is trained per cluster key.

**Input features:** `(t, x0, y0, vx0, vy0)` — normalised time + entry state (first observed frame).  
**Outputs:** `xCenter`, `yCenter` at each timestep.  
**Architecture:** `CholeskyVariationalDistribution` + `VariationalStrategy` + ARD-RBF kernel. Trained with `VariationalELBO` and Adam.

**Default hyperparameters:**

| Parameter | Value |
|---|---|
| `N_INDUCING` | 100 |
| `N_EPOCHS` | 200 |
| `BATCH_SIZE` | 256 |
| `LR` | 0.01 |
| `MIN_CLUSTER_TRACKS` | 3 |

**Train all clusters for one location:**

```python
import sys; sys.path.insert(0, "src")
from sgpr import train_location, evaluate_location

# Train on 80% of recordings, hold out 20% for evaluation
models = train_location(
    location_id=4,
    test_fraction=0.2,
    save_dir="models/location4",   # omit to skip saving
)
# → {"E_left_turn": ClusterGP, "E_straight": ClusterGP, ...}
```

**Quick smoke-test with fast hyperparameters:**

```python
models = train_location(4, test_fraction=0.2, n_inducing=30, n_epochs=30, lr=0.05)
```

**Evaluate on held-out recordings:**

```python
eval_df = evaluate_location(location_id=4, models=models, test_fraction=0.2)
# Returns DataFrame: cluster_key, rec_id, n_tracks, ADE (m), FDE (m), NLL
print(eval_df.groupby("cluster_key")[["ADE", "FDE", "NLL"]].mean())
```

Metrics:
- **ADE** — Average Displacement Error: mean L2 over all predicted timesteps (m)
- **FDE** — Final Displacement Error: L2 at the last predicted position (m)
- **NLL** — Mean negative log-likelihood under the GP predictive distribution (lower = better calibrated)

**Save and load a model:**

```python
from pathlib import Path
from sgpr import ClusterGP

# Save (done automatically if save_dir is passed to train_location)
models["E_straight"].save(Path("models/location4/E_straight"))

# Load
gp = ClusterGP.load("E_straight", Path("models/location4/E_straight"))

# Predict: returns (mean_x, std_x, mean_y, std_y) arrays of length K
mean_x, std_x, mean_y, std_y = gp.predict(
    t_query=np.linspace(0, 1, 50),
    x0=10.2, y0=-3.5, vx0=4.1, vy0=0.3
)
```

**Train all four locations:**

```python
for loc in [1, 2, 3, 4]:
    models = train_location(loc, save_dir=f"models/location{loc}")
    eval_df = evaluate_location(loc, models)
    print(eval_df.groupby("cluster_key")[["ADE", "FDE", "NLL"]].mean())
```

---

### `src/conflict.py` — Runtime Conflict Detection

At each frame of a recording, `ConflictDetector` identifies vehicle-pedestrian/cyclist pairs whose predicted trajectories come dangerously close, and outputs TTC, PET, and a risk score.

**Constants:**

| Constant | Value | Meaning |
|---|---|---|
| `D_COLLISION` | 2.0 m | Separation threshold for collision |
| `TTC_CRITICAL` | 3.0 s | TTC below this → high risk |
| `PET_CRITICAL` | 5.0 s | PET below this → high risk |
| `W_TTC` | 0.6 | Weight of TTC in composite risk |
| `W_PET` | 0.4 | Weight of PET in composite risk |

**`ConflictResult` fields:**

| Field | Description |
|---|---|
| `frame` | Frame number |
| `vehicle_id` | Track ID of the vehicle |
| `agent_id` | Track ID of the pedestrian or cyclist |
| `ttc` | Time To Collision (s); `np.inf` if no collision predicted |
| `pet` | Post-Encroachment Time (s); negative = simultaneous occupancy |
| `conflict_prob` | P(min separation < 2 m) under Gaussian approximation ∈ [0, 1] |
| `risk_score` | Composite risk ∈ [0, 1] |
| `conflict_x` | Local-frame x of predicted conflict midpoint |
| `conflict_y` | Local-frame y of predicted conflict midpoint |
| `min_sep` | Minimum predicted separation (m) |

**Risk score formula:**

```
risk_TTC = max(0, 1 − TTC / TTC_CRITICAL)²
risk_PET = max(0, 1 − PET / PET_CRITICAL)²
risk     = conflict_prob × (0.6 × risk_TTC + 0.4 × risk_PET)
```

**Detect conflicts at a single frame:**

```python
import sys; sys.path.insert(0, "src")
from loader import load_recording
from conflict import ConflictDetector

result   = load_recording(6)
detector = ConflictDetector(
    models=models,                            # {cluster_key: ClusterGP}
    meta=result["meta"],
    junction_polygon=result["junction_polygon"],
    crosswalk_polygons=result["crosswalk_polygons"],
)

frame_results = detector.process_frame(
    tracks_df=result["tracks"],
    current_frame=500,
    n_predict_frames=50,   # 50 frames = 2 s at 25 fps
)
for r in frame_results:
    print(f"veh {r.vehicle_id} ↔ agt {r.agent_id}  TTC={r.ttc:.2f}s  risk={r.risk_score:.3f}")
```

**Run across every frame of a recording:**

```python
from conflict import detect_all_conflicts

conflicts = detect_all_conflicts(
    tracks_df=result["tracks"],
    models=models,
    meta=result["meta"],
    junction_polygon=result["junction_polygon"],
    crosswalk_polygons=result["crosswalk_polygons"],
    n_predict_frames=50,
    min_risk=0.1,   # filter out near-zero risk pairs
)
# Returns DataFrame sorted by risk_score descending
print(conflicts.head(10))
```

---

## Quick-Start Commands

### Install dependencies

```bash
pip install pandas numpy matplotlib pillow shapely pyproj gpytorch torch
```

### Generate track visualizations

```bash
python visualize_tracks.py
# Output: visualization/tracks/00_tracks.png … 32_tracks.png
```

Color coding: blue = car, dark navy = truck/bus, red = pedestrian, green = bicycle. Dots mark trajectory start points.

### Generate conflict visualizations (fast smoke-test)

```bash
python visualize_conflicts.py --location 4 --n_inducing 30 --n_epochs 30 --lr 0.05
# Output: visualization/conflicts/06_overview.png
#         visualization/conflicts/06_pair_{V}_{A}.png  (top 6 pairs)
```

### Generate conflict visualizations (full quality)

```bash
python visualize_conflicts.py --location 4
# Uses N_INDUCING=100, N_EPOCHS=200 — takes longer but better GP fit

# Specific recording:
python visualize_conflicts.py --location 4 --rec 6

# Control number of per-pair detail plots:
python visualize_conflicts.py --location 4 --top_n 10
```

### Run the full pipeline for one recording

```python
import sys; sys.path.insert(0, "src")
from loader import load_recording
result = load_recording(0)
print(result["tracks"]["trajectory_label"].value_counts())
print(list(result["clusters"].keys()))
```

### Train and evaluate SVGP models (location 4, fast settings)

```python
import sys; sys.path.insert(0, "src")
from sgpr import train_location, evaluate_location

models  = train_location(4, test_fraction=0.2, n_inducing=30, n_epochs=30, lr=0.05)
eval_df = evaluate_location(4, models, test_fraction=0.2)
print(eval_df)
```

### Train and evaluate SVGP models (all locations, full settings)

```python
import sys; sys.path.insert(0, "src")
from sgpr import train_location, evaluate_location

for loc in [1, 2, 3, 4]:
    models = train_location(loc, save_dir=f"models/location{loc}")
    eval_df = evaluate_location(loc, models)
    print(f"\n=== Location {loc} ===")
    print(eval_df.groupby("cluster_key")[["ADE", "FDE", "NLL"]].mean().to_string())
```

### Run conflict detection on a recording

```python
import sys; sys.path.insert(0, "src")
from loader import load_recording
from sgpr import train_location
from conflict import detect_all_conflicts

# Train models for the location first (or load from disk)
models = train_location(4, save_dir="models/location4")

result    = load_recording(6)   # held-out recording from location 4
conflicts = detect_all_conflicts(
    result["tracks"], models, result["meta"],
    result["junction_polygon"], result["crosswalk_polygons"],
    min_risk=0.05,
)
print(conflicts[["frame", "vehicle_id", "agent_id", "ttc", "pet", "risk_score"]].head(20))
```

### Load saved models and run inference

```python
import sys; sys.path.insert(0, "src")
from pathlib import Path
from sgpr import ClusterGP
import numpy as np

gp = ClusterGP.load("E_straight", Path("models/location4/E_straight"))
mean_x, std_x, mean_y, std_y = gp.predict(
    t_query=np.linspace(0, 1, 50),
    x0=10.2, y0=-3.5, vx0=4.1, vy0=0.3,
)
```

---

## Conflict Visualizations

`visualize_conflicts.py` produces two types of plot per recording.

### Overview (`{ID}_overview.png`)

Junction-wide map showing every track lightly and all conflict points colour-coded by risk score (yellow → red). The crosswalk polygons are shown in gold and the junction boundary in grey.

- Each dot is one vehicle-VRU conflict event at one frame
- Colour ramp: yellow = low risk, dark red = high risk (risk ∈ [0, 1])
- Dense clusters of red dots indicate persistent high-risk interactions

**Recording 06 (location 4, held-out):** 57,976 conflict events across 218 unique vehicle-VRU pairs, 10,692 frames (39% of recording).

### Per-pair detail (`{ID}_pair_{V}_{A}.png`)

One plot per top-N highest-risk vehicle-VRU pair. Each plot shows:

| Element | Description |
|---|---|
| Solid blue line | Vehicle observed trajectory (past) |
| Solid red/green line | Pedestrian/cyclist observed trajectory (past) |
| Square / triangle marker | Agent positions at the peak-risk frame |
| Dashed blue line | Vehicle GP-predicted trajectory (future) |
| Dashed red/green line | VRU GP-predicted trajectory (future) |
| Shaded ellipses (±1σ) | Predictive uncertainty at every 5th predicted step |
| Orange star | Conflict point (midpoint of minimum predicted separation) |
| Orange dashed circle | 2 m collision-radius ring around conflict point |
| Coloured scatter dots | All conflict events for this pair, coloured by risk score |

Title shows: peak risk score · TTC · PET · P(collision) · peak frame number.

**Top pairs from recording 06:**

| Vehicle | VRU | Peak risk | TTC (s) | PET (s) |
|---|---|---|---|---|
| 5 | 336 | 0.703 | 0.04 | −1.96 |
| 4 | 164 | 0.703 | 0.04 | −1.96 |
| 0 | 3 | 0.703 | 0.04 | −1.96 |
| 4 | 3 | 0.703 | 0.04 | −1.96 |
| 4 | 336 | 0.703 | 0.04 | −1.96 |
| 0 | 23 | 0.703 | 0.04 | −1.96 |

Negative PET means simultaneous junction occupancy — the vehicle and VRU are predicted to be in the conflict zone at the same time.
