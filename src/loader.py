"""
src/loader.py
Full inD trajectory-prediction pipeline — Steps 1–9.

Step 1  Load recordingMeta → frameRate, locationId, xUtmOrigin, yUtmOrigin
Step 2  Parse OpenDRIVE (.xodr) → junction polygon, maneuver table,
        approach road directions + centrelines
        Parse Lanelet2 (.osm)  → crosswalk polygons
Step 3  Load tracksMeta → class map + duration-filtered track id set
Step 4  Load tracks, inner-join filtered ids, merge class, majority-vote label
Step 5  Trajectory label mapping (car/truck_bus→vehicle, bicycle→cyclist, …)
Step 6  Assign entering direction per vehicle from map road arm headings
Step 7  Assign maneuver per vehicle from junction connection lookup
Step 8  Filter pedestrian/cyclist tracks to crosswalk-contained trajectories
Step 9  Cluster by (entering_direction × maneuver) for SparseGPR training
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

# ── Paths ──────────────────────────────────────────────────────────────────────
_ROOT     = Path(__file__).resolve().parent.parent
_DATA     = _ROOT / "data"
_MAP_ROOT = _DATA / "Data" / "inD-dataset-v1.1" / "maps"

_XODR: Dict[int, Path] = {
    1: _MAP_ROOT / "opendrive" / "01_bendplatz"   / "bendplatz.xodr",
    2: _MAP_ROOT / "opendrive" / "02_frankenburg" / "frankenburg.xodr",
    3: _MAP_ROOT / "opendrive" / "03_heckstrasse" / "heckstrasse.xodr",
    4: _MAP_ROOT / "opendrive" / "04_aseag"       / "aseag.xodr",
}
_OSM: Dict[int, Path] = {
    1: _MAP_ROOT / "lanelets" / "01_bendplatz"    / "location1.osm",
    2: _MAP_ROOT / "lanelets" / "02_frankenburg"  / "location2.osm",
    3: _MAP_ROOT / "lanelets" / "03_heckstrasse"  / "location3.osm",
    4: _MAP_ROOT / "lanelets" / "04_aseag"        / "location4.osm",
}

# ── Configuration ──────────────────────────────────────────────────────────────
MIN_DURATION_S  = 2.0   # tracks shorter than this are discarded
ROAD_BUFFER_M   = 4.0   # half-width buffering connecting-road centrelines
STRAIGHT_DEG    = 30.0  # |Δheading| threshold separating straight from turns
N_ROUTE_FRAMES  = 10    # frames sampled at entry/exit to match approach road
MAX_ROAD_DIST_M = 20.0  # maximum distance to accept a road match as valid

# ── Label mapping ──────────────────────────────────────────────────────────────
_CLASS_TO_LABEL: Dict[str, str] = {
    "car":        "vehicle",
    "truck_bus":  "vehicle",
    "pedestrian": "pedestrian",
    "bicycle":    "cyclist",
}


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 – recording metadata
# ══════════════════════════════════════════════════════════════════════════════

def load_recording_meta(rec_id: int) -> dict:
    """
    Read XX_recordingMeta.csv.

    Returns
    -------
    dict with keys: frame_rate, location_id, x_utm_origin, y_utm_origin
    """
    row = pd.read_csv(_DATA / f"{rec_id:02d}_recordingMeta.csv").iloc[0]
    return {
        "frame_rate":   float(row["frameRate"]),
        "location_id":  int(row["locationId"]),
        "x_utm_origin": float(row["xUtmOrigin"]),
        "y_utm_origin": float(row["yUtmOrigin"]),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Step 2a – OpenDRIVE parsing
# ══════════════════════════════════════════════════════════════════════════════

def _sample_geometry(geo: ET.Element, n: int = 20) -> List[Tuple[float, float]]:
    """
    Sample n+1 points along one <geometry> element (<line> or <arc>).

    Arc parametric form:
        x(s) = x0 + (sin(hdg + k·s) − sin(hdg)) / k
        y(s) = y0 − (cos(hdg + k·s) − cos(hdg)) / k
    """
    x0  = float(geo.attrib["x"])
    y0  = float(geo.attrib["y"])
    hdg = float(geo.attrib["hdg"])
    L   = float(geo.attrib["length"])
    arc = geo.find("arc")
    pts: List[Tuple[float, float]] = []
    for i in range(n + 1):
        s = L * i / n
        if arc is not None:
            k = float(arc.attrib["curvature"])
            if abs(k) < 1e-9:
                pts.append((x0 + s * math.cos(hdg), y0 + s * math.sin(hdg)))
            else:
                pts.append((
                    x0 + (math.sin(hdg + k * s) - math.sin(hdg)) / k,
                    y0 - (math.cos(hdg + k * s) - math.cos(hdg)) / k,
                ))
        else:
            pts.append((x0 + s * math.cos(hdg), y0 + s * math.sin(hdg)))
    return pts


def _total_heading_change(road: ET.Element) -> float:
    """Σ(curvature × length) over all <geometry> segments. Positive = CCW = left."""
    delta = 0.0
    for geo in road.findall("./planView/geometry"):
        arc = geo.find("arc")
        if arc is not None:
            delta += float(arc.attrib["curvature"]) * float(geo.attrib["length"])
    return delta


def _classify_maneuver(hdg_change_rad: float) -> str:
    threshold = math.radians(STRAIGHT_DEG)
    if abs(hdg_change_rad) < threshold:
        return "straight"
    return "left_turn" if hdg_change_rad > 0 else "right_turn"


def _compass_from_opendrive_hdg(hdg_rad: float) -> str:
    """OpenDRIVE heading (rad, East=0, CCW+) → 8-point compass (North=0°, CW+)."""
    compass    = (90.0 - math.degrees(hdg_rad)) % 360.0
    boundaries = [22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5]
    labels     = ["NE", "E", "SE", "S", "SW", "W", "NW", "N"]
    for bound, label in zip(boundaries, labels):
        if compass < bound:
            return label
    return "N"


def _linked_road(conn_road: ET.Element, contact_point: str) -> Optional[str]:
    """
    Resolve the exit (linked) road from a connecting road's <link> element.

    contactPoint="start" → vehicle enters at s=0, exits at s=L → successor
    contactPoint="end"   → vehicle enters at s=L, exits at s=0 → predecessor
    """
    link = conn_road.find("link")
    if link is None:
        return None
    side = "successor" if contact_point == "start" else "predecessor"
    elem = link.find(side)
    if elem is not None and elem.attrib.get("elementType") == "road":
        return elem.attrib["elementId"]
    return None


def parse_opendrive(location_id: int) -> dict:
    """
    Parse the OpenDRIVE map for one location. All geometry in UTM.

    Returns
    -------
    junction_polygon         : Shapely geometry — union of buffered connecting roads
    maneuver_table           : {(incomingRoad, linkedRoad):
                                    {maneuver, path [(utm_x,utm_y)], heading_change_rad}}
    approach_directions      : {road_id: compass_str}
    approach_road_geometries : {road_id: [(utm_x, utm_y), …]}  ← centreline samples
    xodr_offset              : (dx, dy) added to xodr local coords to reach UTM
    """
    tree = ET.parse(_XODR[location_id])
    root = tree.getroot()

    off = root.find("./header/offset")
    dx  = float(off.attrib.get("x", 0)) if off is not None else 0.0
    dy  = float(off.attrib.get("y", 0)) if off is not None else 0.0

    def to_utm(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        return [(x + dx, y + dy) for x, y in pts]

    all_roads:  Dict[str, ET.Element] = {r.attrib["id"]: r for r in root.findall("road")}
    junc_roads: set[str]              = {
        rid for rid, r in all_roads.items()
        if r.attrib.get("junction", "-1") != "-1"
    }

    # ── Approach road directions + centreline geometries ──────────────────────
    approach_directions:      Dict[str, str]                     = {}
    approach_road_geometries: Dict[str, List[Tuple[float, float]]] = {}

    for rid, road in all_roads.items():
        if rid in junc_roads:
            continue
        link = road.find("link")
        if link is None:
            continue
        if not any(c.attrib.get("elementType") == "junction" for c in link):
            continue

        first_geo = road.find("./planView/geometry")
        if first_geo is None:
            continue

        approach_directions[rid] = _compass_from_opendrive_hdg(
            float(first_geo.attrib["hdg"])
        )

        local_pts: List[Tuple[float, float]] = []
        for geo in road.findall("./planView/geometry"):
            local_pts.extend(_sample_geometry(geo))
        approach_road_geometries[rid] = to_utm(local_pts)

    # ── Junction connections → maneuver table + junction polygon ──────────────
    maneuver_table: Dict[Tuple[str, str], dict] = {}
    road_buffers: List = []

    for junction in root.findall("junction"):
        for conn in junction.findall("connection"):
            incoming   = conn.attrib["incomingRoad"]
            connecting = conn.attrib["connectingRoad"]
            contact    = conn.attrib.get("contactPoint", "start")

            if connecting not in all_roads:
                continue
            conn_road = all_roads[connecting]

            local_pts = []
            for geo in conn_road.findall("./planView/geometry"):
                local_pts.extend(_sample_geometry(geo))
            utm_pts = to_utm(local_pts)

            if len(utm_pts) >= 2:
                road_buffers.append(LineString(utm_pts).buffer(ROAD_BUFFER_M))

            linked = _linked_road(conn_road, contact)
            if linked is not None:
                hc = _total_heading_change(conn_road)
                maneuver_table[(incoming, linked)] = {
                    "maneuver":           _classify_maneuver(hc),
                    "path":               utm_pts,
                    "heading_change_rad": hc,
                }

    junction_polygon = unary_union(road_buffers) if road_buffers else Polygon()

    return {
        "junction_polygon":         junction_polygon,
        "maneuver_table":           maneuver_table,
        "approach_directions":      approach_directions,
        "approach_road_geometries": approach_road_geometries,
        "xodr_offset":              (dx, dy),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Step 2b – Lanelet2 OSM parsing (crosswalks)
# ══════════════════════════════════════════════════════════════════════════════

def parse_lanelet2(location_id: int) -> List[Polygon]:
    """
    Extract crosswalk polygons from the Lanelet2 .osm map.

    Primary: lanelets with subtype="crosswalk"  (locations 2, 3, 4).
    Fallback: multipolygons with subtype="walkway" (location 1 has none).

    All polygons are returned in UTM zone 32N (EPSG:32632).
    """
    tree = ET.parse(_OSM[location_id])
    root = tree.getroot()

    to_utm32 = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)

    nodes: Dict[str, Tuple[float, float]] = {}
    for node in root.findall("node"):
        lat, lon = float(node.attrib["lat"]), float(node.attrib["lon"])
        nodes[node.attrib["id"]] = to_utm32.transform(lon, lat)

    ways: Dict[str, List[str]] = {
        w.attrib["id"]: [nd.attrib["ref"] for nd in w.findall("nd")]
        for w in root.findall("way")
    }

    def coords_of(way_id: str) -> List[Tuple[float, float]]:
        return [nodes[n] for n in ways.get(way_id, []) if n in nodes]

    def tags_of(elem: ET.Element) -> Dict[str, str]:
        return {t.attrib["k"]: t.attrib["v"] for t in elem.findall("tag")}

    polygons: List[Polygon] = []
    found_crosswalk_lanelets = False

    for rel in root.findall("relation"):
        t = tags_of(rel)
        if t.get("type") != "lanelet" or t.get("subtype") != "crosswalk":
            continue
        found_crosswalk_lanelets = True
        left_coords: List[Tuple[float, float]] = []
        right_coords: List[Tuple[float, float]] = []
        for member in rel.findall("member"):
            if member.attrib.get("type") != "way":
                continue
            role = member.attrib.get("role", "")
            c    = coords_of(member.attrib["ref"])
            if role == "left":
                left_coords = c
            elif role == "right":
                right_coords = c
        ring = left_coords + list(reversed(right_coords))
        if len(ring) >= 3:
            try:
                polygons.append(Polygon(ring))
            except Exception:
                pass

    if not found_crosswalk_lanelets:
        for rel in root.findall("relation"):
            t = tags_of(rel)
            if t.get("type") != "multipolygon" or t.get("subtype") != "walkway":
                continue
            outer: List[Tuple[float, float]] = []
            for member in rel.findall("member"):
                if member.attrib.get("type") == "way" and member.attrib.get("role") == "outer":
                    outer.extend(coords_of(member.attrib["ref"]))
            if len(outer) >= 3:
                try:
                    polygons.append(Polygon(outer))
                except Exception:
                    pass

    return polygons


# ══════════════════════════════════════════════════════════════════════════════
# Steps 3–5 – Track loading, filtering, labelling
# ══════════════════════════════════════════════════════════════════════════════

def load_tracks(rec_id: int, frame_rate: float) -> pd.DataFrame:
    """
    Steps 3–5: load, filter, and label tracks.

    Step 3: filter tracksMeta to tracks with finalFrame − initialFrame > frame_rate × MIN_DURATION_S.
    Step 4: inner-join tracks.csv against filtered ids; attach class from tracksMeta dict.
    Step 5: majority-vote class per trackId → trajectory_label via _CLASS_TO_LABEL.

    Returns DataFrame with columns:
        recordingId, trackId, frame, xCenter, yCenter, heading,
        xVelocity, yVelocity, xAcceleration, yAcceleration,
        class, trajectory_label
    """
    prefix = f"{rec_id:02d}"

    tmeta      = pd.read_csv(_DATA / f"{prefix}_tracksMeta.csv")
    duration   = tmeta["finalFrame"] - tmeta["initialFrame"]
    tmeta      = tmeta[duration > frame_rate * MIN_DURATION_S].copy()

    valid_ids  = set(tmeta["trackId"])
    class_map  = tmeta.set_index("trackId")["class"].to_dict()

    tracks = pd.read_csv(_DATA / f"{prefix}_tracks.csv")
    tracks = tracks[tracks["trackId"].isin(valid_ids)].copy()
    tracks["class"] = tracks["trackId"].map(class_map)

    tracks = tracks[[
        "recordingId", "trackId", "frame",
        "xCenter", "yCenter", "heading",
        "xVelocity", "yVelocity",
        "xAcceleration", "yAcceleration",
        "class",
    ]].reset_index(drop=True)

    majority_class = (
        tracks.groupby("trackId")["class"]
        .agg(lambda s: s.mode().iloc[0])
    )
    trajectory_label = majority_class.map(
        lambda c: _CLASS_TO_LABEL.get(c, "misc")
    ).rename("trajectory_label")

    return tracks.merge(trajectory_label, on="trackId")


# ══════════════════════════════════════════════════════════════════════════════
# Steps 6–7 – Vehicle route annotation (entering direction + maneuver)
# ══════════════════════════════════════════════════════════════════════════════

def _nearest_approach_road(
    utm_x: np.ndarray,
    utm_y: np.ndarray,
    road_lines: Dict[str, LineString],
) -> Tuple[Optional[str], float]:
    """Return (road_id, min_dist_m) for the approach road closest to the sample points."""
    best_road, best_dist = None, float("inf")
    for road_id, line in road_lines.items():
        for x, y in zip(utm_x, utm_y):
            d = line.distance(Point(x, y))
            if d < best_dist:
                best_dist, best_road = d, road_id
    return best_road, best_dist


def assign_vehicle_route(
    tracks_df: pd.DataFrame,
    meta: dict,
    opendrive_result: dict,
) -> pd.DataFrame:
    """
    Steps 6–7: add entering_direction and maneuver columns to every row.

    For each vehicle track:
    1. Convert all frame positions to UTM.
    2. Separate frames outside the junction polygon.
    3. First N_ROUTE_FRAMES outside frames → nearest approach road → incomingRoad
       → entering_direction from approach_directions[incomingRoad].
    4. Last N_ROUTE_FRAMES outside frames → nearest approach road → linkedRoad.
    5. maneuver_table[(incomingRoad, linkedRoad)] → maneuver.

    Entering direction is a road-arm property read from the map; no position
    differencing is applied to the trajectory data itself.
    Maneuver type is derived from the connecting road's integrated curvature; no
    angle thresholds are applied to the observed trajectory.

    Non-vehicle rows receive NaN for both columns.
    Vehicle rows that cannot be matched within MAX_ROAD_DIST_M also receive NaN.
    """
    junction_poly  = opendrive_result["junction_polygon"]
    maneuver_table = opendrive_result["maneuver_table"]
    approach_dirs  = opendrive_result["approach_directions"]
    approach_geoms = opendrive_result["approach_road_geometries"]

    x_off = meta["x_utm_origin"]
    y_off = meta["y_utm_origin"]

    road_lines: Dict[str, LineString] = {
        rid: LineString(pts)
        for rid, pts in approach_geoms.items()
        if len(pts) >= 2
    }

    # Prepare junction polygon for fast repeated containment tests
    shapely.prepare(junction_poly)

    vehicle_ids = tracks_df.loc[
        tracks_df["trajectory_label"] == "vehicle", "trackId"
    ].unique()

    entering_dir: Dict[int, Optional[str]] = {}
    maneuver:     Dict[int, Optional[str]] = {}

    for track_id in vehicle_ids:
        grp   = tracks_df[tracks_df["trackId"] == track_id].sort_values("frame")
        utm_x = grp["xCenter"].values + x_off
        utm_y = grp["yCenter"].values + y_off

        # Vectorised junction containment check (shapely 2.x broadcasting)
        pts_arr = shapely.points(utm_x, utm_y)
        inside  = shapely.contains(junction_poly, pts_arr)
        outside = ~inside

        out_idx = np.where(outside)[0]

        # Graceful fallback if the whole track is inside the junction
        if len(out_idx) == 0:
            out_idx = np.arange(len(utm_x))

        entry_idx = out_idx[:N_ROUTE_FRAMES]
        exit_idx  = out_idx[-N_ROUTE_FRAMES:]

        incoming, inc_dist = _nearest_approach_road(
            utm_x[entry_idx], utm_y[entry_idx], road_lines
        )
        linked, _ = _nearest_approach_road(
            utm_x[exit_idx], utm_y[exit_idx], road_lines
        )

        if inc_dist > MAX_ROAD_DIST_M or incoming is None:
            entering_dir[track_id] = None
            maneuver[track_id]     = None
            continue

        entering_dir[track_id] = approach_dirs.get(incoming)
        mv = maneuver_table.get((incoming, linked), {})
        maneuver[track_id] = mv.get("maneuver") if mv else None

    out = tracks_df.copy()
    out["entering_direction"] = out["trackId"].map(entering_dir)
    out["maneuver"]           = out["trackId"].map(maneuver)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Step 8 – Pedestrian/cyclist crosswalk filtering
# ══════════════════════════════════════════════════════════════════════════════

def filter_crosswalk_agents(
    tracks_df: pd.DataFrame,
    meta: dict,
    crosswalk_polygons: List[Polygon],
) -> pd.DataFrame:
    """
    Step 8: retain only pedestrian and cyclist tracks that pass through a crosswalk.

    Tests every frame position (in UTM) against each crosswalk polygon using
    vectorised shapely intersects. Each qualifying track gets a crosswalk_id
    column (integer index into crosswalk_polygons). Pedestrian/cyclist tracks
    with no crosswalk overlap are dropped. Vehicle rows pass through unchanged
    with crosswalk_id = NaN.
    """
    x_off = meta["x_utm_origin"]
    y_off = meta["y_utm_origin"]

    if crosswalk_polygons:
        cw_arr = np.empty(len(crosswalk_polygons), dtype=object)
        for i, p in enumerate(crosswalk_polygons):
            cw_arr[i] = p
        shapely.prepare(cw_arr)

    vru_labels = {"pedestrian", "cyclist"}
    vru_mask   = tracks_df["trajectory_label"].isin(vru_labels)

    track_cw: Dict[int, Optional[int]] = {}

    for track_id, grp in tracks_df[vru_mask].groupby("trackId"):
        utm_x = grp["xCenter"].values + x_off
        utm_y = grp["yCenter"].values + y_off
        pts   = shapely.points(utm_x, utm_y)

        assigned: Optional[int] = None
        for cw_idx, cw_poly in enumerate(crosswalk_polygons):
            if shapely.intersects(cw_poly, pts).any():
                assigned = cw_idx
                break
        track_cw[track_id] = assigned

    vru_with_cw = {tid for tid, cw in track_cw.items() if cw is not None}
    keep_mask   = ~vru_mask | tracks_df["trackId"].isin(vru_with_cw)

    out = tracks_df[keep_mask].copy()
    out["crosswalk_id"] = out["trackId"].map(track_cw)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Step 9 – Cluster for SparseGPR training
# ══════════════════════════════════════════════════════════════════════════════

def _make_cluster_df(group_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a cluster DataFrame from a group of tracks.

    Each track contributes a sequence of rows with:
        track_id  : original trackId
        t         : normalised time within this track, uniformly spaced in [0, 1]
        x, y      : xCenter / yCenter (local frame, metres)
        vx, vy    : xVelocity / yVelocity (m/s)
        heading   : heading (degrees)
    """
    rows: List[pd.DataFrame] = []
    for tid, traj in group_df.groupby("trackId"):
        traj = traj.sort_values("frame")
        n    = len(traj)
        if n < 2:
            continue
        rows.append(pd.DataFrame({
            "track_id": tid,
            "t":        np.linspace(0.0, 1.0, n),
            "x":        traj["xCenter"].values,
            "y":        traj["yCenter"].values,
            "vx":       traj["xVelocity"].values,
            "vy":       traj["yVelocity"].values,
            "heading":  traj["heading"].values,
        }))
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def build_clusters(annotated_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Step 9: partition annotated trajectories into clusters for SparseGPR.

    Vehicle clusters   — key: "{entering_direction}_{maneuver}"  e.g. "N_straight"
    Pedestrian clusters — key: "pedestrian_cw{crosswalk_id}"
    Cyclist clusters   — key: "cyclist_cw{crosswalk_id}"

    Each cluster DataFrame has columns:
        track_id, t ∈ [0,1], x, y, vx, vy, heading

    x and y are in the recording-local coordinate frame (xCenter/yCenter).
    t is normalised time so all trajectories in a cluster are comparable
    regardless of individual speed.

    Only tracks with fully resolved annotations are included:
    vehicles must have non-null entering_direction AND maneuver;
    VRUs must have a non-null crosswalk_id.
    """
    clusters: Dict[str, pd.DataFrame] = {}

    # ── Vehicle clusters ──────────────────────────────────────────────────────
    veh = annotated_df[
        (annotated_df["trajectory_label"] == "vehicle") &
        annotated_df["entering_direction"].notna() &
        annotated_df["maneuver"].notna()
    ]
    for (ed, mv), grp in veh.groupby(["entering_direction", "maneuver"]):
        df = _make_cluster_df(grp)
        if not df.empty:
            clusters[f"{ed}_{mv}"] = df

    # ── Pedestrian clusters ───────────────────────────────────────────────────
    peds = annotated_df[
        (annotated_df["trajectory_label"] == "pedestrian") &
        annotated_df["crosswalk_id"].notna()
    ]
    for cw_id, grp in peds.groupby("crosswalk_id"):
        df = _make_cluster_df(grp)
        if not df.empty:
            clusters[f"pedestrian_cw{int(cw_id)}"] = df

    # ── Cyclist clusters ──────────────────────────────────────────────────────
    cyclists = annotated_df[
        (annotated_df["trajectory_label"] == "cyclist") &
        annotated_df["crosswalk_id"].notna()
    ]
    for cw_id, grp in cyclists.groupby("crosswalk_id"):
        df = _make_cluster_df(grp)
        if not df.empty:
            clusters[f"cyclist_cw{int(cw_id)}"] = df

    return clusters


# ══════════════════════════════════════════════════════════════════════════════
# Public entry point
# ══════════════════════════════════════════════════════════════════════════════

def load_recording(rec_id: int) -> dict:
    """
    Execute the full pipeline (Steps 1–9) for one recording.

    Parameters
    ----------
    rec_id : int   Recording index 0–32.

    Returns
    -------
    meta                — {frame_rate, location_id, x_utm_origin, y_utm_origin}
    junction_polygon    — Shapely geometry (UTM)
    maneuver_table      — {(incomingRoad, linkedRoad): {maneuver, path, heading_change_rad}}
    approach_directions — {road_id: compass_str}
    xodr_offset         — (dx, dy) xodr-local → UTM
    crosswalk_polygons  — [Shapely Polygon, …] (UTM)
    tracks              — pd.DataFrame, all frames, fully annotated
    clusters            — {cluster_key: cluster_df} ready for SparseGPR

    Coordinate note
    ---------------
    Track positions (xCenter, yCenter) are in the recording-local frame.
    Add x_utm_origin / y_utm_origin to reach absolute UTM before comparing
    against junction_polygon, maneuver paths, or crosswalk_polygons.
    """
    meta       = load_recording_meta(rec_id)
    opendrive  = parse_opendrive(meta["location_id"])
    crosswalks = parse_lanelet2(meta["location_id"])

    tracks = load_tracks(rec_id, meta["frame_rate"])           # Steps 3–5
    tracks = assign_vehicle_route(tracks, meta, opendrive)     # Steps 6–7
    tracks = filter_crosswalk_agents(tracks, meta, crosswalks) # Step 8
    clusters = build_clusters(tracks)                          # Step 9

    return {
        "meta":                meta,
        "junction_polygon":    opendrive["junction_polygon"],
        "maneuver_table":      opendrive["maneuver_table"],
        "approach_directions": opendrive["approach_directions"],
        "xodr_offset":         opendrive["xodr_offset"],
        "crosswalk_polygons":  crosswalks,
        "tracks":              tracks,
        "clusters":            clusters,
    }
