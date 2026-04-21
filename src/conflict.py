"""
src/conflict.py
Runtime conflict detection — Step 3.

At each frame of an active recording, ConflictDetector:
  1. Identifies vehicle-pedestrian pairs whose current positions both lie
     inside the junction polygon.
  2. Predicts each agent's future trajectory using its cluster's ClusterGP.
  3. Finds the conflict point (time and location of minimum predicted separation).
  4. Computes PET (Post-Encroachment Time) and TTC (Time To Collision).
  5. Outputs a risk score that combines TTC, PET, and GP uncertainty.

Coordinate note
---------------
All spatial comparisons use UTM (metres).  Track positions must be converted:
    utm_x = xCenter + x_utm_origin
    utm_y = yCenter + y_utm_origin
GP prediction uses the local frame (xCenter / yCenter) because models were
trained on those values.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shapely
from scipy.stats import norm
from shapely.geometry import Point, Polygon

from sgpr import ClusterGP

# ── Conflict thresholds ───────────────────────────────────────────────────────
D_COLLISION  = 2.0    # metres: separation below this → collision
TTC_CRITICAL = 3.0    # seconds: TTC below this → high risk
PET_CRITICAL = 5.0    # seconds: PET below this → high risk
W_TTC        = 0.6    # weight of TTC component in composite risk score
W_PET        = 0.4    # weight of PET component


# ══════════════════════════════════════════════════════════════════════════════
# Output dataclass
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ConflictResult:
    """All conflict metrics for one vehicle-pedestrian pair at one frame."""
    frame:         int
    vehicle_id:    int
    agent_id:      int          # pedestrian or cyclist trackId
    ttc:           float        # seconds; np.inf if no conflict predicted
    pet:           float        # seconds; np.inf if no conflict predicted
    conflict_prob: float        # P(min separation < D_COLLISION) in [0, 1]
    risk_score:    float        # composite risk in [0, 1]
    conflict_x:    float        # local-frame x of predicted conflict point
    conflict_y:    float        # local-frame y of predicted conflict point
    min_sep:       float        # metres: minimum predicted separation


# ══════════════════════════════════════════════════════════════════════════════
# ConflictDetector
# ══════════════════════════════════════════════════════════════════════════════

class ConflictDetector:
    """
    Parameters
    ----------
    models          : {cluster_key: ClusterGP} — pre-trained per-cluster GPs
    meta            : recording metadata dict (from load_recording_meta)
    junction_polygon: Shapely geometry in UTM
    crosswalk_polygons : list of Shapely Polygons in UTM
    """

    def __init__(
        self,
        models:             Dict[str, ClusterGP],
        meta:               dict,
        junction_polygon:   Polygon,
        crosswalk_polygons: List[Polygon],
    ):
        self.models             = models
        self.x_off              = meta["x_utm_origin"]
        self.y_off              = meta["y_utm_origin"]
        self.frame_rate         = meta["frame_rate"]
        self.junction_polygon   = junction_polygon
        self.crosswalk_polygons = crosswalk_polygons

        # Prepare junction polygon for fast vectorised containment
        shapely.prepare(self.junction_polygon)

    # ── Public entry point ────────────────────────────────────────────────────

    def process_frame(
        self,
        tracks_df:        pd.DataFrame,
        current_frame:    int,
        n_predict_frames: int = 50,
    ) -> List[ConflictResult]:
        """
        Detect conflicts for all vehicle-pedestrian/cyclist pairs at a given frame.

        Parameters
        ----------
        tracks_df        : fully annotated DataFrame from load_recording()
        current_frame    : frame number to evaluate
        n_predict_frames : frames to predict ahead (default 50 = 2 s at 25 fps)

        Returns
        -------
        List of ConflictResult, one per pair. Empty if no pairs in junction.
        """
        present = tracks_df[tracks_df["frame"] == current_frame]
        if present.empty:
            return []

        # Convert positions to UTM and find who is inside the junction
        utm_x = present["xCenter"].values + self.x_off
        utm_y = present["yCenter"].values + self.y_off
        pts   = shapely.points(utm_x, utm_y)
        in_junc = shapely.contains(self.junction_polygon, pts)

        inside = present[in_junc].copy()
        if inside.empty:
            return []

        vehicles = inside[inside["trajectory_label"] == "vehicle"]
        agents   = inside[inside["trajectory_label"].isin(["pedestrian", "cyclist"])]

        if vehicles.empty or agents.empty:
            return []

        results: List[ConflictResult] = []
        for veh_row in vehicles.itertuples(index=False):
            traj_veh = self._predict_agent(
                veh_row.trackId, tracks_df, current_frame, n_predict_frames
            )
            if traj_veh is None:
                continue

            for agt_row in agents.itertuples(index=False):
                traj_agt = self._predict_agent(
                    agt_row.trackId, tracks_df, current_frame, n_predict_frames
                )
                if traj_agt is None:
                    continue

                result = self._compute_conflict(
                    current_frame, veh_row.trackId, agt_row.trackId,
                    traj_veh, traj_agt
                )
                results.append(result)

        return results

    # ── Trajectory prediction ─────────────────────────────────────────────────

    def _predict_agent(
        self,
        track_id:         int,
        tracks_df:        pd.DataFrame,
        current_frame:    int,
        n_predict_frames: int,
    ) -> Optional[dict]:
        """
        Predict future positions for one agent starting from current_frame.

        Returns a dict with keys: times_s, mean_x, std_x, mean_y, std_y
        (all np.ndarray length n_predict_frames), or None if prediction fails.

        times_s : prediction times in seconds relative to current_frame.
        mean_x, mean_y : predicted xCenter / yCenter in local frame.
        std_x, std_y   : predictive standard deviations.
        """
        track = tracks_df[tracks_df["trackId"] == track_id].sort_values("frame")
        if track.empty:
            return None

        key = self._cluster_key(track_id, tracks_df)
        gp  = self.models.get(key)

        # Entry state from the first observed frame of this track
        first = track.iloc[0]
        x0, y0   = float(first["xCenter"]), float(first["yCenter"])
        vx0, vy0 = float(first["xVelocity"]), float(first["yVelocity"])

        # Current frame index within this track
        frames_so_far = len(track[track["frame"] <= current_frame])
        dt = 1.0 / self.frame_rate

        if gp is not None and gp.typical_n_frames > 0:
            # Normalised time for current and future frames
            t_now     = frames_so_far / gp.typical_n_frames
            t_future  = np.array([
                min(1.0, t_now + (i + 1) / gp.typical_n_frames)
                for i in range(n_predict_frames)
            ])
            mx, sx, my, sy = gp.predict(t_future, x0, y0, vx0, vy0)
        else:
            # Linear constant-velocity fallback
            current_row = track[track["frame"] <= current_frame].iloc[-1]
            xc  = float(current_row["xCenter"])
            yc  = float(current_row["yCenter"])
            vxc = float(current_row["xVelocity"])
            vyc = float(current_row["yVelocity"])
            t_steps = np.arange(1, n_predict_frames + 1) * dt
            mx  = xc + vxc * t_steps
            my  = yc + vyc * t_steps
            sx  = np.full(n_predict_frames, 1.0)
            sy  = np.full(n_predict_frames, 1.0)

        times_s = np.arange(1, n_predict_frames + 1) * dt
        return {"times_s": times_s, "mean_x": mx, "std_x": sx, "mean_y": my, "std_y": sy}

    # ── Cluster key look-up ───────────────────────────────────────────────────

    def _cluster_key(self, track_id: int, tracks_df: pd.DataFrame) -> Optional[str]:
        """Derive the cluster key for track_id from its annotated columns."""
        row = tracks_df[tracks_df["trackId"] == track_id]
        if row.empty:
            return None
        row = row.iloc[0]
        label = row.get("trajectory_label")
        if label == "vehicle":
            ed = row.get("entering_direction")
            mv = row.get("maneuver")
            if pd.notna(ed) and pd.notna(mv):
                return f"{ed}_{mv}"
        elif label in ("pedestrian", "cyclist"):
            cw = row.get("crosswalk_id")
            if pd.notna(cw):
                return f"{label}_cw{int(cw)}"
        return None

    # ── Conflict metrics ──────────────────────────────────────────────────────

    def _compute_conflict(
        self,
        frame:      int,
        vehicle_id: int,
        agent_id:   int,
        traj_v:     dict,
        traj_a:     dict,
    ) -> ConflictResult:
        """
        Compute TTC, PET, conflict probability, and risk score for one pair.

        TTC  — time until predicted separation drops below D_COLLISION.
        PET  — gap between the first agent leaving the conflict zone and the
               second entering it; negative PET means simultaneous occupancy
               (most severe).
        """
        mv_x, sv_x = traj_v["mean_x"], traj_v["std_x"]
        mv_y, sv_y = traj_v["mean_y"], traj_v["std_y"]
        ma_x, sa_x = traj_a["mean_x"], traj_a["std_x"]
        ma_y, sa_y = traj_a["mean_y"], traj_a["std_y"]
        times = traj_v["times_s"]  # both agents share the same time grid

        # ── Separation and uncertainty ────────────────────────────────────────
        dx   = mv_x - ma_x
        dy   = mv_y - ma_y
        sep  = np.sqrt(dx ** 2 + dy ** 2)  # mean separation at each step

        # Upper-bound std on separation: propagate x and y independently
        sep_std = np.sqrt(sv_x ** 2 + sa_x ** 2 + sv_y ** 2 + sa_y ** 2)
        sep_std = np.maximum(sep_std, 1e-6)

        # Conflict probability: P(sep < D_COLLISION) under Gaussian approximation
        # sep ~ N(sep_mean, sep_std²) at each timestep
        conflict_prob_per_step = norm.cdf(D_COLLISION, loc=sep, scale=sep_std)
        # Overall: max over time (any-step conflict)
        conflict_prob = float(conflict_prob_per_step.max())

        # Conflict point: time-step with minimum mean separation
        idx_min = int(np.argmin(sep))
        min_sep = float(sep[idx_min])
        cx      = float((mv_x[idx_min] + ma_x[idx_min]) / 2)
        cy      = float((mv_y[idx_min] + ma_y[idx_min]) / 2)

        # ── TTC ───────────────────────────────────────────────────────────────
        below = np.where(sep < D_COLLISION)[0]
        ttc   = float(times[below[0]]) if len(below) > 0 else np.inf

        # ── PET ───────────────────────────────────────────────────────────────
        # Conflict zone: radius D_COLLISION around the conflict midpoint (cx, cy)
        # Measure each agent's distance to the conflict point independently
        v_in_zone = np.sqrt((mv_x - cx) ** 2 + (mv_y - cy) ** 2) < D_COLLISION
        a_in_zone = np.sqrt((ma_x - cx) ** 2 + (ma_y - cy) ** 2) < D_COLLISION

        # t_v_exit: time of last step the vehicle is inside the zone
        v_in_idx = np.where(v_in_zone)[0]
        t_v_exit  = float(times[v_in_idx[-1]]) if len(v_in_idx) > 0 else np.inf

        # t_a_enter: time of first step the agent enters the zone
        a_in_idx = np.where(a_in_zone)[0]
        t_a_enter = float(times[a_in_idx[0]])  if len(a_in_idx) > 0 else np.inf

        pet = float(t_a_enter - t_v_exit)    # positive = gap, negative = overlap

        # ── Risk score ────────────────────────────────────────────────────────
        risk = self._risk_score(ttc, pet, conflict_prob)

        return ConflictResult(
            frame=frame,
            vehicle_id=vehicle_id,
            agent_id=agent_id,
            ttc=ttc,
            pet=pet,
            conflict_prob=conflict_prob,
            risk_score=risk,
            conflict_x=cx,
            conflict_y=cy,
            min_sep=min_sep,
        )

    @staticmethod
    def _risk_score(ttc: float, pet: float, conflict_prob: float) -> float:
        """
        Composite risk in [0, 1].

        risk_TTC = (1 − TTC / TTC_CRITICAL)²  clamped to [0, 1]
        risk_PET = (1 − PET / PET_CRITICAL)²  clamped to [0, 1]
        risk     = conflict_prob × (W_TTC × risk_TTC + W_PET × risk_PET)

        Interpreting:
          risk = 1  → certain near-term collision
          risk = 0  → no conflict in prediction horizon
        """
        def _component(val: float, critical: float) -> float:
            if np.isinf(val) or val >= critical:
                return 0.0
            return max(0.0, (1.0 - val / critical)) ** 2

        r_ttc = _component(ttc, TTC_CRITICAL)
        r_pet = _component(pet, PET_CRITICAL) if not np.isinf(pet) else 0.0
        return float(conflict_prob * (W_TTC * r_ttc + W_PET * r_pet))


# ══════════════════════════════════════════════════════════════════════════════
# Convenience: run over every frame of a recording
# ══════════════════════════════════════════════════════════════════════════════

def detect_all_conflicts(
    tracks_df:          pd.DataFrame,
    models:             Dict[str, ClusterGP],
    meta:               dict,
    junction_polygon,
    crosswalk_polygons: list,
    n_predict_frames:   int = 50,
    min_risk:           float = 0.0,
) -> pd.DataFrame:
    """
    Run ConflictDetector across every unique frame in tracks_df.

    Parameters
    ----------
    min_risk : only return results with risk_score >= this value

    Returns
    -------
    DataFrame with all ConflictResult fields plus a 'location_risk' summary column.
    """
    detector = ConflictDetector(models, meta, junction_polygon, crosswalk_polygons)

    all_results = []
    for frame in sorted(tracks_df["frame"].unique()):
        for r in detector.process_frame(tracks_df, frame, n_predict_frames):
            if r.risk_score >= min_risk:
                all_results.append(r.__dict__)

    if not all_results:
        return pd.DataFrame(columns=list(ConflictResult.__dataclass_fields__.keys()))

    df = pd.DataFrame(all_results)
    return df.sort_values("risk_score", ascending=False).reset_index(drop=True)
