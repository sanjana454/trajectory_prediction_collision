#!/usr/bin/env python3
"""
visualize_conflicts.py
Visualize vehicle-VRU conflict events detected by conflict.py.

Outputs (per recording):
  visualization/conflicts/{ID}_overview.png   — junction map with all conflict
      points coloured by risk score and every track drawn lightly
  visualization/conflicts/{ID}_pair_{V}_{A}.png — per-pair detail: observed
      trajectories, GP-predicted trajectories with ±1σ uncertainty ellipses,
      and annotated conflict point

Usage
-----
# fast smoke-test (location 4, held-out recording, 30 inducing pts / 30 epochs):
python visualize_conflicts.py --location 4 --n_inducing 30 --n_epochs 30

# single named recording with full-quality models:
python visualize_conflicts.py --rec 6

# full quality:
python visualize_conflicts.py --location 4
"""

from __future__ import annotations

import argparse
import os
import sys
sys.path.insert(0, "src")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.patches import Ellipse
from shapely.affinity import translate

from loader import load_recording
from sgpr import train_location, _train_test_split
from conflict import ConflictDetector, detect_all_conflicts

OUTPUT_DIR = "visualization/conflicts"
TOP_N_PAIRS = 6   # detail plots per recording


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_local(geom, x_off, y_off):
    """Shift any Shapely geometry from UTM to local track frame."""
    return translate(geom, xoff=-x_off, yoff=-y_off)


def _draw_geom(ax, geom, **kw):
    """Draw a Polygon or MultiPolygon onto ax."""
    from shapely.geometry import MultiPolygon
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    for p in polys:
        xs, ys = p.exterior.xy
        if "fill_color" in kw:
            ax.fill(xs, ys, color=kw["fill_color"], alpha=kw.get("fill_alpha", 0.15), zorder=kw.get("zorder", 1))
        ax.plot(xs, ys, color=kw.get("edge_color", "#555555"),
                lw=kw.get("lw", 1.0), zorder=kw.get("zorder", 1))


# ── Overview plot ─────────────────────────────────────────────────────────────

def plot_overview(rec_id, tracks, conflicts, result):
    meta = result["meta"]
    x_off, y_off = meta["x_utm_origin"], meta["y_utm_origin"]

    junc = _to_local(result["junction_polygon"], x_off, y_off)
    cws  = [_to_local(c, x_off, y_off) for c in result["crosswalk_polygons"]]

    fig, ax = plt.subplots(figsize=(13, 10), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F2F2F2")
    ax.grid(True, linestyle="--", linewidth=0.3, color="#CCCCCC", zorder=0)

    # Junction polygon
    _draw_geom(ax, junc, fill_color="#AAAAAA", fill_alpha=0.18,
               edge_color="#666666", lw=1.4, zorder=1)

    # Crosswalk polygons
    for cw in cws:
        _draw_geom(ax, cw, fill_color="#FFD700", fill_alpha=0.35,
                   edge_color="#B8860B", lw=0.8, zorder=2)

    # All agent tracks (faint)
    TRACK_COLORS = {"vehicle": "#4A90D9", "pedestrian": "#E53935",
                    "cyclist": "#43A047", "misc": "#AAAAAA"}
    for tid, grp in tracks.groupby("trackId"):
        lbl   = grp["trajectory_label"].iloc[0]
        color = TRACK_COLORS.get(lbl, "#AAAAAA")
        is_vru = lbl in ("pedestrian", "cyclist")
        ax.plot(grp["xCenter"], grp["yCenter"],
                color=color, lw=1.4 if is_vru else 0.7,
                alpha=0.35 if is_vru else 0.20, zorder=3)

    # Conflict points coloured by risk score
    if not conflicts.empty:
        norm = Normalize(vmin=0, vmax=max(conflicts["risk_score"].max(), 1e-3))
        sc   = ax.scatter(
            conflicts["conflict_x"], conflicts["conflict_y"],
            c=conflicts["risk_score"], cmap="YlOrRd", norm=norm,
            s=14, alpha=0.75, zorder=5, linewidths=0,
        )
        cbar = plt.colorbar(sc, ax=ax, fraction=0.028, pad=0.015)
        cbar.set_label("Risk score", fontsize=9)
        cbar.ax.tick_params(labelsize=8)

    # Legend
    handles = [
        mpatches.Patch(color="#4A90D9", alpha=0.7, label="Vehicle"),
        mpatches.Patch(color="#E53935", alpha=0.7, label="Pedestrian"),
        mpatches.Patch(color="#43A047", alpha=0.7, label="Cyclist"),
        mpatches.Patch(color="#FFD700", alpha=0.6, label="Crosswalk"),
        mpatches.Patch(color="#AAAAAA", alpha=0.5, label="Junction"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9,
              title="Legend", title_fontsize=8)

    n_ev   = len(conflicts)
    n_pair = conflicts.groupby(["vehicle_id", "agent_id"]).ngroups if n_ev > 0 else 0
    max_r  = conflicts["risk_score"].max() if n_ev > 0 else 0.0
    hi     = (conflicts["risk_score"] > 0.1).sum() if n_ev > 0 else 0
    ax.set_title(
        f"Recording {rec_id:02d}  ·  Conflict overview\n"
        f"{n_ev:,} events  ·  {n_pair} unique pairs  ·  "
        f"max risk {max_r:.3f}  ·  {hi:,} high-risk (> 0.1)",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax.set_xlabel("X (m)", fontsize=9)
    ax.set_ylabel("Y (m)", fontsize=9)
    ax.tick_params(labelsize=8)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f"{rec_id:02d}_overview.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    saved → {out}")


# ── Per-pair detail plot ──────────────────────────────────────────────────────

def plot_pair(rec_id, veh_id, agt_id, tracks, conflicts, models, result):
    meta  = result["meta"]
    x_off, y_off = meta["x_utm_origin"], meta["y_utm_origin"]

    junc = _to_local(result["junction_polygon"], x_off, y_off)
    cws  = [_to_local(c, x_off, y_off) for c in result["crosswalk_polygons"]]

    pair_ev = conflicts[
        (conflicts["vehicle_id"] == veh_id) & (conflicts["agent_id"] == agt_id)
    ].sort_values("risk_score", ascending=False)

    if pair_ev.empty:
        return

    best       = pair_ev.iloc[0]
    peak_frame = int(best["frame"])

    veh_track = tracks[tracks["trackId"] == veh_id].sort_values("frame")
    agt_track = tracks[tracks["trackId"] == agt_id].sort_values("frame")
    agt_label = agt_track["trajectory_label"].iloc[0] if not agt_track.empty else "pedestrian"
    agt_color = "#43A047" if agt_label == "cyclist" else "#E53935"

    # Predicted trajectories at the peak conflict frame
    detector = ConflictDetector(
        models, meta,
        result["junction_polygon"],
        result["crosswalk_polygons"],
    )
    pred_veh = detector._predict_agent(veh_id, tracks, peak_frame, n_predict_frames=50)
    pred_agt = detector._predict_agent(agt_id, tracks, peak_frame, n_predict_frames=50)

    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F4F4F4")
    ax.grid(True, linestyle="--", linewidth=0.3, color="#CCCCCC", zorder=0)

    # Junction + crosswalks
    _draw_geom(ax, junc, fill_color="#BBBBBB", fill_alpha=0.15,
               edge_color="#666666", lw=1.2, zorder=1)
    for cw in cws:
        _draw_geom(ax, cw, fill_color="#FFD700", fill_alpha=0.28,
                   edge_color="#B8860B", lw=0.7, zorder=2)

    # Full observed tracks (faint)
    ax.plot(veh_track["xCenter"], veh_track["yCenter"],
            color="#2196F3", lw=1.0, alpha=0.30, zorder=3)
    ax.plot(agt_track["xCenter"], agt_track["yCenter"],
            color=agt_color, lw=1.0, alpha=0.30, zorder=3)

    # Observed track up to peak frame (solid, prominent)
    veh_past = veh_track[veh_track["frame"] <= peak_frame]
    agt_past = agt_track[agt_track["frame"] <= peak_frame]

    ax.plot(veh_past["xCenter"], veh_past["yCenter"],
            color="#1565C0", lw=2.2, alpha=0.85, zorder=4,
            label="Vehicle (observed)")
    ax.plot(agt_past["xCenter"], agt_past["yCenter"],
            color=agt_color, lw=2.2, alpha=0.85, zorder=4,
            label=f"{agt_label.capitalize()} (observed)")

    # Start markers
    ax.scatter(veh_track["xCenter"].iloc[0], veh_track["yCenter"].iloc[0],
               color="#1565C0", s=60, marker="o", zorder=6, alpha=0.7)
    ax.scatter(agt_track["xCenter"].iloc[0], agt_track["yCenter"].iloc[0],
               color=agt_color, s=60, marker="o", zorder=6, alpha=0.7)

    # Current positions at peak frame
    if not veh_past.empty:
        ax.scatter(veh_past["xCenter"].iloc[-1], veh_past["yCenter"].iloc[-1],
                   color="#1565C0", s=120, marker="s", zorder=7,
                   edgecolors="white", linewidths=1.2,
                   label=f"Vehicle @ frame {peak_frame}")
    if not agt_past.empty:
        ax.scatter(agt_past["xCenter"].iloc[-1], agt_past["yCenter"].iloc[-1],
                   color=agt_color, s=120, marker="^", zorder=7,
                   edgecolors="white", linewidths=1.2,
                   label=f"{agt_label.capitalize()} @ frame {peak_frame}")

    # Predicted mean trajectories (dashed)
    if pred_veh is not None:
        ax.plot(pred_veh["mean_x"], pred_veh["mean_y"],
                color="#1565C0", lw=2.0, ls="--", alpha=0.9, zorder=5,
                label="Vehicle (predicted)")
        # ±1σ ellipses every 5 steps
        for i in range(0, len(pred_veh["mean_x"]), 5):
            e = Ellipse(
                (pred_veh["mean_x"][i], pred_veh["mean_y"][i]),
                width=2 * float(pred_veh["std_x"][i]),
                height=2 * float(pred_veh["std_y"][i]),
                alpha=0.08, color="#1565C0", zorder=4,
            )
            ax.add_patch(e)

    if pred_agt is not None:
        ax.plot(pred_agt["mean_x"], pred_agt["mean_y"],
                color=agt_color, lw=2.0, ls="--", alpha=0.9, zorder=5,
                label=f"{agt_label.capitalize()} (predicted)")
        for i in range(0, len(pred_agt["mean_x"]), 5):
            e = Ellipse(
                (pred_agt["mean_x"][i], pred_agt["mean_y"][i]),
                width=2 * float(pred_agt["std_x"][i]),
                height=2 * float(pred_agt["std_y"][i]),
                alpha=0.08, color=agt_color, zorder=4,
            )
            ax.add_patch(e)

    # Conflict point star
    ax.scatter(
        best["conflict_x"], best["conflict_y"],
        color="#FF6F00", s=300, marker="*", zorder=8,
        edgecolors="black", linewidths=0.8,
        label=f"Conflict point  (sep = {best['min_sep']:.2f} m)",
    )
    # Ring showing D_COLLISION radius
    circle = plt.Circle(
        (best["conflict_x"], best["conflict_y"]),
        radius=2.0,
        color="#FF6F00", fill=False, linestyle=":", linewidth=1.2,
        alpha=0.7, zorder=7,
    )
    ax.add_patch(circle)

    # Risk timeline (all frames for this pair)
    sc = ax.scatter(
        pair_ev["conflict_x"], pair_ev["conflict_y"],
        c=pair_ev["risk_score"], cmap="YlOrRd", vmin=0, vmax=1,
        s=18, alpha=0.5, zorder=6, linewidths=0,
    )
    cbar = plt.colorbar(sc, ax=ax, fraction=0.025, pad=0.012)
    cbar.set_label("Risk score (per frame)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ttc_str = f"{best['ttc']:.2f} s" if not np.isinf(best["ttc"]) else "∞"
    pet_str = f"{best['pet']:.2f} s"
    ax.set_title(
        f"Recording {rec_id:02d}  ·  Vehicle {veh_id} ↔ {agt_label.capitalize()} {agt_id}\n"
        f"Peak risk {best['risk_score']:.3f}  ·  TTC {ttc_str}  ·  PET {pet_str}  "
        f"·  P(collision) {best['conflict_prob']:.2f}  ·  peak frame {peak_frame}",
        fontsize=10, fontweight="bold", pad=10,
    )
    ax.set_xlabel("X (m)", fontsize=9)
    ax.set_ylabel("Y (m)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9,
              title="Legend", title_fontsize=8)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f"{rec_id:02d}_pair_{veh_id}_{agt_id}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    saved → {out}")


# ── Per-recording driver ──────────────────────────────────────────────────────

def visualize_recording(rec_id, models):
    print(f"  Recording {rec_id:02d}")
    result    = load_recording(rec_id)
    meta      = result["meta"]
    tracks    = result["tracks"]

    conflicts = detect_all_conflicts(
        tracks, models, meta,
        result["junction_polygon"],
        result["crosswalk_polygons"],
        n_predict_frames=50,
        min_risk=0.0,
    )

    n_ev   = len(conflicts)
    n_pair = conflicts.groupby(["vehicle_id", "agent_id"]).ngroups if n_ev > 0 else 0
    print(f"    {n_ev:,} conflict events across {n_pair} unique pairs")

    plot_overview(rec_id, tracks, conflicts, result)

    if conflicts.empty:
        print("    no conflicts — skipping pair plots")
        return

    top_pairs = (
        conflicts.groupby(["vehicle_id", "agent_id"])["risk_score"]
        .max()
        .sort_values(ascending=False)
        .head(TOP_N_PAIRS)
        .index.tolist()
    )
    print(f"    generating detail plots for top {len(top_pairs)} pairs …")
    for veh_id, agt_id in top_pairs:
        plot_pair(rec_id, veh_id, agt_id, tracks, conflicts, models, result)


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Visualize vehicle-VRU conflicts for one location/recording."
    )
    parser.add_argument("--location",    type=int,   default=4,
                        help="Location ID (1–4, default 4)")
    parser.add_argument("--rec",         type=int,   default=None,
                        help="Single recording ID to visualize (default: all test recs)")
    parser.add_argument("--n_inducing",  type=int,   default=100)
    parser.add_argument("--n_epochs",    type=int,   default=200)
    parser.add_argument("--lr",          type=float, default=0.01)
    parser.add_argument("--top_n",       type=int,   default=6,
                        help="Max detail plots per recording (default 6)")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    global TOP_N_PAIRS
    TOP_N_PAIRS = args.top_n

    loc = args.location
    _, test_recs = _train_test_split(loc, test_fraction=0.2)
    rec_ids = [args.rec] if args.rec is not None else test_recs

    print(f"Training SVGP models for location {loc} "
          f"({args.n_inducing} inducing pts, {args.n_epochs} epochs) …")
    models = train_location(
        loc,
        n_inducing=args.n_inducing,
        n_epochs=args.n_epochs,
        lr=args.lr,
    )
    print(f"Trained {len(models)} cluster models.\n")

    print(f"Visualizing recordings: {rec_ids}")
    for rec_id in rec_ids:
        visualize_recording(rec_id, models)

    print(f"\nDone. PNGs saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
