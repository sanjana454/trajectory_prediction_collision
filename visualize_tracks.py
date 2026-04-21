#!/usr/bin/env python3
"""Visualize all inD dataset track trajectories per recording, saved as PNG."""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

DATA_DIR = "data"
OUTPUT_DIR = "visualization/tracks"
os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = {
    "car":        "#4A90D9",  # blue
    "truck_bus":  "#1B2A6B",  # dark navy
    "pedestrian": "#E53935",  # red
    "bicycle":    "#43A047",  # green
}
UNKNOWN_COLOR = "#9E9E9E"

N_RECORDINGS = 33


def get_recording_ids():
    ids = []
    for i in range(N_RECORDINGS):
        prefix = f"{i:02d}"
        if all(
            os.path.exists(os.path.join(DATA_DIR, f"{prefix}_{f}"))
            for f in ("tracks.csv", "tracksMeta.csv", "recordingMeta.csv")
        ):
            ids.append(i)
    return ids


def plot_recording(rec_id: int) -> None:
    prefix = f"{rec_id:02d}"
    tracks   = pd.read_csv(os.path.join(DATA_DIR, f"{prefix}_tracks.csv"))
    tmeta    = pd.read_csv(os.path.join(DATA_DIR, f"{prefix}_tracksMeta.csv"))
    rmeta    = pd.read_csv(os.path.join(DATA_DIR, f"{prefix}_recordingMeta.csv"))

    class_map = tmeta.set_index("trackId")["class"].to_dict()
    class_counts = tmeta["class"].value_counts().to_dict()

    x_min, x_max = tracks["xCenter"].min(), tracks["xCenter"].max()
    y_min, y_max = tracks["yCenter"].min(), tracks["yCenter"].max()
    pad_x = (x_max - x_min) * 0.04
    pad_y = (y_max - y_min) * 0.04

    x_lo, x_hi = x_min - pad_x, x_max + pad_x
    y_lo, y_hi = y_min - pad_y, y_max + pad_y

    fig_w, fig_h = 14, 10
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F7F7F7")
    ax.grid(True, linestyle="--", linewidth=0.4, color="#CCCCCC", zorder=0)

    for track_id, group in tracks.groupby("trackId"):
        cls = class_map.get(track_id, "")
        color = COLORS.get(cls, UNKNOWN_COLOR)
        is_vru = cls in ("pedestrian", "bicycle")

        xs = group["xCenter"].values
        ys = group["yCenter"].values

        ax.plot(
            xs, ys,
            color=color,
            linewidth=1.8 if is_vru else 0.9,
            alpha=0.85 if is_vru else 0.55,
            zorder=2 if is_vru else 1,
            solid_capstyle="round",
        )
        # mark trajectory start
        ax.scatter(xs[0], ys[0], color=color, s=12 if is_vru else 6,
                   zorder=3, alpha=0.9, linewidths=0)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("X  (m)", fontsize=10)
    ax.set_ylabel("Y  (m)", fontsize=10)
    ax.tick_params(labelsize=8)

    location_id = rmeta["locationId"].iloc[0]
    frame_rate  = rmeta["frameRate"].iloc[0]
    duration    = rmeta["duration"].iloc[0]
    n_veh = class_counts.get("car", 0) + class_counts.get("truck_bus", 0)
    n_vru = class_counts.get("pedestrian", 0) + class_counts.get("bicycle", 0)

    ax.set_title(
        f"Recording {rec_id:02d}  ·  Location {location_id}  ·  "
        f"{duration:.0f} s @ {frame_rate:.0f} fps  ·  "
        f"{n_veh} vehicles  ·  {n_vru} VRUs",
        fontsize=11, fontweight="bold", pad=10,
    )

    legend_items = [
        mpatches.Patch(color=COLORS["car"],
                       label=f"Car  ({class_counts.get('car', 0)})"),
        mpatches.Patch(color=COLORS["truck_bus"],
                       label=f"Truck / Bus  ({class_counts.get('truck_bus', 0)})"),
        mpatches.Patch(color=COLORS["pedestrian"],
                       label=f"Pedestrian  ({class_counts.get('pedestrian', 0)})"),
        mpatches.Patch(color=COLORS["bicycle"],
                       label=f"Bicycle  ({class_counts.get('bicycle', 0)})"),
    ]
    ax.legend(
        handles=legend_items,
        loc="upper right",
        fontsize=9,
        framealpha=0.88,
        edgecolor="#cccccc",
        title="Agent class",
        title_fontsize=9,
    )

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, f"{prefix}_tracks.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [{rec_id:02d}] saved → {out_path}")


def main():
    recording_ids = get_recording_ids()
    print(f"Found {len(recording_ids)} recordings. Saving to {OUTPUT_DIR}/\n")
    for rec_id in recording_ids:
        plot_recording(rec_id)
    print(f"\nDone. {len(recording_ids)} PNGs written to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
