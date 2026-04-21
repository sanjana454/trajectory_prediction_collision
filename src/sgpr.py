"""
src/sgpr.py
Sparse Gaussian Process Regression — training (Step 1) and evaluation (Step 2).

One ClusterGP is trained per cluster key produced by loader.build_clusters().

Input features  : (t, x0, y0, vx0, vy0)
                   t  = normalised time within the track [0, 1]
                   x0, y0, vx0, vy0 = observed state at the track's first frame
Output          : separate SVGP models for xCenter and yCenter

Training uses SVGP (Stochastic Variational GP) with an ARD-RBF kernel.
Evaluation reports ADE, FDE, and NLL on held-out recordings from the same location.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import gpytorch

from loader import load_recording

# ── Per-location recording indices (from dataset) ─────────────────────────────
_LOCATION_RECORDINGS: Dict[int, List[int]] = {
    1: list(range(7, 18)),
    2: list(range(18, 30)),
    3: list(range(30, 33)),
    4: list(range(0, 7)),
}

# ── Hyperparameters ───────────────────────────────────────────────────────────
MIN_CLUSTER_TRACKS = 3     # skip cluster if fewer training tracks than this
N_INDUCING         = 100   # sparse GP inducing points
N_EPOCHS           = 200   # training epochs per GP
BATCH_SIZE         = 256   # mini-batch size
LR                 = 0.01  # Adam learning rate


# ══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════════════════

class _Scaler:
    """Zero-mean, unit-variance scaler that handles 1-D and N-D arrays."""

    def fit(self, X: np.ndarray) -> "_Scaler":
        self.mean_  = X.mean(axis=0)
        self.scale_ = X.std(axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return X * self.scale_ + self.mean_


class _SVGPModel(gpytorch.models.ApproximateGP):
    """Single-output SVGP with ARD-RBF kernel."""

    def __init__(self, inducing_points: torch.Tensor):
        vd = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        vs = gpytorch.variational.VariationalStrategy(
            self, inducing_points, vd, learn_inducing_locations=True
        )
        super().__init__(vs)
        n_feat = inducing_points.size(1)
        self.mean_module  = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(ard_num_dims=n_feat)
        )

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x)
        )


def _train_svgp(
    model: _SVGPModel,
    lik: gpytorch.likelihoods.GaussianLikelihood,
    X_t: torch.Tensor,
    y_t: torch.Tensor,
    n_epochs: int,
    lr: float,
) -> Tuple[_SVGPModel, gpytorch.likelihoods.GaussianLikelihood]:
    """Mini-batch ELBO training loop for one SVGP model."""
    model.train(); lik.train()
    opt = torch.optim.Adam(list(model.parameters()) + list(lik.parameters()), lr=lr)
    mll = gpytorch.mlls.VariationalELBO(lik, model, num_data=len(y_t))
    n   = len(y_t)
    bs  = min(BATCH_SIZE, n)

    for _ in range(n_epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = -mll(model(X_t[idx]), y_t[idx])
            loss.backward()
            opt.step()

    model.eval(); lik.eval()
    return model, lik


def _build_training_data(
    cluster_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Flatten cluster trajectories into GP training arrays.

    Each frame of each trajectory contributes one row:
        X  (n, 5) = [t, x0, y0, vx0, vy0]   entry state + normalised time
        yx (n,)   = xCenter at time t
        yy (n,)   = yCenter at time t
    """
    X_rows, yx_rows, yy_rows = [], [], []
    for _, traj in cluster_df.groupby("track_id"):
        traj = traj.sort_values("t")
        x0, y0   = traj["x"].iloc[0],  traj["y"].iloc[0]
        vx0, vy0 = traj["vx"].iloc[0], traj["vy"].iloc[0]
        for row in traj.itertuples(index=False):
            X_rows.append([row.t, x0, y0, vx0, vy0])
            yx_rows.append(row.x)
            yy_rows.append(row.y)
    return np.array(X_rows), np.array(yx_rows), np.array(yy_rows)


# ══════════════════════════════════════════════════════════════════════════════
# ClusterGP — one trained model per cluster key
# ══════════════════════════════════════════════════════════════════════════════

class ClusterGP:
    """
    Pair of SVGP models (for x and y) trained on one trajectory cluster.

    fit()     – build feature matrix and train both GPs
    predict() – return (mean_x, std_x, mean_y, std_y) at query times
    save()    – persist to a directory
    load()    – restore from a directory
    """

    def __init__(
        self,
        cluster_key: str,
        n_inducing: int  = N_INDUCING,
        n_epochs:   int  = N_EPOCHS,
        lr:         float= LR,
    ):
        self.cluster_key      = cluster_key
        self.n_inducing       = n_inducing
        self.n_epochs         = n_epochs
        self.lr               = lr
        self.n_tracks: int    = 0
        self.typical_n_frames: int = 50  # updated in fit(); used for runtime t-normalisation
        self.scaler_X: Optional[_Scaler] = None
        self.scaler_x: Optional[_Scaler] = None   # output scaler for xCenter
        self.scaler_y: Optional[_Scaler] = None   # output scaler for yCenter
        self.model_x:  Optional[_SVGPModel]                          = None
        self.model_y:  Optional[_SVGPModel]                          = None
        self.lik_x:    Optional[gpytorch.likelihoods.GaussianLikelihood] = None
        self.lik_y:    Optional[gpytorch.likelihoods.GaussianLikelihood] = None

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, cluster_df: pd.DataFrame) -> "ClusterGP":
        self.n_tracks = cluster_df["track_id"].nunique()
        if self.n_tracks < MIN_CLUSTER_TRACKS:
            raise ValueError(
                f"Cluster '{self.cluster_key}' has only {self.n_tracks} tracks "
                f"(need ≥ {MIN_CLUSTER_TRACKS})"
            )

        self.typical_n_frames = int(
            cluster_df.groupby("track_id").size().median()
        )

        X, yx, yy = _build_training_data(cluster_df)

        self.scaler_X = _Scaler().fit(X)
        self.scaler_x = _Scaler().fit(yx)
        self.scaler_y = _Scaler().fit(yy)

        X_n  = self.scaler_X.transform(X).astype(np.float32)
        yx_n = self.scaler_x.transform(yx).astype(np.float32)
        yy_n = self.scaler_y.transform(yy).astype(np.float32)

        X_t  = torch.from_numpy(X_n)
        yx_t = torch.from_numpy(yx_n)
        yy_t = torch.from_numpy(yy_n)

        # Inducing points: random subset of training inputs
        M   = min(self.n_inducing, len(X_n))
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X_n), M, replace=False)
        ip  = X_t[idx].clone()

        self.lik_x  = gpytorch.likelihoods.GaussianLikelihood()
        self.model_x = _SVGPModel(ip.clone())
        self.model_x, self.lik_x = _train_svgp(
            self.model_x, self.lik_x, X_t, yx_t, self.n_epochs, self.lr
        )

        self.lik_y  = gpytorch.likelihoods.GaussianLikelihood()
        self.model_y = _SVGPModel(ip.clone())
        self.model_y, self.lik_y = _train_svgp(
            self.model_y, self.lik_y, X_t, yy_t, self.n_epochs, self.lr
        )

        return self

    # ── Predict ───────────────────────────────────────────────────────────────

    def predict(
        self,
        t_query: np.ndarray,
        x0: float, y0: float,
        vx0: float, vy0: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict xCenter and yCenter at query times given entry state.

        Parameters
        ----------
        t_query : array, shape (K,) — normalised query times in [0, 1]
        x0, y0  : entry position (local frame, metres)
        vx0, vy0: entry velocity (m/s)

        Returns
        -------
        mean_x, std_x, mean_y, std_y — each shape (K,), in original coordinate units
        """
        n  = len(t_query)
        Xq = np.column_stack([
            t_query,
            np.full(n, x0),
            np.full(n, y0),
            np.full(n, vx0),
            np.full(n, vy0),
        ]).astype(np.float32)
        Xq_n = self.scaler_X.transform(Xq).astype(np.float32)
        Xq_t = torch.from_numpy(Xq_n)

        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            px = self.lik_x(self.model_x(Xq_t))
            py = self.lik_y(self.model_y(Xq_t))

        mx = px.mean.numpy() * self.scaler_x.scale_ + self.scaler_x.mean_
        sx = np.sqrt(np.maximum(px.variance.numpy(), 0.0)) * self.scaler_x.scale_
        my = py.mean.numpy() * self.scaler_y.scale_ + self.scaler_y.mean_
        sy = np.sqrt(np.maximum(py.variance.numpy(), 0.0)) * self.scaler_y.scale_

        return mx, sx, my, sy

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: Path) -> None:
        path = Path(path); path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_x": self.model_x.state_dict(),
                "model_y": self.model_y.state_dict(),
                "lik_x":   self.lik_x.state_dict(),
                "lik_y":   self.lik_y.state_dict(),
            },
            path / "state.pt",
        )
        np.savez(
            path / "meta.npz",
            X_mean=self.scaler_X.mean_, X_scale=self.scaler_X.scale_,
            x_mean=self.scaler_x.mean_, x_scale=self.scaler_x.scale_,
            y_mean=self.scaler_y.mean_, y_scale=self.scaler_y.scale_,
            typical_n_frames=np.array([self.typical_n_frames]),
            n_tracks=np.array([self.n_tracks]),
        )

    @classmethod
    def load(cls, cluster_key: str, path: Path) -> "ClusterGP":
        path = Path(path)
        obj  = cls(cluster_key)
        sc   = np.load(path / "meta.npz")

        obj.scaler_X = _Scaler(); obj.scaler_X.mean_ = sc["X_mean"]; obj.scaler_X.scale_ = sc["X_scale"]
        obj.scaler_x = _Scaler(); obj.scaler_x.mean_ = sc["x_mean"]; obj.scaler_x.scale_ = sc["x_scale"]
        obj.scaler_y = _Scaler(); obj.scaler_y.mean_ = sc["y_mean"]; obj.scaler_y.scale_ = sc["y_scale"]
        obj.typical_n_frames = int(sc["typical_n_frames"][0])
        obj.n_tracks         = int(sc["n_tracks"][0])

        state     = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
        n_feat    = obj.scaler_X.mean_.shape[0]
        n_inducing = state["model_x"]["variational_strategy.inducing_points"].shape[0]
        dummy_ip   = torch.zeros(n_inducing, n_feat)

        obj.lik_x   = gpytorch.likelihoods.GaussianLikelihood()
        obj.model_x = _SVGPModel(dummy_ip.clone())
        obj.model_x.load_state_dict(state["model_x"])
        obj.lik_x.load_state_dict(state["lik_x"])
        obj.model_x.eval(); obj.lik_x.eval()

        obj.lik_y   = gpytorch.likelihoods.GaussianLikelihood()
        obj.model_y = _SVGPModel(dummy_ip.clone())
        obj.model_y.load_state_dict(state["model_y"])
        obj.lik_y.load_state_dict(state["lik_y"])
        obj.model_y.eval(); obj.lik_y.eval()

        return obj


# ══════════════════════════════════════════════════════════════════════════════
# Training — Step 1
# ══════════════════════════════════════════════════════════════════════════════

def _train_test_split(location_id: int, test_fraction: float) -> Tuple[List[int], List[int]]:
    recs   = _LOCATION_RECORDINGS[location_id]
    n_test = max(1, round(len(recs) * test_fraction))
    return recs[:-n_test], recs[-n_test:]


def train_location(
    location_id:   int,
    test_fraction: float = 0.2,
    n_inducing:    int   = N_INDUCING,
    n_epochs:      int   = N_EPOCHS,
    lr:            float = LR,
    save_dir:      Optional[Path] = None,
) -> Dict[str, ClusterGP]:
    """
    Train one ClusterGP per cluster, pooling trajectories across all training
    recordings for the given location.

    Parameters
    ----------
    location_id   : 1–4
    test_fraction : fraction of recordings held out for evaluation
    save_dir      : if given, each ClusterGP is saved under save_dir/{cluster_key}/

    Returns
    -------
    dict mapping cluster_key → fitted ClusterGP
    """
    train_recs, _ = _train_test_split(location_id, test_fraction)
    print(f"Location {location_id}: training on recordings {train_recs}")

    # Pool cluster DataFrames across all training recordings
    pooled: Dict[str, List[pd.DataFrame]] = {}
    for rec_id in train_recs:
        print(f"  loading rec {rec_id:02d} …", end=" ", flush=True)
        result = load_recording(rec_id)
        for key, df in result["clusters"].items():
            pooled.setdefault(key, []).append(df)
        print(f"{len(result['clusters'])} clusters")

    # Train one GP per pooled cluster
    models: Dict[str, ClusterGP] = {}
    for key, dfs in sorted(pooled.items()):
        combined = pd.concat(dfs, ignore_index=True)
        n_tracks = combined["track_id"].nunique()
        if n_tracks < MIN_CLUSTER_TRACKS:
            print(f"  skip '{key}': only {n_tracks} track(s)")
            continue

        print(f"  training '{key}': {n_tracks} tracks, {len(combined)} frames …", end=" ", flush=True)
        gp = ClusterGP(key, n_inducing=n_inducing, n_epochs=n_epochs, lr=lr)
        try:
            gp.fit(combined)
            models[key] = gp
            if save_dir is not None:
                gp.save(Path(save_dir) / key)
            print("done")
        except Exception as exc:
            print(f"FAILED ({exc})")

    print(f"Trained {len(models)} cluster models for location {location_id}.")
    return models


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation — Step 2
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_location(
    location_id:   int,
    models:        Dict[str, ClusterGP],
    test_fraction: float = 0.2,
) -> pd.DataFrame:
    """
    Evaluate trained ClusterGPs on held-out recordings from the same location.

    For each test trajectory, the entry state (first frame) is fed to the GP and
    positions are predicted for the entire normalised-time span [0, 1].

    Returns
    -------
    DataFrame with columns:
        cluster_key, rec_id, n_tracks, ADE (m), FDE (m), NLL
    where
        ADE = mean L2 error over all predicted time steps
        FDE = L2 error at t = 1.0 (final position)
        NLL = mean negative log-likelihood (lower = better calibrated)
    """
    _, test_recs = _train_test_split(location_id, test_fraction)
    print(f"Location {location_id}: evaluating on recordings {test_recs}")

    rows = []
    for rec_id in test_recs:
        result  = load_recording(rec_id)
        clusters = result["clusters"]

        for key, cluster_df in clusters.items():
            if key not in models:
                continue
            gp = models[key]

            ades, fdes, nlls = [], [], []
            for _, traj in cluster_df.groupby("track_id"):
                traj = traj.sort_values("t")
                x0, y0   = traj["x"].iloc[0], traj["y"].iloc[0]
                vx0, vy0 = traj["vx"].iloc[0], traj["vy"].iloc[0]
                t_q  = traj["t"].values

                mx, sx, my, sy = gp.predict(t_q, x0, y0, vx0, vy0)

                gt_x = traj["x"].values
                gt_y = traj["y"].values
                l2   = np.sqrt((gt_x - mx) ** 2 + (gt_y - my) ** 2)

                ades.append(l2.mean())
                fdes.append(l2[-1])

                # Gaussian NLL (independent x and y)
                sx_clip = np.maximum(sx, 1e-6)
                sy_clip = np.maximum(sy, 1e-6)
                nll = 0.5 * (
                    np.log(2 * np.pi * sx_clip ** 2) + (gt_x - mx) ** 2 / sx_clip ** 2
                  + np.log(2 * np.pi * sy_clip ** 2) + (gt_y - my) ** 2 / sy_clip ** 2
                ).mean()
                nlls.append(nll)

            if ades:
                rows.append({
                    "cluster_key": key,
                    "rec_id":      rec_id,
                    "n_tracks":    len(ades),
                    "ADE":         float(np.mean(ades)),
                    "FDE":         float(np.mean(fdes)),
                    "NLL":         float(np.mean(nlls)),
                })

    df = pd.DataFrame(rows)
    if not df.empty:
        summary = df.groupby("cluster_key")[["ADE", "FDE", "NLL"]].mean()
        print("\nPer-cluster evaluation (mean over test recordings):")
        print(summary.to_string())
    return df
