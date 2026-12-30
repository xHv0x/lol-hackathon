"""Shared draft model families (F0–F4) for C0, B4, and B5.

Implements the five model families specified in
``docs/research/ADDENDUM_2026-12-28_BITTER_LESSON.md`` §2 and
``docs/research/BRIEF_C0_POWER_CHECK.md`` §2 for three outcome kinds:

- **L** (G15 location, Gaussian with constant training residual SD ``sigma``)
- **S** (G15 spread, location-scale Gaussian with F0 location)
- **R / W** (conditional win given G15, logistic regression; D-016 shared slope)

Hard rules enforced here:
- No vault rows are accepted.
- Only pregame draft picks (``action_type == "pick"``, ``side``, ``champion_id``)
  and given pregame context (``lineup_elo_diff``) enter draft design matrices.
  In-game columns (``realized_role``, ``player_id``, ``*_lane_swap``, outcomes)
  are never read into features.
- Every antisymmetric model satisfies exact blue/red swap antisymmetry
  (flipping the sign of predicted G15 mean or win logit apart from the side
  intercept), and spread models satisfy exact blue/red swap invariance.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize

from src.research.metrics import crps_normal, log_loss
from src.research.splits import GAME_KEY_COLS

ELO_SCALE: float = 400.0
G15_SCALE: float = 1000.0
PROB_CLIP_EPS: float = 1e-12

DEFAULT_PENALTY_GRID: tuple[float, ...] = (
    0.3,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
    1000.0,
)
DEFAULT_SLOPE_PENALTY_GRID: tuple[float, ...] = (
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
    1000.0,
    3000.0,
    10000.0,
)
DEFAULT_F3_RANKS: tuple[int, ...] = (1, 2)
DEFAULT_F3_PENALTY_GRID: tuple[float, ...] = (3.0, 30.0, 300.0, 3000.0)
DEFAULT_F3_MIN_PICKS: int = 20

EXPECTED_LABELS_SHA256: str = (
    "2403f849ab978611df9b0196f2109ad475662514af4b4c81b5a18c198117ee38"
)
LABELS_FREEZE_DATE: str = "2026-12-29"

LABEL_NAMES: tuple[str, str, str] = ("scaling", "engage", "hard_cc")
F1_TERM_NAMES: tuple[str, str, str, str] = (
    "scaling",
    "engage",
    "hard_cc",
    "engage_x_hard_cc",
)
ALLOWED_LABEL_VALUES: dict[str, set[int]] = {
    "scaling": {1, 2, 3},
    "engage": {0, 1, 2},
    "hard_cc": {0, 1, 2},
}
FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    {
        "realized_role",
        "role_inference_confidence",
        "player_id",
        "blue_lane_swap",
        "red_lane_swap",
        "winner_team_id",
        "feed_winner_team_id",
        "blue_won",
        "duration_seconds",
    }
)


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -500.0, 500.0)))


def compute_file_sha256(path: Path | str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_champion_labels(
    path: Path | str = Path("derived/research/labels/champion_labels.csv"),
    *,
    expected_sha256: str | None = EXPECTED_LABELS_SHA256,
    expected_n_rows: int | None = 154,
) -> tuple[pd.DataFrame, str]:
    """Load the read-only champion label sheet, verify SHA-256, and map columns by prefix.

    Returns ``(labels_df, sha256_hex)`` where ``labels_df`` has columns
    ``["champion_id", "scaling", "engage", "hard_cc"]``.
    """
    p = Path(path)
    actual_sha = compute_file_sha256(p)
    if expected_sha256 is not None and actual_sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"Champion labels SHA-256 mismatch for {p}: "
            f"expected {expected_sha256}, got {actual_sha}"
        )

    raw = pd.read_csv(p)
    if expected_n_rows is not None and len(raw) != expected_n_rows:
        raise ValueError(
            f"Expected {expected_n_rows} champion label rows, got {len(raw)}"
        )
    if "champion_id" not in raw.columns:
        raise ValueError("Champion labels CSV missing 'champion_id' column")

    col_map: dict[str, str] = {}
    for target in LABEL_NAMES:
        matches = [c for c in raw.columns if str(c).strip().startswith(target)]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly 1 column starting with {target!r}, found {matches}"
            )
        col_map[target] = matches[0]

    out = pd.DataFrame(
        {
            "champion_id": raw["champion_id"].astype(str).str.strip(),
            "scaling": pd.to_numeric(raw[col_map["scaling"]], errors="raise"),
            "engage": pd.to_numeric(raw[col_map["engage"]], errors="raise"),
            "hard_cc": pd.to_numeric(raw[col_map["hard_cc"]], errors="raise"),
        }
    )

    if out["champion_id"].duplicated().any():
        raise ValueError("Duplicate champion_id values in champion labels CSV")

    for target in LABEL_NAMES:
        if out[target].isna().any():
            raise ValueError(f"Champion label column {target!r} contains nulls")
        vals = out[target].to_numpy(dtype=float)
        if not np.all(vals == np.floor(vals)):
            raise ValueError(f"Champion label column {target!r} contains non-integers")
        int_vals = set(int(v) for v in vals)
        allowed = ALLOWED_LABEL_VALUES[target]
        if not int_vals.issubset(allowed):
            raise ValueError(
                f"Champion label column {target!r} has disallowed values: "
                f"{sorted(int_vals - allowed)} (allowed: {sorted(allowed)})"
            )
        out[target] = out[target].astype(float)

    return out.reset_index(drop=True), actual_sha


@dataclass(frozen=True)
class DraftDesign:
    """Strictly pregame draft and context design matrices aligned to a game table."""

    n_games: int
    champion_ids: tuple[str, ...]
    elo_diff: np.ndarray
    blue_picks: np.ndarray
    red_picks: np.ndarray
    X_champ_diff: np.ndarray
    X_champ_sum: np.ndarray
    team_labels_blue: np.ndarray | None = None
    team_labels_red: np.ndarray | None = None
    X_label_diff: np.ndarray | None = None
    X_label_sum: np.ndarray | None = None
    label_centers: dict[str, float] | None = None
    champ_label_matrix: np.ndarray | None = None
    feature_columns: tuple[str, ...] = ()

    @property
    def n_champs(self) -> int:
        return len(self.champion_ids)

    @property
    def has_labels(self) -> bool:
        return self.X_label_diff is not None

    def pick_counts(self) -> np.ndarray:
        """Total picks per champion across both sides in this design."""
        return np.asarray(self.X_champ_sum.sum(axis=0), dtype=int)

    def subset(self, mask_or_idx: np.ndarray | Sequence[int] | Sequence[bool]) -> DraftDesign:
        """Return a row-sliced DraftDesign preserving vocabulary and label centers."""
        idx = np.asarray(mask_or_idx)
        elo = self.elo_diff[idx].copy()
        bp = self.blue_picks[idx].copy()
        rp = self.red_picks[idx].copy()
        return DraftDesign(
            n_games=int(len(elo)),
            champion_ids=self.champion_ids,
            elo_diff=elo,
            blue_picks=bp,
            red_picks=rp,
            X_champ_diff=(bp - rp),
            X_champ_sum=(bp + rp),
            team_labels_blue=(
                self.team_labels_blue[idx].copy()
                if self.team_labels_blue is not None
                else None
            ),
            team_labels_red=(
                self.team_labels_red[idx].copy()
                if self.team_labels_red is not None
                else None
            ),
            X_label_diff=(
                self.X_label_diff[idx].copy()
                if self.X_label_diff is not None
                else None
            ),
            X_label_sum=(
                self.X_label_sum[idx].copy()
                if self.X_label_sum is not None
                else None
            ),
            label_centers=(
                dict(self.label_centers) if self.label_centers is not None else None
            ),
            champ_label_matrix=(
                self.champ_label_matrix.copy()
                if self.champ_label_matrix is not None
                else None
            ),
            feature_columns=self.feature_columns,
        )

    def swap_sides(self) -> DraftDesign:
        """Return a DraftDesign with blue and red sides swapped on every game."""
        return DraftDesign(
            n_games=self.n_games,
            champion_ids=self.champion_ids,
            elo_diff=-self.elo_diff.copy(),
            blue_picks=self.red_picks.copy(),
            red_picks=self.blue_picks.copy(),
            X_champ_diff=-self.X_champ_diff.copy(),
            X_champ_sum=self.X_champ_sum.copy(),
            team_labels_blue=(
                self.team_labels_red.copy()
                if self.team_labels_red is not None
                else None
            ),
            team_labels_red=(
                self.team_labels_blue.copy()
                if self.team_labels_blue is not None
                else None
            ),
            X_label_diff=(
                -self.X_label_diff.copy()
                if self.X_label_diff is not None
                else None
            ),
            X_label_sum=(
                self.X_label_sum.copy()
                if self.X_label_sum is not None
                else None
            ),
            label_centers=(
                dict(self.label_centers) if self.label_centers is not None else None
            ),
            champ_label_matrix=(
                self.champ_label_matrix.copy()
                if self.champ_label_matrix is not None
                else None
            ),
            feature_columns=self.feature_columns,
        )

    def label_tilt_matrix(self, g15: np.ndarray) -> np.ndarray:
        """Build the 4 antisymmetric label-tilt columns ``(z_B * d_B - z_R * d_R) / 1000``.

        Team-level scores ``z_B, z_R`` are centered on ``label_centers`` before
        multiplying by each team's deficit ``d_blue = max(-G15, 0)``,
        ``d_red = max(G15, 0)`` so the tilts are orthogonal to the shared G15 slope
        and strictly antisymmetric under blue/red swap.
        """
        if self.team_labels_blue is None or self.team_labels_red is None or self.label_centers is None:
            raise ValueError("DraftDesign was built without champion labels")
        g = np.asarray(g15, dtype=float)
        if g.shape != (self.n_games,):
            raise ValueError(f"g15 shape {g.shape} does not match n_games={self.n_games}")
        d_blue = np.maximum(-g, 0.0) / G15_SCALE
        d_red = np.maximum(g, 0.0) / G15_SCALE
        centers = np.array(
            [
                self.label_centers["scaling"],
                self.label_centers["engage"],
                self.label_centers["hard_cc"],
                self.label_centers["engage_x_hard_cc"],
            ],
            dtype=float,
        )
        z_b = self.team_labels_blue - centers[None, :]
        z_r = self.team_labels_red - centers[None, :]
        return z_b * d_blue[:, None] - z_r * d_red[:, None]

    def champ_slope_matrix(self, g15: np.ndarray) -> np.ndarray:
        """Build per-champion deficit-slope columns ``(1[c in B]*d_B - 1[c in R]*d_R) / 1000``."""
        g = np.asarray(g15, dtype=float)
        if g.shape != (self.n_games,):
            raise ValueError(f"g15 shape {g.shape} does not match n_games={self.n_games}")
        d_blue = np.maximum(-g, 0.0) / G15_SCALE
        d_red = np.maximum(g, 0.0) / G15_SCALE
        return self.blue_picks * d_blue[:, None] - self.red_picks * d_red[:, None]


def build_draft_design(
    games: pd.DataFrame,
    draft_actions: pd.DataFrame,
    *,
    labels: pd.DataFrame | None = None,
    champion_ids: Sequence[str] | None = None,
    label_centers: Mapping[str, float] | None = None,
    elo_col: str = "lineup_elo_diff",
) -> DraftDesign:
    """Construct pregame draft design matrices from ``games`` and ``draft_actions``.

    Parameters
    ----------
    games:
        Game-level table (1 row per game) containing ``GAME_KEY_COLS`` and ``elo_col``.
        Must contain zero vault rows and only ``draft_eligible`` games if those
        columns are present.
    draft_actions:
        Draft action table containing ``GAME_KEY_COLS``, ``action_type``, ``side``,
        and ``champion_id``. Only ``action_type == "pick"`` rows are used, and
        all other columns (including ``realized_role`` and ``player_id``) are ignored.
    labels:
        Optional DataFrame with ``champion_id``, ``scaling``, ``engage``, ``hard_cc``.
    champion_ids:
        Optional explicit ordered vocabulary of champion IDs. If omitted, uses the
        sorted unique champion IDs picked in ``games``.
    label_centers:
        Optional pre-computed team-game centering means for ``scaling``, ``engage``,
        ``hard_cc``, and ``engage_x_hard_cc``. If omitted, computed across all
        ``2 * n_games`` team-games in ``games``.
    """
    if games.empty:
        raise ValueError("games table must not be empty")

    for split_col in ("eval_split", "split"):
        if split_col in games.columns and (games[split_col].astype(str) == "vault").any():
            raise ValueError(
                f"Vault rows detected in games[{split_col!r}]; vault is forbidden"
            )
    if "draft_eligible" in games.columns and not games["draft_eligible"].astype(bool).all():
        raise ValueError("Non-draft_eligible rows detected in games table")

    required_games = {*GAME_KEY_COLS, elo_col}
    missing_g = required_games - set(games.columns)
    if missing_g:
        raise ValueError(f"games missing required columns: {sorted(missing_g)}")

    required_da = {*GAME_KEY_COLS, "action_type", "side", "champion_id"}
    missing_da = required_da - set(draft_actions.columns)
    if missing_da:
        raise ValueError(f"draft_actions missing required columns: {sorted(missing_da)}")

    # Whitelist strictly pregame columns only.
    g_keys = games[list(GAME_KEY_COLS)].astype(str)
    if g_keys.duplicated().any():
        raise ValueError(f"Duplicate game keys in games on {GAME_KEY_COLS}")

    key_to_row: dict[tuple[str, str, str], int] = {
        (r[0], r[1], r[2]): idx
        for idx, r in enumerate(g_keys.itertuples(index=False, name=None))
    }

    elo_diff = games[elo_col].to_numpy(dtype=float)
    if np.isnan(elo_diff).any():
        raise ValueError(f"games[{elo_col!r}] contains NaN values")

    da_whitelisted = draft_actions[
        [*GAME_KEY_COLS, "action_type", "side", "champion_id"]
    ]
    picks = da_whitelisted[da_whitelisted["action_type"].astype(str) == "pick"].copy()
    for col in GAME_KEY_COLS:
        picks[col] = picks[col].astype(str)
    picks["side"] = picks["side"].astype(str).str.strip().str.lower()
    picks["champion_id"] = picks["champion_id"].astype(str).str.strip()

    # Map each pick to its row in games; drop picks belonging to games not in `games`.
    pick_keys = list(picks[list(GAME_KEY_COLS)].itertuples(index=False, name=None))
    row_indices = [key_to_row.get(k, -1) for k in pick_keys]
    picks["_row"] = row_indices
    picks = picks[picks["_row"] >= 0]

    if champion_ids is None:
        vocab = tuple(sorted(picks["champion_id"].unique().tolist()))
    else:
        vocab = tuple(str(c).strip() for c in champion_ids)
    champ_to_idx = {c: i for i, c in enumerate(vocab)}

    n_games = len(games)
    n_champs = len(vocab)
    blue_picks = np.zeros((n_games, n_champs), dtype=float)
    red_picks = np.zeros((n_games, n_champs), dtype=float)

    for row_i, side, cid in zip(
        picks["_row"].to_numpy(dtype=int),
        picks["side"].tolist(),
        picks["champion_id"].tolist(),
    ):
        if cid not in champ_to_idx:
            raise ValueError(f"Champion {cid!r} missing from champion_ids vocabulary")
        ci = champ_to_idx[cid]
        if side == "blue":
            if blue_picks[row_i, ci] != 0.0:
                raise ValueError(f"Duplicate blue pick of champion {cid!r} in row {row_i}")
            blue_picks[row_i, ci] = 1.0
        elif side == "red":
            if red_picks[row_i, ci] != 0.0:
                raise ValueError(f"Duplicate red pick of champion {cid!r} in row {row_i}")
            red_picks[row_i, ci] = 1.0
        else:
            raise ValueError(f"Unexpected side {side!r} in draft_actions")

    if not np.all(blue_picks.sum(axis=1) == 5.0):
        raise ValueError("Every game must have exactly 5 blue picks")
    if not np.all(red_picks.sum(axis=1) == 5.0):
        raise ValueError("Every game must have exactly 5 red picks")
    if np.any((blue_picks + red_picks) > 1.0):
        raise ValueError("A champion cannot be picked by both sides in the same game")

    X_champ_diff = blue_picks - red_picks
    X_champ_sum = blue_picks + red_picks

    feature_cols: list[str] = [elo_col, *[f"champ_{c}" for c in vocab]]

    team_labels_blue: np.ndarray | None = None
    team_labels_red: np.ndarray | None = None
    X_label_diff: np.ndarray | None = None
    X_label_sum: np.ndarray | None = None
    centers_out: dict[str, float] | None = None
    champ_label_mat: np.ndarray | None = None

    if labels is not None:
        lbl_req = {"champion_id", *LABEL_NAMES}
        missing_l = lbl_req - set(labels.columns)
        if missing_l:
            raise ValueError(f"labels missing required columns: {sorted(missing_l)}")
        lbl_idx = labels.assign(
            champion_id=labels["champion_id"].astype(str).str.strip()
        ).set_index("champion_id")
        missing_champs = [c for c in vocab if c not in lbl_idx.index]
        if missing_champs:
            raise ValueError(
                f"Champions missing from labels table ({len(missing_champs)}): "
                f"{missing_champs[:5]}"
            )
        champ_label_mat = np.column_stack(
            [
                lbl_idx.loc[list(vocab), name].to_numpy(dtype=float)
                for name in LABEL_NAMES
            ]
        )  # (n_champs, 3)

        # Team-average of each of the 3 labels (blue and red)
        avg_b = (blue_picks @ champ_label_mat) / 5.0  # (n_games, 3)
        avg_r = (red_picks @ champ_label_mat) / 5.0  # (n_games, 3)

        if label_centers is None:
            all_team_3 = np.vstack([avg_b, avg_r])
            mu_s = float(np.mean(all_team_3[:, 0]))
            mu_e = float(np.mean(all_team_3[:, 1]))
            mu_c = float(np.mean(all_team_3[:, 2]))
        else:
            mu_s = float(label_centers["scaling"])
            mu_e = float(label_centers["engage"])
            mu_c = float(label_centers["hard_cc"])

        # Center engage and hard_cc on development team-game means before product
        prod_b = (avg_b[:, 1] - mu_e) * (avg_b[:, 2] - mu_c)
        prod_r = (avg_r[:, 1] - mu_e) * (avg_r[:, 2] - mu_c)
        if label_centers is not None and "engage_x_hard_cc" in label_centers:
            mu_ec = float(label_centers["engage_x_hard_cc"])
        else:
            mu_ec = float(np.mean(np.concatenate([prod_b, prod_r])))

        centers_out = {
            "scaling": mu_s,
            "engage": mu_e,
            "hard_cc": mu_c,
            "engage_x_hard_cc": mu_ec,
        }
        team_labels_blue = np.column_stack([avg_b, prod_b])
        team_labels_red = np.column_stack([avg_r, prod_r])
        X_label_diff = team_labels_blue - team_labels_red
        X_label_sum = avg_b + avg_r
        feature_cols.extend([f"label_{name}" for name in F1_TERM_NAMES])

    # Defensive check: zero forbidden columns in feature_columns
    bad = set(feature_cols) & FORBIDDEN_FEATURE_COLS
    if bad:
        raise AssertionError(f"Forbidden in-game columns leaked into features: {bad}")

    return DraftDesign(
        n_games=n_games,
        champion_ids=vocab,
        elo_diff=elo_diff,
        blue_picks=blue_picks,
        red_picks=red_picks,
        X_champ_diff=X_champ_diff,
        X_champ_sum=X_champ_sum,
        team_labels_blue=team_labels_blue,
        team_labels_red=team_labels_red,
        X_label_diff=X_label_diff,
        X_label_sum=X_label_sum,
        label_centers=centers_out,
        champ_label_matrix=champ_label_mat,
        feature_columns=tuple(feature_cols),
    )


# ---------------------------------------------------------------------------
# Internal numerical solvers
# ---------------------------------------------------------------------------


def _solve_linear_ridge(
    Z: np.ndarray,
    y: np.ndarray,
    penalties: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Solve ``min 0.5 ||y - Z theta||^2 + 0.5 sum(penalties * theta^2)``.

    Returns ``(theta, sigma_hat)`` where ``sigma_hat`` uses effective degrees of
    freedom ``df = trace((Z^T Z + P)^{-1} Z^T Z)``.
    """
    n, p = Z.shape
    ZtZ = Z.T @ Z
    Zty = Z.T @ y
    A = ZtZ + np.diag(penalties)
    try:
        theta = np.linalg.solve(A, Zty)
        H_diag_sum = float(np.trace(np.linalg.solve(A, ZtZ)))
    except np.linalg.LinAlgError:
        A_reg = A + np.eye(p) * 1e-10
        theta = np.linalg.solve(A_reg, Zty)
        H_diag_sum = float(np.trace(np.linalg.solve(A_reg, ZtZ)))

    resid = y - Z @ theta
    dof = max(float(n) - H_diag_sum, 1.0)
    sigma = float(np.sqrt(np.sum(resid ** 2) / dof))
    sigma = max(sigma, 1e-6)
    return theta, sigma


def _fit_log_scale_gaussian(
    resid: np.ndarray,
    X_scale: np.ndarray | None,
    *,
    tiny_ridge: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Fit ``log(sigma_i) = gamma0 + X_scale_i @ gamma`` by Gaussian MLE on residuals.

    Globally convex in ``(gamma0, gamma)``. Returns ``(gamma0, gamma)`` in the
    original units of ``X_scale``.
    """
    r2 = np.asarray(resid, dtype=float) ** 2
    n = len(r2)
    base_sigma = max(float(np.sqrt(np.mean(r2))), 1e-6)
    base_log_sigma = math.log(base_sigma)

    if X_scale is None or X_scale.shape[1] == 0:
        return base_log_sigma, np.zeros(0, dtype=float)

    X = np.asarray(X_scale, dtype=float)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    active = stds > 1e-12
    if not np.any(active):
        return base_log_sigma, np.zeros(X.shape[1], dtype=float)

    Xa = (X[:, active] - means[active]) / stds[active]
    k = int(active.sum())
    r2_safe = np.maximum(r2, 1e-12)

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        g0 = params[0]
        g = params[1:]
        eta = np.clip(g0 + Xa @ g, -15.0, 15.0)
        exp_neg2 = np.exp(-2.0 * eta)
        loss = 0.5 * float(np.sum(2.0 * eta + r2_safe * exp_neg2))
        if tiny_ridge > 0.0:
            loss += 0.5 * tiny_ridge * float(np.dot(g, g))
        d_eta = 1.0 - r2_safe * exp_neg2
        grad = np.empty(1 + k, dtype=float)
        grad[0] = float(np.sum(d_eta))
        grad[1:] = Xa.T @ d_eta + tiny_ridge * g
        return loss, grad

    x0 = np.zeros(1 + k, dtype=float)
    x0[0] = base_log_sigma
    res = optimize.minimize(
        nll_and_grad,
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 500},
    )
    g0_std = float(res.x[0])
    g_std = res.x[1:]

    gamma_raw = np.zeros(X.shape[1], dtype=float)
    gamma_raw[active] = g_std / stds[active]
    gamma0_raw = g0_std - float(np.dot(means[active], gamma_raw[active]))
    return gamma0_raw, gamma_raw


def _fit_logistic_ridge(
    Z: np.ndarray,
    y: np.ndarray,
    penalties: np.ndarray,
    *,
    x0: np.ndarray | None = None,
) -> np.ndarray:
    """Solve L2-penalized logistic regression via diagonally preconditioned L-BFGS-B.

    Preconditioning by ``scale_j = 1 / sqrt(0.25 * ||Z[:, j]||^2 + pen_j)`` keeps
    the Hessian O(1) across both unpenalized terms and arbitrarily large ridge
    penalties (e.g. ``1e4`` or ``1e9``).
    """
    y_arr = np.asarray(y, dtype=float)
    p = Z.shape[1]
    pen = np.asarray(penalties, dtype=float)
    col_curv = 0.25 * np.sum(Z * Z, axis=0)
    scale = 1.0 / np.sqrt(np.maximum(col_curv + pen, 1.0))
    Z_scaled = Z * scale[None, :]
    pen_scaled = pen * (scale ** 2)

    if x0 is None:
        init = np.zeros(p, dtype=float)
    else:
        init = np.asarray(x0, dtype=float) / scale

    def nll_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        eta = Z_scaled @ u
        nll = float(np.sum(np.logaddexp(0.0, eta) - y_arr * eta))
        nll += 0.5 * float(np.sum(pen_scaled * (u ** 2)))
        prob = _sigmoid(eta)
        grad = Z_scaled.T @ (prob - y_arr) + pen_scaled * u
        return nll, grad

    res = optimize.minimize(
        nll_and_grad,
        x0=init,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 600},
    )
    return np.asarray(res.x, dtype=float) * scale


# ---------------------------------------------------------------------------
# Outcome Kind L: G15 Location Models (F0, F1, F2, F3, F4)
# ---------------------------------------------------------------------------


class F0LocationModel:
    """F0-L: Context only (intercept + lineup_elo_diff), constant sigma."""

    family: str = "F0"
    kind: str = "L"

    def __init__(self) -> None:
        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.sigma_: float = 1.0
        self._fitted: bool = False

    def fit(self, design: DraftDesign, y_g15: np.ndarray) -> F0LocationModel:
        y = np.asarray(y_g15, dtype=float)
        Z = np.column_stack([np.ones(design.n_games), design.elo_diff / ELO_SCALE])
        theta, sigma = _solve_linear_ridge(Z, y, np.zeros(2, dtype=float))
        self.intercept_ = float(theta[0])
        self.elo_coef_ = float(theta[1]) / ELO_SCALE
        self.sigma_ = sigma
        self._fitted = True
        return self

    def predict(self, design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        mu = self.intercept_ + self.elo_coef_ * design.elo_diff
        sigma = np.full(design.n_games, self.sigma_, dtype=float)
        return mu, sigma


class F1LocationModel:
    """F1-L: F0 + 4 unpenalized label differences (scaling, engage, hard_cc, engage x cc)."""

    family: str = "F1"
    kind: str = "L"

    def __init__(self) -> None:
        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.label_coefs_: np.ndarray = np.zeros(4, dtype=float)
        self.sigma_: float = 1.0
        self._fitted: bool = False

    def fit(self, design: DraftDesign, y_g15: np.ndarray) -> F1LocationModel:
        if not design.has_labels or design.X_label_diff is None:
            raise ValueError("F1LocationModel requires labels in DraftDesign")
        y = np.asarray(y_g15, dtype=float)
        Z = np.column_stack(
            [np.ones(design.n_games), design.elo_diff / ELO_SCALE, design.X_label_diff]
        )
        theta, sigma = _solve_linear_ridge(Z, y, np.zeros(6, dtype=float))
        self.intercept_ = float(theta[0])
        self.elo_coef_ = float(theta[1]) / ELO_SCALE
        self.label_coefs_ = theta[2:].copy()
        self.sigma_ = sigma
        self._fitted = True
        return self

    def predict(self, design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        if design.X_label_diff is None:
            raise ValueError("F1LocationModel requires labels in DraftDesign")
        mu = (
            self.intercept_
            + self.elo_coef_ * design.elo_diff
            + design.X_label_diff @ self.label_coefs_
        )
        sigma = np.full(design.n_games, self.sigma_, dtype=float)
        return mu, sigma


class F2LocationModel:
    """F2-L: F0 + per-champion ridge main effects (+1 blue, -1 red)."""

    family: str = "F2"
    kind: str = "L"

    def __init__(self, penalty: float = 30.0) -> None:
        if penalty < 0.0 or math.isnan(penalty):
            raise ValueError(f"penalty must be >= 0 (or inf), got {penalty}")
        self.penalty = float(penalty)
        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.champ_coefs_: np.ndarray = np.zeros(0, dtype=float)
        self.sigma_: float = 1.0
        self._fitted: bool = False

    def fit(self, design: DraftDesign, y_g15: np.ndarray) -> F2LocationModel:
        y = np.asarray(y_g15, dtype=float)
        if math.isinf(self.penalty):
            f0 = F0LocationModel().fit(design, y)
            self.intercept_ = f0.intercept_
            self.elo_coef_ = f0.elo_coef_
            self.champ_coefs_ = np.zeros(design.n_champs, dtype=float)
            self.sigma_ = f0.sigma_
            self._fitted = True
            return self

        Z = np.column_stack(
            [np.ones(design.n_games), design.elo_diff / ELO_SCALE, design.X_champ_diff]
        )
        pens = np.concatenate(
            [np.zeros(2, dtype=float), np.full(design.n_champs, self.penalty, dtype=float)]
        )
        theta, sigma = _solve_linear_ridge(Z, y, pens)
        self.intercept_ = float(theta[0])
        self.elo_coef_ = float(theta[1]) / ELO_SCALE
        self.champ_coefs_ = theta[2:].copy()
        self.sigma_ = sigma
        self._fitted = True
        return self

    def predict(self, design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        mu = (
            self.intercept_
            + self.elo_coef_ * design.elo_diff
            + design.X_champ_diff @ self.champ_coefs_
        )
        sigma = np.full(design.n_games, self.sigma_, dtype=float)
        return mu, sigma


class F4LocationModel:
    """F4-L: F1 unpenalized label terms + F2 ridge-penalized champion residuals."""

    family: str = "F4"
    kind: str = "L"

    def __init__(self, penalty: float = 30.0) -> None:
        if penalty < 0.0 or math.isnan(penalty):
            raise ValueError(f"penalty must be >= 0 (or inf), got {penalty}")
        self.penalty = float(penalty)
        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.label_coefs_: np.ndarray = np.zeros(4, dtype=float)
        self.champ_coefs_: np.ndarray = np.zeros(0, dtype=float)
        self.total_champ_effects_: np.ndarray = np.zeros(0, dtype=float)
        self.sigma_: float = 1.0
        self._fitted: bool = False

    def fit(self, design: DraftDesign, y_g15: np.ndarray) -> F4LocationModel:
        if not design.has_labels or design.X_label_diff is None or design.champ_label_matrix is None:
            raise ValueError("F4LocationModel requires labels in DraftDesign")
        y = np.asarray(y_g15, dtype=float)
        if math.isinf(self.penalty):
            f1 = F1LocationModel().fit(design, y)
            self.intercept_ = f1.intercept_
            self.elo_coef_ = f1.elo_coef_
            self.label_coefs_ = f1.label_coefs_.copy()
            self.champ_coefs_ = np.zeros(design.n_champs, dtype=float)
            self.total_champ_effects_ = (
                design.champ_label_matrix @ self.label_coefs_[:3]
            ) / 5.0
            self.sigma_ = f1.sigma_
            self._fitted = True
            return self

        Z = np.column_stack(
            [
                np.ones(design.n_games),
                design.elo_diff / ELO_SCALE,
                design.X_label_diff,
                design.X_champ_diff,
            ]
        )
        pens = np.concatenate(
            [np.zeros(6, dtype=float), np.full(design.n_champs, self.penalty, dtype=float)]
        )
        theta, sigma = _solve_linear_ridge(Z, y, pens)
        self.intercept_ = float(theta[0])
        self.elo_coef_ = float(theta[1]) / ELO_SCALE
        self.label_coefs_ = theta[2:6].copy()
        self.champ_coefs_ = theta[6:].copy()
        self.total_champ_effects_ = (
            (design.champ_label_matrix @ self.label_coefs_[:3]) / 5.0
            + self.champ_coefs_
        )
        self.sigma_ = sigma
        self._fitted = True
        return self

    def predict(self, design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        if design.X_label_diff is None:
            raise ValueError("F4LocationModel requires labels in DraftDesign")
        mu = (
            self.intercept_
            + self.elo_coef_ * design.elo_diff
            + design.X_label_diff @ self.label_coefs_
            + design.X_champ_diff @ self.champ_coefs_
        )
        sigma = np.full(design.n_games, self.sigma_, dtype=float)
        return mu, sigma


def _interaction_term_and_grads(
    B_e: np.ndarray,
    R_e: np.ndarray,
    W: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    d_loss_d_pred: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    """Compute vectorized synergy + counter interaction term and optional gradients.

    Synergy: ``sum_{i<j in B} <w_i, w_j> - sum_{i<j in R} <w_i, w_j>``.
    Counter: ``sum_{i in B, j in R} (<p_i, q_j> - <p_j, q_i>)``.
    """
    BW = B_e @ W
    RW = R_e @ W
    W2 = W * W
    syn_b = 0.5 * np.sum(BW * BW - B_e @ W2, axis=1)
    syn_r = 0.5 * np.sum(RW * RW - R_e @ W2, axis=1)

    BP = B_e @ P
    RQ = R_e @ Q
    RP = R_e @ P
    BQ = B_e @ Q
    cnt = np.sum(BP * RQ - RP * BQ, axis=1)

    pred = (syn_b - syn_r) + cnt
    if d_loss_d_pred is None:
        return pred, None

    g = d_loss_d_pred
    g_col = g[:, None]
    dW_b = B_e.T @ (g_col * BW) - (B_e.T @ g)[:, None] * W
    dW_r = R_e.T @ (g_col * RW) - (R_e.T @ g)[:, None] * W
    dW = dW_b - dW_r

    dP = B_e.T @ (g_col * RQ) - R_e.T @ (g_col * BQ)
    dQ = R_e.T @ (g_col * BP) - B_e.T @ (g_col * RP)
    return pred, (dW, dP, dQ)


class F3LocationModel:
    """F3-L: F2 main effects + low-rank synergy and counter factorization (rank 1 or 2)."""

    family: str = "F3"
    kind: str = "L"

    def __init__(
        self,
        *,
        rank: int = 1,
        interaction_penalty: float = 30.0,
        main_penalty: float = 30.0,
        min_picks: int = DEFAULT_F3_MIN_PICKS,
        init_seed: int = 20261229,
        init_scale: float = 0.05,
    ) -> None:
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if interaction_penalty < 0.0 or main_penalty < 0.0:
            raise ValueError("Penalties must be >= 0")
        self.rank = int(rank)
        self.interaction_penalty = float(interaction_penalty)
        self.main_penalty = float(main_penalty)
        self.min_picks = int(min_picks)
        self.init_seed = int(init_seed)
        self.init_scale = float(init_scale)

        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.champ_coefs_: np.ndarray = np.zeros(0, dtype=float)
        self.eligible_mask_: np.ndarray = np.zeros(0, dtype=bool)
        self.W_: np.ndarray = np.zeros((0, 1), dtype=float)
        self.P_: np.ndarray = np.zeros((0, 1), dtype=float)
        self.Q_: np.ndarray = np.zeros((0, 1), dtype=float)
        self.sigma_: float = 1.0
        self._fitted: bool = False

    def fit(self, design: DraftDesign, y_g15: np.ndarray) -> F3LocationModel:
        y = np.asarray(y_g15, dtype=float)
        y_k = y / G15_SCALE
        n_c = design.n_champs
        k = self.rank

        # Warm start from F2
        f2 = F2LocationModel(penalty=self.main_penalty).fit(design, y)
        pick_counts = design.pick_counts()
        eligible = pick_counts >= self.min_picks
        m = int(eligible.sum())

        self.eligible_mask_ = eligible
        if m == 0 or math.isinf(self.interaction_penalty):
            self.intercept_ = f2.intercept_
            self.elo_coef_ = f2.elo_coef_
            self.champ_coefs_ = f2.champ_coefs_.copy()
            self.W_ = np.zeros((n_c, k), dtype=float)
            self.P_ = np.zeros((n_c, k), dtype=float)
            self.Q_ = np.zeros((n_c, k), dtype=float)
            self.sigma_ = f2.sigma_
            self._fitted = True
            return self

        B_e = design.blue_picks[:, eligible]
        R_e = design.red_picks[:, eligible]
        Z_lin = np.column_stack(
            [np.ones(design.n_games), design.elo_diff / ELO_SCALE, design.X_champ_diff]
        )
        n_lin = Z_lin.shape[1]
        pen_lin = np.concatenate(
            [np.zeros(2, dtype=float), np.full(n_c, self.main_penalty, dtype=float)]
        )
        lam_int = self.interaction_penalty

        col_curv_lin = np.sum(Z_lin * Z_lin, axis=0)
        scale_lin = 1.0 / np.sqrt(np.maximum(col_curv_lin + pen_lin, 1.0))
        scale_vec = 1.0 / math.sqrt(max(lam_int, 1.0))

        rng = np.random.default_rng(self.init_seed)
        x0_lin = np.concatenate(
            [
                np.array([f2.intercept_ / G15_SCALE, f2.elo_coef_ * ELO_SCALE / G15_SCALE]),
                f2.champ_coefs_ / G15_SCALE,
            ]
        )
        x0_vec = rng.normal(0.0, self.init_scale, size=3 * m * k)
        u0 = np.concatenate([x0_lin / scale_lin, x0_vec / scale_vec])

        def obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
            lin = u[:n_lin] * scale_lin
            vec = u[n_lin:] * scale_vec
            W = vec[: m * k].reshape(m, k)
            P = vec[m * k : 2 * m * k].reshape(m, k)
            Q = vec[2 * m * k :].reshape(m, k)

            pred_lin = Z_lin @ lin
            pred_int, _ = _interaction_term_and_grads(B_e, R_e, W, P, Q)
            resid = (pred_lin + pred_int) - y_k

            loss = (
                0.5 * float(np.dot(resid, resid))
                + 0.5 * float(np.sum(pen_lin * (lin ** 2)))
                + 0.5 * lam_int * float(np.dot(vec, vec))
            )

            _, grads = _interaction_term_and_grads(B_e, R_e, W, P, Q, d_loss_d_pred=resid)
            assert grads is not None
            dW, dP, dQ = grads
            grad_lin = (Z_lin.T @ resid + pen_lin * lin) * scale_lin
            grad_vec = (
                np.concatenate([dW.ravel(), dP.ravel(), dQ.ravel()]) + lam_int * vec
            ) * scale_vec
            return loss, np.concatenate([grad_lin, grad_vec])

        res = optimize.minimize(
            obj_and_grad,
            x0=u0,
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1e-7, "ftol": 1e-11, "maxiter": 400},
        )
        lin_hat = res.x[:n_lin] * scale_lin
        vec_hat = res.x[n_lin:] * scale_vec

        self.intercept_ = float(lin_hat[0]) * G15_SCALE
        self.elo_coef_ = float(lin_hat[1]) * G15_SCALE / ELO_SCALE
        self.champ_coefs_ = lin_hat[2:].copy() * G15_SCALE

        # Store W, P, Q in k-gold^0.5 units (multiply dot products by G15_SCALE for gold)
        self.W_ = np.zeros((n_c, k), dtype=float)
        self.P_ = np.zeros((n_c, k), dtype=float)
        self.Q_ = np.zeros((n_c, k), dtype=float)
        self.W_[eligible] = vec_hat[: m * k].reshape(m, k)
        self.P_[eligible] = vec_hat[m * k : 2 * m * k].reshape(m, k)
        self.Q_[eligible] = vec_hat[2 * m * k :].reshape(m, k)

        mu_train, _ = self._predict_mean(design)
        resid_train = y - mu_train
        # Effective dof: at least the linear ridge dof from F2
        A_lin = Z_lin.T @ Z_lin + np.diag(pen_lin)
        try:
            df_lin = float(np.trace(np.linalg.solve(A_lin, Z_lin.T @ Z_lin)))
        except np.linalg.LinAlgError:
            df_lin = 2.0
        dof = max(float(design.n_games) - df_lin, 1.0)
        self.sigma_ = max(float(np.sqrt(np.sum(resid_train ** 2) / dof)), 1e-6)
        self._fitted = True
        return self

    def _predict_mean(self, design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
        lin = (
            self.intercept_
            + self.elo_coef_ * design.elo_diff
            + design.X_champ_diff @ self.champ_coefs_
        )
        m = int(self.eligible_mask_.sum())
        if m == 0:
            inter = np.zeros(design.n_games, dtype=float)
        else:
            inter_k, _ = _interaction_term_and_grads(
                design.blue_picks[:, self.eligible_mask_],
                design.red_picks[:, self.eligible_mask_],
                self.W_[self.eligible_mask_],
                self.P_[self.eligible_mask_],
                self.Q_[self.eligible_mask_],
            )
            inter = inter_k * G15_SCALE
        return lin + inter, inter

    def predict(self, design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        mu, _ = self._predict_mean(design)
        sigma = np.full(design.n_games, self.sigma_, dtype=float)
        return mu, sigma

    def pair_effects(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(synergy_matrix, counter_matrix)`` in gold units.

        ``synergy[i, j] = <w_i, w_j> * 1000`` (symmetric; diagonal zeroed).
        ``counter[i, j] = (<p_i, q_j> - <p_j, q_i>) * 1000`` (skew-symmetric).
        Champions below ``min_picks`` have identically zero rows and columns.
        """
        if not self._fitted:
            raise RuntimeError("Model must be fitted before pair_effects()")
        syn = (self.W_ @ self.W_.T) * G15_SCALE
        np.fill_diagonal(syn, 0.0)
        cnt = (self.P_ @ self.Q_.T - self.Q_ @ self.P_.T) * G15_SCALE
        np.fill_diagonal(cnt, 0.0)
        return syn, cnt


# ---------------------------------------------------------------------------
# Outcome Kind S: G15 Spread Models (F0, F1, F2)
# ---------------------------------------------------------------------------


class F0SpreadModel:
    """F0-S: F0 location, constant log(sigma)."""

    family: str = "F0"
    kind: str = "S"

    def __init__(self) -> None:
        self.loc_model_: F0LocationModel | None = None
        self.log_sigma_: float = 0.0

    def fit(self, design: DraftDesign, y_g15: np.ndarray) -> F0SpreadModel:
        loc = F0LocationModel().fit(design, y_g15)
        self.loc_model_ = loc
        self.log_sigma_ = math.log(loc.sigma_)
        return self

    def predict(self, design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
        if self.loc_model_ is None:
            raise RuntimeError("Model must be fitted before predict()")
        mu, _ = self.loc_model_.predict(design)
        sigma = np.full(design.n_games, math.exp(self.log_sigma_), dtype=float)
        return mu, sigma


class F1SpreadModel:
    """F1-S: F0 location; ``log(sigma) ~ blue + red sums of (scaling, engage, hard_cc)``."""

    family: str = "F1"
    kind: str = "S"

    def __init__(self) -> None:
        self.loc_model_: F0LocationModel | None = None
        self.scale_intercept_: float = 0.0
        self.scale_coefs_: np.ndarray = np.zeros(3, dtype=float)

    def fit(self, design: DraftDesign, y_g15: np.ndarray) -> F1SpreadModel:
        if not design.has_labels or design.X_label_sum is None:
            raise ValueError("F1SpreadModel requires labels in DraftDesign")
        y = np.asarray(y_g15, dtype=float)
        loc = F0LocationModel().fit(design, y)
        mu_hat, _ = loc.predict(design)
        resid = y - mu_hat
        g0, g = _fit_log_scale_gaussian(resid, design.X_label_sum)
        self.loc_model_ = loc
        self.scale_intercept_ = g0
        self.scale_coefs_ = g
        return self

    def predict(self, design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
        if self.loc_model_ is None:
            raise RuntimeError("Model must be fitted before predict()")
        if design.X_label_sum is None:
            raise ValueError("F1SpreadModel requires labels in DraftDesign")
        mu, _ = self.loc_model_.predict(design)
        log_sigma = np.clip(
            self.scale_intercept_ + design.X_label_sum @ self.scale_coefs_,
            -15.0,
            15.0,
        )
        return mu, np.exp(log_sigma)


class F2SpreadModel:
    """F2-S: F0 location; ``log(sigma) ~ one learned champion volatility index``.

    Fits ridge regression of ``log(r_F0^2 + 1)`` on ``X_champ_sum`` (all 10 picks,
    +1 each) on training data only to obtain champion weights ``w_c``, sums
    ``v_g = X_champ_sum @ w`` per game, and calibrates ``log(sigma_g) = g0 + g1 * v_g``
    by Gaussian MLE on training residuals.
    """

    family: str = "F2"
    kind: str = "S"

    def __init__(self, penalty: float = 30.0) -> None:
        if penalty < 0.0 or math.isnan(penalty):
            raise ValueError(f"penalty must be >= 0 (or inf), got {penalty}")
        self.penalty = float(penalty)
        self.loc_model_: F0LocationModel | None = None
        self.vol_intercept_: float = 0.0
        self.vol_weights_: np.ndarray = np.zeros(0, dtype=float)
        self.scale_intercept_: float = 0.0
        self.scale_slope_: float = 0.0

    def fit(self, design: DraftDesign, y_g15: np.ndarray) -> F2SpreadModel:
        y = np.asarray(y_g15, dtype=float)
        loc = F0LocationModel().fit(design, y)
        self.loc_model_ = loc
        mu_hat, _ = loc.predict(design)
        resid = y - mu_hat

        if math.isinf(self.penalty):
            self.vol_intercept_ = 0.0
            self.vol_weights_ = np.zeros(design.n_champs, dtype=float)
            self.scale_intercept_ = math.log(loc.sigma_)
            self.scale_slope_ = 0.0
            return self

        target = np.log(resid ** 2 + 1.0)
        Z = np.column_stack([np.ones(design.n_games), design.X_champ_sum])
        pens = np.concatenate(
            [np.zeros(1, dtype=float), np.full(design.n_champs, self.penalty, dtype=float)]
        )
        theta, _ = _solve_linear_ridge(Z, target, pens)
        self.vol_intercept_ = float(theta[0])
        self.vol_weights_ = theta[1:].copy()

        vol_index = design.X_champ_sum @ self.vol_weights_
        g0, g = _fit_log_scale_gaussian(resid, vol_index[:, None])
        self.scale_intercept_ = g0
        self.scale_slope_ = float(g[0]) if g.size > 0 else 0.0
        return self

    def effective_champ_weights(self) -> np.ndarray:
        """Per-champion contribution to ``log(sigma)``."""
        return self.scale_slope_ * self.vol_weights_

    def predict(self, design: DraftDesign) -> tuple[np.ndarray, np.ndarray]:
        if self.loc_model_ is None:
            raise RuntimeError("Model must be fitted before predict()")
        mu, _ = self.loc_model_.predict(design)
        vol_index = design.X_champ_sum @ self.vol_weights_
        log_sigma = np.clip(
            self.scale_intercept_ + self.scale_slope_ * vol_index,
            -15.0,
            15.0,
        )
        return mu, np.exp(log_sigma)


# ---------------------------------------------------------------------------
# Outcome Kind R / W: Conditional Win Models (F0, F1, F2, F3, F4)
# ---------------------------------------------------------------------------


class F0WinModel:
    """F0-R/W: intercept + lineup_elo_diff + G15/1000 (shared slope, D-016)."""

    family: str = "F0"
    kind: str = "R"

    def __init__(self) -> None:
        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.g15_coef_: float = 0.0
        self._fitted: bool = False

    def fit(
        self, design: DraftDesign, g15: np.ndarray, y_win: np.ndarray
    ) -> F0WinModel:
        g_k = np.asarray(g15, dtype=float) / G15_SCALE
        Z = np.column_stack([np.ones(design.n_games), design.elo_diff / ELO_SCALE, g_k])
        theta = _fit_logistic_ridge(Z, y_win, np.zeros(3, dtype=float))
        self.intercept_ = float(theta[0])
        self.elo_coef_ = float(theta[1]) / ELO_SCALE
        self.g15_coef_ = float(theta[2])
        self._fitted = True
        return self

    def predict_logit(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        g_k = np.asarray(g15, dtype=float) / G15_SCALE
        return self.intercept_ + self.elo_coef_ * design.elo_diff + self.g15_coef_ * g_k

    def predict(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logit(design, g15))


class F1WinModel:
    """F1-R/W: F0 + 4 label intercepts (+ optionally 4 label tilts for R)."""

    family: str = "F1"

    def __init__(self, *, include_tilts: bool = True) -> None:
        self.include_tilts = bool(include_tilts)
        self.kind = "R" if self.include_tilts else "W"
        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.g15_coef_: float = 0.0
        self.label_int_coefs_: np.ndarray = np.zeros(4, dtype=float)
        self.label_tilt_coefs_: np.ndarray = np.zeros(4, dtype=float)
        self._theta_scaled_: np.ndarray = np.zeros(0, dtype=float)
        self._fitted: bool = False

    def _build_Z(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        if not design.has_labels or design.X_label_diff is None:
            raise ValueError("F1WinModel requires labels in DraftDesign")
        g_k = np.asarray(g15, dtype=float) / G15_SCALE
        cols = [
            np.ones(design.n_games),
            design.elo_diff / ELO_SCALE,
            g_k,
            design.X_label_diff,
        ]
        if self.include_tilts:
            cols.append(design.label_tilt_matrix(g15))
        return np.column_stack(cols)

    def fit(
        self, design: DraftDesign, g15: np.ndarray, y_win: np.ndarray
    ) -> F1WinModel:
        Z = self._build_Z(design, g15)
        theta = _fit_logistic_ridge(Z, y_win, np.zeros(Z.shape[1], dtype=float))
        self._theta_scaled_ = theta.copy()
        self.intercept_ = float(theta[0])
        self.elo_coef_ = float(theta[1]) / ELO_SCALE
        self.g15_coef_ = float(theta[2])
        self.label_int_coefs_ = theta[3:7].copy()
        self.label_tilt_coefs_ = (
            theta[7:11].copy() if self.include_tilts else np.zeros(4, dtype=float)
        )
        self._fitted = True
        return self

    def predict_logit(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        Z = self._build_Z(design, g15)
        return Z @ self._theta_scaled_

    def predict(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logit(design, g15))

    def tilt_cluster_ci(
        self,
        design: DraftDesign,
        g15: np.ndarray,
        y_win: np.ndarray,
        series_ids: Sequence[Any] | np.ndarray,
        *,
        term_index: int = 1,
        z_crit: float = 1.959963984540054,
    ) -> dict[str, float]:
        """Series-clustered sandwich 95% CI for F1's ``term_index`` tilt coefficient.

        Default ``term_index = 1`` corresponds to ``engage`` (H2).
        """
        if not self._fitted or not self.include_tilts:
            raise RuntimeError("F1WinModel must be fitted with include_tilts=True")
        Z = self._build_Z(design, g15)
        y = np.asarray(y_win, dtype=float)
        p = _sigmoid(Z @ self._theta_scaled_)
        w = np.maximum(p * (1.0 - p), 1e-12)
        H = Z.T @ (w[:, None] * Z)

        # Series-clustered meat: sum_s (sum_{g in s} score_g) (sum_{g in s} score_g)^T
        scores = (y - p)[:, None] * Z
        s_arr = np.asarray(series_ids)
        _, inv = np.unique(s_arr, return_inverse=True)
        n_s = int(inv.max()) + 1
        cluster_scores = np.zeros((n_s, Z.shape[1]), dtype=float)
        np.add.at(cluster_scores, inv, scores)
        meat = cluster_scores.T @ cluster_scores
        # Finite-cluster adjustment n_s / (n_s - 1)
        adj = n_s / max(n_s - 1, 1)
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            H_inv = np.linalg.pinv(H)
        cov = adj * (H_inv @ meat @ H_inv)

        col_idx = 7 + int(term_index)
        est = float(self._theta_scaled_[col_idx])
        se = float(math.sqrt(max(cov[col_idx, col_idx], 0.0)))
        return {
            "estimate": est,
            "se": se,
            "ci_low": est - z_crit * se,
            "ci_high": est + z_crit * se,
        }


class F2WinModel:
    """F2-R/W: F0 + champion intercept columns (ridge) + optional champion slope index."""

    family: str = "F2"

    def __init__(
        self,
        *,
        penalty: float = 30.0,
        slope_penalty: float = 300.0,
        include_slope: bool = True,
    ) -> None:
        if penalty < 0.0 or math.isnan(penalty):
            raise ValueError(f"penalty must be >= 0 (or inf), got {penalty}")
        if slope_penalty < 0.0 or math.isnan(slope_penalty):
            raise ValueError(f"slope_penalty must be >= 0 (or inf), got {slope_penalty}")
        self.penalty = float(penalty)
        self.slope_penalty = float(slope_penalty)
        self.include_slope = bool(include_slope)
        self.kind = "R" if self.include_slope else "W"

        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.g15_coef_: float = 0.0
        self.champ_int_coefs_: np.ndarray = np.zeros(0, dtype=float)
        self.champ_slope_coefs_: np.ndarray = np.zeros(0, dtype=float)
        self._fitted: bool = False

    def fit(
        self, design: DraftDesign, g15: np.ndarray, y_win: np.ndarray
    ) -> F2WinModel:
        g_k = np.asarray(g15, dtype=float) / G15_SCALE
        n_c = design.n_champs
        use_int = not math.isinf(self.penalty)
        use_slope = self.include_slope and (not math.isinf(self.slope_penalty))

        cols = [np.ones(design.n_games), design.elo_diff / ELO_SCALE, g_k]
        pens = [np.zeros(3, dtype=float)]
        if use_int:
            cols.append(design.X_champ_diff)
            pens.append(np.full(n_c, self.penalty, dtype=float))
        if use_slope:
            cols.append(design.champ_slope_matrix(g15))
            pens.append(np.full(n_c, self.slope_penalty, dtype=float))

        Z = np.column_stack(cols)
        pen_vec = np.concatenate(pens)
        theta = _fit_logistic_ridge(Z, y_win, pen_vec)

        self.intercept_ = float(theta[0])
        self.elo_coef_ = float(theta[1]) / ELO_SCALE
        self.g15_coef_ = float(theta[2])
        offset = 3
        if use_int:
            self.champ_int_coefs_ = theta[offset : offset + n_c].copy()
            offset += n_c
        else:
            self.champ_int_coefs_ = np.zeros(n_c, dtype=float)
        if use_slope:
            self.champ_slope_coefs_ = theta[offset : offset + n_c].copy()
        else:
            self.champ_slope_coefs_ = np.zeros(n_c, dtype=float)
        self._fitted = True
        return self

    def predict_logit(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        g_k = np.asarray(g15, dtype=float) / G15_SCALE
        eta = (
            self.intercept_
            + self.elo_coef_ * design.elo_diff
            + self.g15_coef_ * g_k
            + design.X_champ_diff @ self.champ_int_coefs_
        )
        if self.include_slope:
            eta = eta + design.champ_slope_matrix(g15) @ self.champ_slope_coefs_
        return eta

    def predict(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logit(design, g15))


class F3WinModel:
    """F3-W: F2's intercept part + low-rank synergy and counter terms; no tilts."""

    family: str = "F3"
    kind: str = "W"

    def __init__(
        self,
        *,
        rank: int = 1,
        interaction_penalty: float = 30.0,
        main_penalty: float = 30.0,
        min_picks: int = DEFAULT_F3_MIN_PICKS,
        init_seed: int = 20261229,
        init_scale: float = 0.05,
    ) -> None:
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if interaction_penalty < 0.0 or main_penalty < 0.0:
            raise ValueError("Penalties must be >= 0")
        self.rank = int(rank)
        self.interaction_penalty = float(interaction_penalty)
        self.main_penalty = float(main_penalty)
        self.min_picks = int(min_picks)
        self.init_seed = int(init_seed)
        self.init_scale = float(init_scale)

        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.g15_coef_: float = 0.0
        self.champ_int_coefs_: np.ndarray = np.zeros(0, dtype=float)
        self.eligible_mask_: np.ndarray = np.zeros(0, dtype=bool)
        self.W_: np.ndarray = np.zeros((0, 1), dtype=float)
        self.P_: np.ndarray = np.zeros((0, 1), dtype=float)
        self.Q_: np.ndarray = np.zeros((0, 1), dtype=float)
        self._fitted: bool = False

    def fit(
        self, design: DraftDesign, g15: np.ndarray, y_win: np.ndarray
    ) -> F3WinModel:
        y = np.asarray(y_win, dtype=float)
        g_k = np.asarray(g15, dtype=float) / G15_SCALE
        n_c = design.n_champs
        k = self.rank

        f2 = F2WinModel(penalty=self.main_penalty, include_slope=False).fit(design, g15, y)
        eligible = design.pick_counts() >= self.min_picks
        m = int(eligible.sum())
        self.eligible_mask_ = eligible

        if m == 0 or math.isinf(self.interaction_penalty):
            self.intercept_ = f2.intercept_
            self.elo_coef_ = f2.elo_coef_
            self.g15_coef_ = f2.g15_coef_
            self.champ_int_coefs_ = f2.champ_int_coefs_.copy()
            self.W_ = np.zeros((n_c, k), dtype=float)
            self.P_ = np.zeros((n_c, k), dtype=float)
            self.Q_ = np.zeros((n_c, k), dtype=float)
            self._fitted = True
            return self

        B_e = design.blue_picks[:, eligible]
        R_e = design.red_picks[:, eligible]
        Z_lin = np.column_stack(
            [np.ones(design.n_games), design.elo_diff / ELO_SCALE, g_k, design.X_champ_diff]
        )
        n_lin = Z_lin.shape[1]
        pen_lin = np.concatenate(
            [np.zeros(3, dtype=float), np.full(n_c, self.main_penalty, dtype=float)]
        )
        lam_int = self.interaction_penalty

        col_curv_lin = 0.25 * np.sum(Z_lin * Z_lin, axis=0)
        scale_lin = 1.0 / np.sqrt(np.maximum(col_curv_lin + pen_lin, 1.0))
        scale_vec = 1.0 / math.sqrt(max(lam_int, 1.0))

        rng = np.random.default_rng(self.init_seed)
        x0_lin = np.concatenate(
            [
                np.array([f2.intercept_, f2.elo_coef_ * ELO_SCALE, f2.g15_coef_]),
                f2.champ_int_coefs_,
            ]
        )
        x0_vec = rng.normal(0.0, self.init_scale, size=3 * m * k)
        u0 = np.concatenate([x0_lin / scale_lin, x0_vec / scale_vec])

        def obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
            lin = u[:n_lin] * scale_lin
            vec = u[n_lin:] * scale_vec
            W = vec[: m * k].reshape(m, k)
            P = vec[m * k : 2 * m * k].reshape(m, k)
            Q = vec[2 * m * k :].reshape(m, k)

            eta_lin = Z_lin @ lin
            eta_int, _ = _interaction_term_and_grads(B_e, R_e, W, P, Q)
            eta = eta_lin + eta_int

            loss = (
                float(np.sum(np.logaddexp(0.0, eta) - y * eta))
                + 0.5 * float(np.sum(pen_lin * (lin ** 2)))
                + 0.5 * lam_int * float(np.dot(vec, vec))
            )
            diff = _sigmoid(eta) - y
            _, grads = _interaction_term_and_grads(B_e, R_e, W, P, Q, d_loss_d_pred=diff)
            assert grads is not None
            dW, dP, dQ = grads
            grad_lin = (Z_lin.T @ diff + pen_lin * lin) * scale_lin
            grad_vec = (
                np.concatenate([dW.ravel(), dP.ravel(), dQ.ravel()]) + lam_int * vec
            ) * scale_vec
            return loss, np.concatenate([grad_lin, grad_vec])

        res = optimize.minimize(
            obj_and_grad,
            x0=u0,
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1e-7, "ftol": 1e-11, "maxiter": 400},
        )
        lin_hat = res.x[:n_lin] * scale_lin
        vec_hat = res.x[n_lin:] * scale_vec

        self.intercept_ = float(lin_hat[0])
        self.elo_coef_ = float(lin_hat[1]) / ELO_SCALE
        self.g15_coef_ = float(lin_hat[2])
        self.champ_int_coefs_ = lin_hat[3:].copy()

        self.W_ = np.zeros((n_c, k), dtype=float)
        self.P_ = np.zeros((n_c, k), dtype=float)
        self.Q_ = np.zeros((n_c, k), dtype=float)
        self.W_[eligible] = vec_hat[: m * k].reshape(m, k)
        self.P_[eligible] = vec_hat[m * k : 2 * m * k].reshape(m, k)
        self.Q_[eligible] = vec_hat[2 * m * k :].reshape(m, k)
        self._fitted = True
        return self

    def predict_logit(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        g_k = np.asarray(g15, dtype=float) / G15_SCALE
        eta = (
            self.intercept_
            + self.elo_coef_ * design.elo_diff
            + self.g15_coef_ * g_k
            + design.X_champ_diff @ self.champ_int_coefs_
        )
        if int(self.eligible_mask_.sum()) > 0:
            inter, _ = _interaction_term_and_grads(
                design.blue_picks[:, self.eligible_mask_],
                design.red_picks[:, self.eligible_mask_],
                self.W_[self.eligible_mask_],
                self.P_[self.eligible_mask_],
                self.Q_[self.eligible_mask_],
            )
            eta = eta + inter
        return eta

    def predict(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logit(design, g15))

    def pair_effects(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(synergy_matrix, counter_matrix)`` in logit units."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before pair_effects()")
        syn = self.W_ @ self.W_.T
        np.fill_diagonal(syn, 0.0)
        cnt = self.P_ @ self.Q_.T - self.Q_ @ self.P_.T
        np.fill_diagonal(cnt, 0.0)
        return syn, cnt


class F4WinModel:
    """F4-R/W: F1 unpenalized label terms + F2 ridge champion intercepts & slopes."""

    family: str = "F4"

    def __init__(
        self,
        *,
        penalty: float = 30.0,
        slope_penalty: float = 300.0,
        include_slope: bool = True,
    ) -> None:
        if penalty < 0.0 or math.isnan(penalty):
            raise ValueError(f"penalty must be >= 0 (or inf), got {penalty}")
        if slope_penalty < 0.0 or math.isnan(slope_penalty):
            raise ValueError(f"slope_penalty must be >= 0 (or inf), got {slope_penalty}")
        self.penalty = float(penalty)
        self.slope_penalty = float(slope_penalty)
        self.include_slope = bool(include_slope)
        self.kind = "R" if self.include_slope else "W"

        self.intercept_: float = 0.0
        self.elo_coef_: float = 0.0
        self.g15_coef_: float = 0.0
        self.label_int_coefs_: np.ndarray = np.zeros(4, dtype=float)
        self.label_tilt_coefs_: np.ndarray = np.zeros(4, dtype=float)
        self.champ_int_coefs_: np.ndarray = np.zeros(0, dtype=float)
        self.champ_slope_coefs_: np.ndarray = np.zeros(0, dtype=float)
        self.total_champ_slope_effects_: np.ndarray = np.zeros(0, dtype=float)
        self._fitted: bool = False

    def fit(
        self, design: DraftDesign, g15: np.ndarray, y_win: np.ndarray
    ) -> F4WinModel:
        if not design.has_labels or design.X_label_diff is None or design.champ_label_matrix is None:
            raise ValueError("F4WinModel requires labels in DraftDesign")
        g_k = np.asarray(g15, dtype=float) / G15_SCALE
        n_c = design.n_champs

        use_champ_int = not math.isinf(self.penalty)
        use_champ_slope = self.include_slope and (not math.isinf(self.slope_penalty))

        cols = [
            np.ones(design.n_games),
            design.elo_diff / ELO_SCALE,
            g_k,
            design.X_label_diff,
        ]
        pens = [np.zeros(7, dtype=float)]
        if self.include_slope:
            cols.append(design.label_tilt_matrix(g15))
            pens.append(np.zeros(4, dtype=float))
        if use_champ_int:
            cols.append(design.X_champ_diff)
            pens.append(np.full(n_c, self.penalty, dtype=float))
        if use_champ_slope:
            cols.append(design.champ_slope_matrix(g15))
            pens.append(np.full(n_c, self.slope_penalty, dtype=float))

        Z = np.column_stack(cols)
        pen_vec = np.concatenate(pens)
        theta = _fit_logistic_ridge(Z, y_win, pen_vec)

        self.intercept_ = float(theta[0])
        self.elo_coef_ = float(theta[1]) / ELO_SCALE
        self.g15_coef_ = float(theta[2])
        self.label_int_coefs_ = theta[3:7].copy()
        offset = 7
        if self.include_slope:
            self.label_tilt_coefs_ = theta[offset : offset + 4].copy()
            offset += 4
        else:
            self.label_tilt_coefs_ = np.zeros(4, dtype=float)
        if use_champ_int:
            self.champ_int_coefs_ = theta[offset : offset + n_c].copy()
            offset += n_c
        else:
            self.champ_int_coefs_ = np.zeros(n_c, dtype=float)
        if use_champ_slope:
            self.champ_slope_coefs_ = theta[offset : offset + n_c].copy()
        else:
            self.champ_slope_coefs_ = np.zeros(n_c, dtype=float)

        self.total_champ_slope_effects_ = (
            (design.champ_label_matrix @ self.label_tilt_coefs_[:3]) / 5.0
            + self.champ_slope_coefs_
        )
        self._fitted = True
        return self

    def predict_logit(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict()")
        if design.X_label_diff is None:
            raise ValueError("F4WinModel requires labels in DraftDesign")
        g_k = np.asarray(g15, dtype=float) / G15_SCALE
        eta = (
            self.intercept_
            + self.elo_coef_ * design.elo_diff
            + self.g15_coef_ * g_k
            + design.X_label_diff @ self.label_int_coefs_
            + design.X_champ_diff @ self.champ_int_coefs_
        )
        if self.include_slope:
            eta = (
                eta
                + design.label_tilt_matrix(g15) @ self.label_tilt_coefs_
                + design.champ_slope_matrix(g15) @ self.champ_slope_coefs_
            )
        return eta

    def predict(self, design: DraftDesign, g15: np.ndarray) -> np.ndarray:
        return _sigmoid(self.predict_logit(design, g15))


# ---------------------------------------------------------------------------
# Inner-split penalty tuning helpers (reused by C0, B4, and B5)
# ---------------------------------------------------------------------------


def tune_and_fit_location(
    family: str,
    design_inner_train: DraftDesign,
    y_inner_train: np.ndarray,
    design_val: DraftDesign,
    y_val: np.ndarray,
    design_full_train: DraftDesign,
    y_full_train: np.ndarray,
    *,
    penalty_grid: Sequence[float] = DEFAULT_PENALTY_GRID,
    f3_ranks: Sequence[int] = DEFAULT_F3_RANKS,
    f3_penalty_grid: Sequence[float] = DEFAULT_F3_PENALTY_GRID,
    f3_min_picks: int = DEFAULT_F3_MIN_PICKS,
    f3_main_penalty: float | None = None,
    seed: int = 20261229,
) -> tuple[Any, dict[str, Any]]:
    """Tune penalties on ``(inner_train -> val)`` by CRPS, then refit on ``full_train``."""
    fam = family.upper()
    if fam == "F0":
        m_val = F0LocationModel().fit(design_inner_train, y_inner_train)
        mu_v, sig_v = m_val.predict(design_val)
        val_loss = crps_normal(y_val, mu_v, sig_v)
        m_full = F0LocationModel().fit(design_full_train, y_full_train)
        return m_full, {"val_loss": val_loss}

    if fam == "F1":
        m_val = F1LocationModel().fit(design_inner_train, y_inner_train)
        mu_v, sig_v = m_val.predict(design_val)
        val_loss = crps_normal(y_val, mu_v, sig_v)
        m_full = F1LocationModel().fit(design_full_train, y_full_train)
        return m_full, {"val_loss": val_loss}

    if fam in ("F2", "F4"):
        cls = F2LocationModel if fam == "F2" else F4LocationModel
        best_lam = float(penalty_grid[0])
        best_val = math.inf
        grid_losses: dict[float, float] = {}
        for lam in penalty_grid:
            m = cls(penalty=float(lam)).fit(design_inner_train, y_inner_train)
            mu_v, sig_v = m.predict(design_val)
            loss_v = crps_normal(y_val, mu_v, sig_v)
            grid_losses[float(lam)] = loss_v
            if loss_v < best_val:
                best_val = loss_v
                best_lam = float(lam)
        m_full = cls(penalty=best_lam).fit(design_full_train, y_full_train)
        return m_full, {
            "best_penalty": best_lam,
            "val_loss": best_val,
            "grid_losses": grid_losses,
        }

    if fam == "F3":
        if f3_main_penalty is None:
            _, f2_info = tune_and_fit_location(
                "F2",
                design_inner_train,
                y_inner_train,
                design_val,
                y_val,
                design_full_train,
                y_full_train,
                penalty_grid=penalty_grid,
            )
            main_lam = float(f2_info["best_penalty"])
        else:
            main_lam = float(f3_main_penalty)

        best_rank = int(f3_ranks[0])
        best_lam = float(f3_penalty_grid[0])
        best_val = math.inf
        grid_losses_f3: dict[str, float] = {}
        for rank in f3_ranks:
            for lam in f3_penalty_grid:
                m = F3LocationModel(
                    rank=int(rank),
                    interaction_penalty=float(lam),
                    main_penalty=main_lam,
                    min_picks=f3_min_picks,
                    init_seed=seed,
                ).fit(design_inner_train, y_inner_train)
                mu_v, sig_v = m.predict(design_val)
                loss_v = crps_normal(y_val, mu_v, sig_v)
                grid_losses_f3[f"r{rank}_l{lam:g}"] = loss_v
                if loss_v < best_val:
                    best_val = loss_v
                    best_rank = int(rank)
                    best_lam = float(lam)
        m_full = F3LocationModel(
            rank=best_rank,
            interaction_penalty=best_lam,
            main_penalty=main_lam,
            min_picks=f3_min_picks,
            init_seed=seed,
        ).fit(design_full_train, y_full_train)
        return m_full, {
            "best_rank": best_rank,
            "best_penalty": best_lam,
            "main_penalty": main_lam,
            "val_loss": best_val,
            "grid_losses": grid_losses_f3,
        }

    raise ValueError(f"Unsupported location family {family!r}")


def tune_and_fit_spread(
    family: str,
    design_inner_train: DraftDesign,
    y_inner_train: np.ndarray,
    design_val: DraftDesign,
    y_val: np.ndarray,
    design_full_train: DraftDesign,
    y_full_train: np.ndarray,
    *,
    penalty_grid: Sequence[float] = DEFAULT_PENALTY_GRID,
) -> tuple[Any, dict[str, Any]]:
    """Tune spread model on ``(inner_train -> val)`` by CRPS, then refit on ``full_train``."""
    fam = family.upper()
    if fam == "F0":
        m_val = F0SpreadModel().fit(design_inner_train, y_inner_train)
        mu_v, sig_v = m_val.predict(design_val)
        val_loss = crps_normal(y_val, mu_v, sig_v)
        m_full = F0SpreadModel().fit(design_full_train, y_full_train)
        return m_full, {"val_loss": val_loss}

    if fam == "F1":
        m_val = F1SpreadModel().fit(design_inner_train, y_inner_train)
        mu_v, sig_v = m_val.predict(design_val)
        val_loss = crps_normal(y_val, mu_v, sig_v)
        m_full = F1SpreadModel().fit(design_full_train, y_full_train)
        return m_full, {"val_loss": val_loss}

    if fam == "F2":
        best_lam = float(penalty_grid[0])
        best_val = math.inf
        grid_losses: dict[float, float] = {}
        for lam in penalty_grid:
            m = F2SpreadModel(penalty=float(lam)).fit(design_inner_train, y_inner_train)
            mu_v, sig_v = m.predict(design_val)
            loss_v = crps_normal(y_val, mu_v, sig_v)
            grid_losses[float(lam)] = loss_v
            if loss_v < best_val:
                best_val = loss_v
                best_lam = float(lam)
        m_full = F2SpreadModel(penalty=best_lam).fit(design_full_train, y_full_train)
        return m_full, {
            "best_penalty": best_lam,
            "val_loss": best_val,
            "grid_losses": grid_losses,
        }

    raise ValueError(f"Unsupported spread family {family!r} (only F0, F1, F2 fitted for S)")


def tune_and_fit_win(
    family: str,
    design_inner_train: DraftDesign,
    g15_inner_train: np.ndarray,
    y_inner_train: np.ndarray,
    design_val: DraftDesign,
    g15_val: np.ndarray,
    y_val: np.ndarray,
    design_full_train: DraftDesign,
    g15_full_train: np.ndarray,
    y_full_train: np.ndarray,
    *,
    include_slope: bool = True,
    penalty_grid: Sequence[float] = DEFAULT_PENALTY_GRID,
    slope_penalty_grid: Sequence[float] = DEFAULT_SLOPE_PENALTY_GRID,
    f3_ranks: Sequence[int] = DEFAULT_F3_RANKS,
    f3_penalty_grid: Sequence[float] = DEFAULT_F3_PENALTY_GRID,
    f3_min_picks: int = DEFAULT_F3_MIN_PICKS,
    f3_main_penalty: float | None = None,
    int_penalty_override: float | None = None,
    seed: int = 20261229,
) -> tuple[Any, dict[str, Any]]:
    """Tune win model on ``(inner_train -> val)`` by log loss, then refit on ``full_train``."""
    fam = family.upper()
    if fam == "F0":
        m_val = F0WinModel().fit(design_inner_train, g15_inner_train, y_inner_train)
        val_loss = log_loss(y_val, m_val.predict(design_val, g15_val))
        m_full = F0WinModel().fit(design_full_train, g15_full_train, y_full_train)
        return m_full, {"val_loss": val_loss}

    if fam == "F1":
        m_val = F1WinModel(include_tilts=include_slope).fit(
            design_inner_train, g15_inner_train, y_inner_train
        )
        val_loss = log_loss(y_val, m_val.predict(design_val, g15_val))
        m_full = F1WinModel(include_tilts=include_slope).fit(
            design_full_train, g15_full_train, y_full_train
        )
        return m_full, {"val_loss": val_loss}

    if fam in ("F2", "F4"):
        cls = F2WinModel if fam == "F2" else F4WinModel
        # Stage 1: tune intercept penalty (without champion slope index)
        if int_penalty_override is None:
            best_int_lam = float(penalty_grid[0])
            best_int_val = math.inf
            int_grid_losses: dict[float, float] = {}
            for lam in penalty_grid:
                m = cls(penalty=float(lam), include_slope=False).fit(
                    design_inner_train, g15_inner_train, y_inner_train
                )
                loss_v = log_loss(y_val, m.predict(design_val, g15_val))
                int_grid_losses[float(lam)] = loss_v
                if loss_v < best_int_val:
                    best_int_val = loss_v
                    best_int_lam = float(lam)
        else:
            best_int_lam = float(int_penalty_override)
            m_tmp = cls(penalty=best_int_lam, include_slope=False).fit(
                design_inner_train, g15_inner_train, y_inner_train
            )
            best_int_val = log_loss(y_val, m_tmp.predict(design_val, g15_val))
            int_grid_losses = {best_int_lam: best_int_val}

        if not include_slope:
            m_full = cls(penalty=best_int_lam, include_slope=False).fit(
                design_full_train, g15_full_train, y_full_train
            )
            return m_full, {
                "best_penalty": best_int_lam,
                "val_loss": best_int_val,
                "grid_losses": int_grid_losses,
            }

        # Stage 2: tune heavier slope penalty holding best_int_lam fixed
        best_slope_lam = float(slope_penalty_grid[0])
        best_slope_val = math.inf
        slope_grid_losses: dict[float, float] = {}
        for s_lam in slope_penalty_grid:
            m = cls(
                penalty=best_int_lam,
                slope_penalty=float(s_lam),
                include_slope=True,
            ).fit(design_inner_train, g15_inner_train, y_inner_train)
            loss_v = log_loss(y_val, m.predict(design_val, g15_val))
            slope_grid_losses[float(s_lam)] = loss_v
            if loss_v < best_slope_val:
                best_slope_val = loss_v
                best_slope_lam = float(s_lam)

        m_full = cls(
            penalty=best_int_lam,
            slope_penalty=best_slope_lam,
            include_slope=True,
        ).fit(design_full_train, g15_full_train, y_full_train)
        return m_full, {
            "best_penalty": best_int_lam,
            "best_slope_penalty": best_slope_lam,
            "val_loss": best_slope_val,
            "int_val_loss": best_int_val,
            "int_grid_losses": int_grid_losses,
            "slope_grid_losses": slope_grid_losses,
        }

    if fam == "F3":
        if f3_main_penalty is None:
            _, f2_info = tune_and_fit_win(
                "F2",
                design_inner_train,
                g15_inner_train,
                y_inner_train,
                design_val,
                g15_val,
                y_val,
                design_full_train,
                g15_full_train,
                y_full_train,
                include_slope=False,
                penalty_grid=penalty_grid,
            )
            main_lam = float(f2_info["best_penalty"])
        else:
            main_lam = float(f3_main_penalty)

        best_rank = int(f3_ranks[0])
        best_lam = float(f3_penalty_grid[0])
        best_val = math.inf
        grid_losses_f3: dict[str, float] = {}
        for rank in f3_ranks:
            for lam in f3_penalty_grid:
                m = F3WinModel(
                    rank=int(rank),
                    interaction_penalty=float(lam),
                    main_penalty=main_lam,
                    min_picks=f3_min_picks,
                    init_seed=seed,
                ).fit(design_inner_train, g15_inner_train, y_inner_train)
                loss_v = log_loss(y_val, m.predict(design_val, g15_val))
                grid_losses_f3[f"r{rank}_l{lam:g}"] = loss_v
                if loss_v < best_val:
                    best_val = loss_v
                    best_rank = int(rank)
                    best_lam = float(lam)

        m_full = F3WinModel(
            rank=best_rank,
            interaction_penalty=best_lam,
            main_penalty=main_lam,
            min_picks=f3_min_picks,
            init_seed=seed,
        ).fit(design_full_train, g15_full_train, y_full_train)
        return m_full, {
            "best_rank": best_rank,
            "best_penalty": best_lam,
            "main_penalty": main_lam,
            "val_loss": best_val,
            "grid_losses": grid_losses_f3,
        }

    raise ValueError(f"Unsupported win family {family!r}")
