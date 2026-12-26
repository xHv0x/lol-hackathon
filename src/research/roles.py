"""F2 realized-role inference from GRID LoL event feeds.

All role-inference logic lives here so it can be unit-tested on synthetic data
(src/research/test_roles.py), explored interactively in the F2 PyCharm notebook
(research/F2_roles/F2_roles.ipynb), and later wired into src/build_tables.py
once the owner approves the agreement results.

Signals available in the GRID feed (verified across 2025-2026 feeds):
    - Summoner spells (Smite, Flash, etc.) are NOT present in the GRID feed.
    - Jungle companion items (Gustwalker Hatchling, Scorchclaw Pup, Mosstomper
      Seedling) are present in player inventory and purchase events.
    - Support items (World Atlas, Runic Compass, Bounty of Worlds, Celestial
      Opposition, Dream Maker, Bloodsong, Solstice Sleigh, Zaz'Zak's Realmspike,
      Support Quest) are present in player inventory and purchase events.
    - Early-game player positions (x, y on Summoner's Rift) are present in
      seriesState snapshots throughout the laning phase (minutes 2-10).
    - Early minion kills (unitKills) and gold (totalMoneyEarned) distinguish
      farmed laners/ADC from low-CS supports.
    - Epic monster / Scuttler kills provide a secondary jungler check.
    - Each player's leave-one-game-out modal role across their other games
      resolves lane swaps and sparse-position games.
    - Team constraint: exactly one player per role (TOP, JUNGLE, MID, BOT,
      SUPPORT) per team, solved via the Hungarian algorithm.

Data license rule:
    Caches written under ``derived/research/F2/`` are git-ignored.
    Committed summaries contain aggregate counts, rates, and distributions only.
"""

from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.build_tables import DEFAULT_DATA_DIR, _iter_envelopes, _read_csv
from src.research.splits import GAME_KEY_COLS, map_league_group

ROLES: tuple[str, ...] = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
ROLE_TO_IDX: dict[str, int] = {role: idx for idx, role in enumerate(ROLES)}

# Early-game laning window (seconds): after initial invades/leashes, before mid-game rotations.
EARLY_POS_MIN_SECONDS = 120
EARLY_POS_MAX_SECONDS = 600
EARLY_CS_MAX_SECONDS = 900

# Known GRID item UUIDs (stable even when partial updates omit item names).
JUNGLE_ITEM_IDS: frozenset[str] = frozenset(
    {
        "7dfff6bf-3991-31c7-8d03-ac1479e04fc0",  # Gustwalker Hatchling
        "f975fcff-86ab-31e6-bb43-b5ec53efa56b",  # Scorchclaw Pup
        "6fd14095-8c6b-3e1c-a021-e62f77761f3e",  # Mosstomper Seedling
    }
)
JUNGLE_ITEM_NAME_PATTERNS: tuple[str, ...] = (
    "gustwalker",
    "scorchclaw",
    "mosstomper",
)

SUPPORT_ITEM_IDS: frozenset[str] = frozenset(
    {
        "8ab7ac32-702d-3c63-8dea-be07300d075e",  # World Atlas
        "ee2268e2-eb71-39bf-9d20-68a4a1b08f22",  # Runic Compass
        "5d786793-d0bd-35a1-a5f6-d70b4d58ce3c",  # Celestial Opposition
        "00de0c4a-271f-36c2-9fb6-0d1dce3b0fe3",  # Dream Maker
        "54139970-56a4-3838-bff6-c2a793b37a46",  # Bloodsong
        "e02bb101-242e-3ddb-aeaa-95be49890f8a",  # Solstice Sleigh
        "d0912367-9c08-3e58-a834-3b74ba346d76",  # Zaz'Zak's Realmspike
        "aa413d5f-2864-3cab-8085-79ac8f370408",  # Support Quest / Reward
    }
)
SUPPORT_ITEM_NAME_PATTERNS: tuple[str, ...] = (
    "world atlas",
    "runic compass",
    "bounty of worlds",
    "celestial opposition",
    "dream maker",
    "bloodsong",
    "solstice sleigh",
    "zaz'zak",
    "support quest",
)

EPIC_JUNGLE_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "player-completed-slayRiftScuttlerBot",
        "player-completed-slayRiftScuttlerTop",
        "player-completed-slayDragon",
        "player-completed-slayVoidGrub",
        "player-completed-slayRiftHerald",
        "player-completed-slayBaron",
    }
)


# ---------------------------------------------------------------------------
# Pure item & position classifiers
# ---------------------------------------------------------------------------


def is_jungle_item(item_id: str | None, item_name: str | None) -> bool:
    """Return True if an item ID or name identifies a jungle companion item."""
    if item_id and str(item_id) in JUNGLE_ITEM_IDS:
        return True
    if item_name:
        low = str(item_name).lower()
        return any(pat in low for pat in JUNGLE_ITEM_NAME_PATTERNS)
    return False


def is_support_item(item_id: str | None, item_name: str | None) -> bool:
    """Return True if an item ID or name identifies a support quest item."""
    if item_id and str(item_id) in SUPPORT_ITEM_IDS:
        return True
    if item_name:
        low = str(item_name).lower()
        return any(pat in low for pat in SUPPORT_ITEM_NAME_PATTERNS)
    return False


def classify_position_zone(x: float | None, y: float | None) -> str | None:
    """Classify a Summoner's Rift (x, y) coordinate into TOP, MID, BOT, JUNGLE, or None (base).

    Summoner's Rift coordinates run roughly [0, 15000] x [0, 15000]:
        - Blue fountain / base: bottom-left (x < 2500 and y < 2500) -> excluded (None)
        - Red fountain / base: top-right (x > 12300 and y > 12300) -> excluded (None)
        - Top lane: L-shaped upper-left strip along x < 4200 (y > 4000) or y > 10600 (x < 10800)
        - Bot lane: L-shaped lower-right strip along y < 4200 (x > 4000) or x > 10600 (y < 10800)
        - Mid lane: central diagonal |x - y| < 2000 between bases (3000 <= (x + y)/2 <= 11800)
        - Jungle: all remaining interior coordinates outside bases
    """
    if x is None or y is None:
        return None
    try:
        xf = float(x)
        yf = float(y)
    except (TypeError, ValueError):
        return None
    if math.isnan(xf) or math.isnan(yf):
        return None
    # Exclude fountains / bases
    if (xf < 2500.0 and yf < 2500.0) or (xf > 12300.0 and yf > 12300.0):
        return None
    # Top lane L-strip (outer left/top border + top-left corner)
    if (xf < 2800.0 and yf > 4000.0) or (yf > 12000.0 and xf < 10800.0) or (xf < 4500.0 and yf > 10500.0):
        return "TOP"
    # Bot lane L-strip (outer bottom/right border + bottom-right corner)
    if (yf < 2800.0 and xf > 4000.0) or (xf > 12000.0 and yf < 10800.0) or (xf > 10500.0 and yf < 4500.0):
        return "BOT"
    # Mid lane diagonal
    mid_diag = 0.5 * (xf + yf)
    if abs(xf - yf) < 2000.0 and 3000.0 <= mid_diag <= 11800.0:
        return "MID"
    return "JUNGLE"


# ---------------------------------------------------------------------------
# Hungarian 1-per-role team assignment
# ---------------------------------------------------------------------------


def _select_five_active_indices(team_df: pd.DataFrame) -> list[int]:
    """Return the positional indices (0..len-1) of the 5 players who played the game.

    In rare games with 6 roster rows on a team (e.g. an inactive substitute),
    prefer ``participation_status == 'active'``, then ``observed_in_feed == True``,
    then more early position readings and higher early gold.
    """
    n = len(team_df)
    if n <= 5:
        return list(range(n))

    scored: list[tuple[tuple[int, int, int, float], int]] = []
    for pos_idx, (_, row) in enumerate(team_df.iterrows()):
        is_active = 1 if str(row.get("participation_status", "active")).lower() == "active" else 0
        is_obs = 1 if bool(row.get("observed_in_feed", True)) else 0
        n_pos = int(row.get("n_early_pos", 0) or 0)
        gold = float(row.get("early_gold", 0.0) or 0.0)
        scored.append(((is_active, is_obs, n_pos, gold), pos_idx))
    scored.sort(key=lambda item: item[0], reverse=True)
    return sorted(idx for _, idx in scored[:5])


def build_team_score_matrix(
    team_df: pd.DataFrame,
    player_priors: dict[str, dict[str, float]] | None = None,
    player_other_games: dict[str, int] | None = None,
    champ_tb_priors: dict[str, tuple[float, int]] | None = None,
    *,
    use_items: bool = True,
    use_positions: bool = True,
    use_cs: bool = True,
    use_prior: bool = True,
    use_champ_tb_prior: bool = True,
    champ_tb_weight: float = 3.5,
) -> np.ndarray:
    """Build an (N, 5) role-affinity matrix for a team's players (columns = ROLES).

    Weights are calibrated so:
        - Clear jungle/support items strongly anchor JUNGLE (+5.0) and SUPPORT (+5.0).
        - Early-game position shares anchor TOP, MID, JUNGLE (+3.0) and BOT/SUPPORT (+2.5).
        - Relative early minion CS separates BOT (high CS) from SUPPORT (lowest CS) and
          helps identify JUNGLE when a jungle item wasn't captured.
        - Leave-one-game-out player role history (+4.0 * reliability * share) resolves
          lane swaps cleanly without overpowering strong in-game item evidence.
        - Leave-one-game-out champion TOP-vs-BOT profile (centered around 0.5, applied
          ONLY to TOP and BOT) breaks lane-swap symmetry when a team swaps >50% of its
          games in a single season, without pulling MID, JUNGLE, or SUPPORT.
    """
    n = len(team_df)
    scores = np.zeros((n, len(ROLES)), dtype=float)
    if n == 0:
        return scores

    # Within-team relative CS (normalized to [0, 1]) for the CS signal
    cs_vals = np.array([float(v) if pd.notna(v) else np.nan for v in team_df.get("early_minion_kills", pd.Series([np.nan] * n))], dtype=float)
    has_cs = np.isfinite(cs_vals) & (cs_vals >= 0)
    if use_cs and has_cs.sum() >= 3 and np.nanmax(cs_vals) > 0:
        cs_ranks = pd.Series(cs_vals).rank(method="average", pct=True).fillna(0.5).to_numpy()
    else:
        cs_ranks = np.full(n, np.nan)

    epic_vals = np.array([float(v) if pd.notna(v) else 0.0 for v in team_df.get("epic_monster_kills", pd.Series([0.0] * n))], dtype=float)
    max_epic = float(np.max(epic_vals)) if len(epic_vals) else 0.0

    for i, (_, row) in enumerate(team_df.iterrows()):
        # 1. Item signals (JUNGLE / SUPPORT)
        if use_items:
            has_jg = bool(row.get("has_jungle_item", False))
            has_sup = bool(row.get("has_support_item", False))
            if has_jg and not has_sup:
                scores[i, ROLE_TO_IDX["JUNGLE"]] += 5.0
                for r in ("TOP", "MID", "BOT", "SUPPORT"):
                    scores[i, ROLE_TO_IDX[r]] -= 3.0
            elif has_sup and not has_jg:
                scores[i, ROLE_TO_IDX["SUPPORT"]] += 5.0
                for r in ("TOP", "JUNGLE", "MID", "BOT"):
                    scores[i, ROLE_TO_IDX[r]] -= 3.0

        # 2. Early-game position shares (minutes 2-10)
        if use_positions and int(row.get("n_early_pos", 0) or 0) > 0:
            p_top = float(row.get("pos_top_share", 0.0) or 0.0)
            p_mid = float(row.get("pos_mid_share", 0.0) or 0.0)
            p_bot = float(row.get("pos_bot_share", 0.0) or 0.0)
            p_jg = float(row.get("pos_jg_share", 0.0) or 0.0)
            scores[i, ROLE_TO_IDX["TOP"]] += 3.0 * p_top
            scores[i, ROLE_TO_IDX["MID"]] += 3.0 * p_mid
            scores[i, ROLE_TO_IDX["JUNGLE"]] += 3.0 * p_jg
            scores[i, ROLE_TO_IDX["BOT"]] += 2.5 * p_bot
            scores[i, ROLE_TO_IDX["SUPPORT"]] += 2.5 * p_bot

        # 3. Relative early minion CS + epic monster kills
        if use_cs and np.isfinite(cs_ranks[i]):
            r_cs = float(cs_ranks[i])  # ~0.2 = lowest CS on team, 1.0 = highest CS
            # Lowest CS strongly favors SUPPORT (and slightly JUNGLE); high CS favors lanes
            scores[i, ROLE_TO_IDX["SUPPORT"]] += 1.5 * (1.0 - r_cs)
            scores[i, ROLE_TO_IDX["BOT"]] += 1.0 * r_cs
            scores[i, ROLE_TO_IDX["TOP"]] += 0.6 * r_cs
            scores[i, ROLE_TO_IDX["MID"]] += 0.6 * r_cs
            if max_epic > 0 and epic_vals[i] > 0:
                scores[i, ROLE_TO_IDX["JUNGLE"]] += 0.8 * (epic_vals[i] / max_epic)

        # 4. Leave-one-game-out player role prior
        # Weight 4.0 resolves 2025 TOP/BOT lane swaps (position max swing ~3.0)
        # while staying well below item evidence (+5.0 / -3.0 = 8.0 swing) so
        # genuine role swaps into/out of JUNGLE or SUPPORT are still caught.
        if use_prior and player_priors is not None:
            pid = str(row.get("player_id", ""))
            prior_dist = player_priors.get(pid)
            other_n = (player_other_games or {}).get(pid, 0)
            if prior_dist and other_n > 0:
                reliability = other_n / (other_n + 1.5)
                for role, share in prior_dist.items():
                    if role in ROLE_TO_IDX:
                        scores[i, ROLE_TO_IDX[role]] += 4.0 * reliability * float(share)

        # 5. Leave-one-game-out champion role profile — used ONLY to separate TOP from BOT.
        # Centered at 0.5 so net contribution across (TOP, BOT) is zero and MID/JUNGLE/SUPPORT
        # are never pulled.
        if use_champ_tb_prior and champ_tb_priors is not None:
            cid = str(row.get("champion_id", ""))
            tb_info = champ_tb_priors.get(cid)
            if tb_info is not None:
                p_top, n_tb = tb_info
                if n_tb > 0:
                    rel_c = n_tb / (n_tb + 3.0)
                    bias = float(p_top) - 0.5  # in [-0.5, +0.5]
                    scores[i, ROLE_TO_IDX["TOP"]] += champ_tb_weight * rel_c * bias
                    scores[i, ROLE_TO_IDX["BOT"]] -= champ_tb_weight * rel_c * bias

    return scores


def _assignment_margins(score_matrix: np.ndarray, row_ind: np.ndarray, col_ind: np.ndarray) -> np.ndarray:
    """For each assigned player, compute the score drop of the best alternative team assignment
    where that player is forbidden from taking their assigned role.
    """
    opt_total = float(score_matrix[row_ind, col_ind].sum())
    margins = np.zeros(len(row_ind), dtype=float)
    for k, (r, c) in enumerate(zip(row_ind, col_ind)):
        alt = score_matrix.copy()
        alt[r, c] = -1e6
        ar, ac = linear_sum_assignment(-alt)
        alt_total = float(alt[ar, ac].sum())
        margins[k] = max(0.0, opt_total - alt_total)
    return margins


def assign_team_roles_hungarian(
    team_df: pd.DataFrame,
    player_priors: dict[str, dict[str, float]] | None = None,
    player_other_games: dict[str, int] | None = None,
    champ_tb_priors: dict[str, tuple[float, int]] | None = None,
    *,
    use_items: bool = True,
    use_positions: bool = True,
    use_cs: bool = True,
    use_prior: bool = True,
    use_champ_tb_prior: bool = True,
    champ_tb_weight: float = 3.5,
) -> pd.DataFrame:
    """Assign each player on a team to a distinct role in ROLES using the Hungarian algorithm.

    Returns a DataFrame indexed like ``team_df`` with columns:
        ``realized_role``, ``role_inference_confidence``, ``assignment_margin``.
    If fewer than 5 players exist, assigns the best distinct subset. If more than 5
    players exist (e.g. an inactive substitute), assigns the 5 active/observed players
    and leaves extra rows as ``None`` / ``NaN``.
    """
    result = pd.DataFrame(
        {
            "realized_role": pd.Series([None] * len(team_df), index=team_df.index, dtype=object),
            "role_inference_confidence": pd.Series([np.nan] * len(team_df), index=team_df.index, dtype=float),
            "assignment_margin": pd.Series([np.nan] * len(team_df), index=team_df.index, dtype=float),
        }
    )
    if len(team_df) == 0:
        return result

    active_pos = _select_five_active_indices(team_df)
    sub = team_df.iloc[active_pos]
    score_matrix = build_team_score_matrix(
        sub,
        player_priors=player_priors,
        player_other_games=player_other_games,
        champ_tb_priors=champ_tb_priors,
        use_items=use_items,
        use_positions=use_positions,
        use_cs=use_cs,
        use_prior=use_prior,
        use_champ_tb_prior=use_champ_tb_prior,
        champ_tb_weight=champ_tb_weight,
    )
    row_ind, col_ind = linear_sum_assignment(-score_matrix)
    margins = _assignment_margins(score_matrix, row_ind, col_ind)

    for k, (r, c) in enumerate(zip(row_ind, col_ind)):
        orig_index = sub.index[r]
        margin = float(margins[k])
        # Map non-negative team-assignment margin smoothly into [0.5, 1.0):
        # margin = 0 -> 0.50 (exact tie), margin = 1.0 -> 0.73, margin = 2.0 -> 0.88, margin >= 4.0 -> 0.98+
        conf = float(1.0 / (1.0 + math.exp(-margin)))
        result.at[orig_index, "realized_role"] = ROLES[c]
        result.at[orig_index, "role_inference_confidence"] = round(conf, 4)
        result.at[orig_index, "assignment_margin"] = round(margin, 4)

    return result


def infer_all_roles(
    signals_df: pd.DataFrame,
    confidence_threshold: float = 0.65,
) -> pd.DataFrame:
    """Run full F2 role inference across all teams and games in ``signals_df``.

    Three-stage pipeline (transparent and non-circular):
        1. Independent single-signal labels:
           - ``item_signal_role`` (JUNGLE / SUPPORT / None)
           - ``pos_zone_role`` (TOP / MID / JUNGLE / BOT_DUO from early positions only)
           - ``ingame_role`` (Hungarian assignment using Items + Positions + CS only)
        2. Leave-one-game-out player history prior computed from ``ingame_role``:
           - ``player_prior_role``, ``player_prior_share``, ``player_other_games``
        3. Combined Hungarian assignment (Items + Positions + CS + Player Prior):
           - ``realized_role``, ``role_inference_confidence``, ``assignment_margin``
    """
    df = signals_df.copy().reset_index(drop=True)
    team_key = [*GAME_KEY_COLS, "team_id"]

    # Independent item signal
    has_jg = df["has_jungle_item"].fillna(False).astype(bool)
    has_sup = df["has_support_item"].fillna(False).astype(bool)
    df["item_signal_role"] = np.where(
        has_jg & ~has_sup,
        "JUNGLE",
        np.where(has_sup & ~has_jg, "SUPPORT", None),
    )

    # Pass 1a: Position-only Hungarian assignment (maps BOT and SUPPORT both to BOT_DUO)
    pos_roles = pd.Series([None] * len(df), index=df.index, dtype=object)
    ingame_roles = pd.Series([None] * len(df), index=df.index, dtype=object)
    ingame_confs = pd.Series([np.nan] * len(df), index=df.index, dtype=float)

    for _, team_df in df.groupby(team_key, sort=False):
        pos_res = assign_team_roles_hungarian(
            team_df, use_items=False, use_positions=True, use_cs=False, use_prior=False
        )
        # Only trust position signal when the player has early position readings
        for idx in team_df.index:
            r = pos_res.at[idx, "realized_role"]
            if r is not None and int(df.at[idx, "n_early_pos"] or 0) > 0:
                pos_roles.at[idx] = "BOT_DUO" if r in ("BOT", "SUPPORT") else r

        ig_res = assign_team_roles_hungarian(
            team_df, use_items=True, use_positions=True, use_cs=True, use_prior=False
        )
        ingame_roles.loc[team_df.index] = ig_res["realized_role"]
        ingame_confs.loc[team_df.index] = ig_res["role_inference_confidence"]

    df["pos_zone_role"] = pos_roles
    df["ingame_role"] = ingame_roles
    df["ingame_confidence"] = ingame_confs

    # Pass 2: Champion TOP-vs-BOT guided pass (no player prior yet).
    # Breaks TOP/BOT lane-swap symmetry for teams that lane-swapped >50% of their
    # games in 2025 (e.g. LCK 2025) BEFORE the player-history prior is estimated,
    # using cross-league/cross-season champion TOP-vs-BOT profiles (leave-one-game-out).
    def _run_prior_pass(
        source_series: pd.Series,
        *,
        use_player_prior: bool,
        use_champ_tb_prior: bool,
        champ_tb_weight: float,
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        p_counts: dict[str, Counter[str]] = defaultdict(Counter)
        c_tb_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for pid, cid, role in zip(df["player_id"].astype(str), df["champion_id"].astype(str), source_series):
            if role is not None and pd.notna(role):
                r_str = str(role)
                p_counts[pid][r_str] += 1
                if r_str in ("TOP", "BOT"):
                    c_tb_counts[cid][r_str] += 1

        next_roles = pd.Series([None] * len(df), index=df.index, dtype=object)
        next_confs = pd.Series([np.nan] * len(df), index=df.index, dtype=float)
        next_margins = pd.Series([np.nan] * len(df), index=df.index, dtype=float)

        for _, team_df in df.groupby(team_key, sort=False):
            priors_for_team: dict[str, dict[str, float]] = {}
            other_n_for_team: dict[str, int] = {}
            champ_tb_for_team: dict[str, tuple[float, int]] = {}
            for idx, row in team_df.iterrows():
                pid = str(row["player_id"])
                cid = str(row["champion_id"])
                cur_r = source_series.at[idx]
                cur_r_str = str(cur_r) if (cur_r is not None and pd.notna(cur_r)) else None

                if use_player_prior:
                    counts = dict(p_counts[pid])
                    if cur_r_str is not None and cur_r_str in counts:
                        counts[cur_r_str] -= 1
                        if counts[cur_r_str] <= 0:
                            del counts[cur_r_str]
                    other_n = sum(counts.values())
                    other_n_for_team[pid] = other_n
                    if other_n > 0:
                        priors_for_team[pid] = {r: c / other_n for r, c in counts.items()}

                if use_champ_tb_prior:
                    n_top = c_tb_counts[cid]["TOP"] - (1 if cur_r_str == "TOP" else 0)
                    n_bot = c_tb_counts[cid]["BOT"] - (1 if cur_r_str == "BOT" else 0)
                    n_tb = n_top + n_bot
                    if n_tb > 0:
                        champ_tb_for_team[cid] = (n_top / n_tb, n_tb)

            res = assign_team_roles_hungarian(
                team_df,
                player_priors=priors_for_team if use_player_prior else None,
                player_other_games=other_n_for_team if use_player_prior else None,
                champ_tb_priors=champ_tb_for_team if use_champ_tb_prior else None,
                use_items=True,
                use_positions=True,
                use_cs=True,
                use_prior=use_player_prior,
                use_champ_tb_prior=use_champ_tb_prior,
                champ_tb_weight=champ_tb_weight,
            )
            next_roles.loc[team_df.index] = res["realized_role"]
            next_confs.loc[team_df.index] = res["role_inference_confidence"]
            next_margins.loc[team_df.index] = res["assignment_margin"]

        return next_roles, next_confs, next_margins

    # Stage 2: Champion TOP-vs-BOT prior only (initializes clean player roles before EM)
    stage2_roles, _, _ = _run_prior_pass(
        df["ingame_role"],
        use_player_prior=False,
        use_champ_tb_prior=True,
        champ_tb_weight=4.0,
    )

    # Stage 3: 2-pass EM combining Player Prior + Champion TOP-vs-BOT Prior
    source_role_series = stage2_roles
    final_roles = stage2_roles
    final_confs = pd.Series([np.nan] * len(df), index=df.index, dtype=float)
    final_margins = pd.Series([np.nan] * len(df), index=df.index, dtype=float)

    for _em_iter in range(2):
        final_roles, final_confs, final_margins = _run_prior_pass(
            source_role_series,
            use_player_prior=True,
            use_champ_tb_prior=True,
            champ_tb_weight=3.5,
        )
        source_role_series = final_roles

    # Compute final leave-one-game-out player prior and champion TOP-vs-BOT profile columns
    final_counts: dict[str, Counter[str]] = defaultdict(Counter)
    final_champ_tb: dict[str, Counter[str]] = defaultdict(Counter)
    for pid, cid, role in zip(df["player_id"].astype(str), df["champion_id"].astype(str), final_roles):
        if role is not None and pd.notna(role):
            r_str = str(role)
            final_counts[pid][r_str] += 1
            if r_str in ("TOP", "BOT"):
                final_champ_tb[cid][r_str] += 1

    prior_role_col: list[str | None] = []
    prior_share_col: list[float] = []
    other_games_col: list[int] = []
    champ_tb_top_share_col: list[float] = []
    champ_tb_other_n_col: list[int] = []
    champ_tb_role_col: list[str | None] = []

    for pid, cid, role in zip(df["player_id"].astype(str), df["champion_id"].astype(str), final_roles):
        r_str = str(role) if (role is not None and pd.notna(role)) else None
        counts = dict(final_counts[pid])
        if r_str is not None and r_str in counts:
            counts[r_str] -= 1
            if counts[r_str] <= 0:
                del counts[r_str]
        other_n = sum(counts.values())
        other_games_col.append(other_n)
        if other_n > 0:
            best_role, best_cnt = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
            prior_role_col.append(best_role)
            prior_share_col.append(best_cnt / other_n)
        else:
            prior_role_col.append(None)
            prior_share_col.append(np.nan)

        n_top = final_champ_tb[cid]["TOP"] - (1 if r_str == "TOP" else 0)
        n_bot = final_champ_tb[cid]["BOT"] - (1 if r_str == "BOT" else 0)
        n_tb = n_top + n_bot
        champ_tb_other_n_col.append(n_tb)
        if n_tb > 0:
            top_sh = n_top / n_tb
            champ_tb_top_share_col.append(top_sh)
            if top_sh > 0.5:
                champ_tb_role_col.append("TOP")
            elif top_sh < 0.5:
                champ_tb_role_col.append("BOT")
            else:
                champ_tb_role_col.append(None)
        else:
            champ_tb_top_share_col.append(np.nan)
            champ_tb_role_col.append(None)

    df["player_prior_role"] = prior_role_col
    df["player_prior_share"] = prior_share_col
    df["player_other_games"] = other_games_col
    df["champ_tb_top_share"] = champ_tb_top_share_col
    df["champ_tb_other_n"] = champ_tb_other_n_col
    df["champ_tb_role"] = champ_tb_role_col
    df["realized_role"] = final_roles
    df["role_inference_confidence"] = final_confs
    df["assignment_margin"] = final_margins

    # Per-team-game lane_swap flag: True when the team's TOP laner spent early laning
    # (min 2-10) in BOT_DUO OR its BOT laner spent early laning in TOP.
    team_lane_swap = pd.Series(False, index=df.index, dtype=bool)
    for _, team_df in df.groupby(team_key, sort=False):
        top_rows = team_df.loc[team_df["realized_role"] == "TOP"]
        bot_rows = team_df.loc[team_df["realized_role"] == "BOT"]
        top_in_bot = bool(len(top_rows) == 1 and top_rows.iloc[0]["pos_zone_role"] == "BOT_DUO")
        bot_in_top = bool(len(bot_rows) == 1 and bot_rows.iloc[0]["pos_zone_role"] == "TOP")
        if top_in_bot or bot_in_top:
            team_lane_swap.loc[team_df.index] = True
    df["lane_swap"] = team_lane_swap

    # Agreement flags (for every assigned player row)
    expected_pos_zone = df["realized_role"].map(
        {"TOP": "TOP", "MID": "MID", "JUNGLE": "JUNGLE", "BOT": "BOT_DUO", "SUPPORT": "BOT_DUO"}
    )
    df["pos_agrees"] = np.where(
        df["pos_zone_role"].notna() & df["realized_role"].notna(),
        df["pos_zone_role"] == expected_pos_zone,
        np.nan,
    )
    df["item_agrees"] = np.where(
        df["item_signal_role"].notna() & df["realized_role"].notna(),
        df["item_signal_role"] == df["realized_role"],
        np.nan,
    )
    df["ingame_agrees"] = np.where(
        df["ingame_role"].notna() & df["realized_role"].notna(),
        df["ingame_role"] == df["realized_role"],
        np.nan,
    )
    df["prior_agrees"] = np.where(
        df["player_prior_role"].notna() & df["realized_role"].notna(),
        df["player_prior_role"] == df["realized_role"],
        np.nan,
    )
    df["champ_tb_agrees"] = np.where(
        df["champ_tb_role"].notna() & df["realized_role"].isin(["TOP", "BOT"]),
        df["champ_tb_role"] == df["realized_role"],
        np.nan,
    )
    df["is_confident"] = df["role_inference_confidence"].fillna(0.0) >= float(confidence_threshold)

    return df


# ---------------------------------------------------------------------------
# Feed extraction (single streaming pass across all valid series)
# ---------------------------------------------------------------------------


class RoleSignalAccumulator:
    """Single-pass streaming accumulator for per-(game, player) role signals.

    Shared by both ``extract_player_role_signals`` (standalone F2 cache build)
    and ``src/build_tables.py`` (single-pass Stage 0 build so ``.zst`` feeds
    are only decompressed and parsed once).
    """

    def __init__(self, valid_keys_by_series: dict[str, dict[str, set[str]]]):
        self.valid_keys_by_series = valid_keys_by_series
        self.acc: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self._current_game_by_series: dict[tuple[str, str], str | None] = {}

    def _get(self, k: tuple[str, str, str, str]) -> dict[str, Any]:
        slot = self.acc.get(k)
        if slot is None:
            slot = {
                "observed_in_feed": False,
                "jungle_item_count": 0,
                "support_item_count": 0,
                "pos_top": 0,
                "pos_mid": 0,
                "pos_bot": 0,
                "pos_jg": 0,
                "sum_x": 0.0,
                "sum_y": 0.0,
                "early_minion_kills": -1,
                "early_gold": -1.0,
                "epic_monster_kills": 0,
            }
            self.acc[k] = slot
        return slot

    def process_events(self, series_id: str, session_str: str, events: list[dict[str, Any]]) -> None:
        sessions_needed = self.valid_keys_by_series.get(series_id)
        if not sessions_needed:
            return
        wanted_games = sessions_needed.get(session_str)
        if not wanted_games:
            return
        state_key = (series_id, session_str)
        if any(ev.get("type") == "grid-started-feed" for ev in events):
            self._current_game_by_series[state_key] = None

        current_game_id = self._current_game_by_series.get(state_key)
        for ev in events:
            et = ev.get("type", "")
            if et == "series-started-game":
                target = ev.get("target") or {}
                gid = target.get("id") or (target.get("state") or {}).get("id")
                if gid is not None:
                    current_game_id = str(gid)
                    self._current_game_by_series[state_key] = current_game_id

            # Item purchase & epic monster events
            if current_game_id in wanted_games:
                if et == "player-purchased-item":
                    actor = ev.get("actor") or {}
                    pid = actor.get("id") or (actor.get("state") or {}).get("id")
                    tstate = (ev.get("target") or {}).get("state") or {}
                    iid = tstate.get("id")
                    iname = tstate.get("name")
                    if pid is not None:
                        slot = self._get((series_id, session_str, current_game_id, str(pid)))
                        slot["observed_in_feed"] = True
                        if is_jungle_item(iid, iname):
                            slot["jungle_item_count"] += 1
                        if is_support_item(iid, iname):
                            slot["support_item_count"] += 1
                elif et in EPIC_JUNGLE_EVENT_TYPES:
                    actor = ev.get("actor") or {}
                    pid = actor.get("id") or (actor.get("state") or {}).get("id")
                    if pid is not None:
                        slot = self._get((series_id, session_str, current_game_id, str(pid)))
                        slot["observed_in_feed"] = True
                        slot["epic_monster_kills"] += 1

            # Series state snapshots (positions, inventory, unitKills, gold)
            ss = ev.get("seriesState")
            if not isinstance(ss, dict):
                continue
            for g in ss.get("games") or []:
                if not isinstance(g, dict):
                    continue
                gid = str(g.get("id", ""))
                if gid not in wanted_games:
                    continue
                clk = (g.get("clock") or {}).get("currentSeconds")
                clk_f = float(clk) if clk is not None else None
                in_pos_window = clk_f is not None and EARLY_POS_MIN_SECONDS <= clk_f <= EARLY_POS_MAX_SECONDS
                in_cs_window = clk_f is not None and 0.0 <= clk_f <= EARLY_CS_MAX_SECONDS

                for team in g.get("teams") or []:
                    if not isinstance(team, dict):
                        continue
                    for pl in team.get("players") or []:
                        if not isinstance(pl, dict):
                            continue
                        pid = pl.get("id")
                        if pid is None:
                            continue
                        slot = self._get((series_id, session_str, gid, str(pid)))
                        slot["observed_in_feed"] = True

                        # Inventory check (all game times; companion & support items are unambiguous)
                        inv = pl.get("inventory")
                        if isinstance(inv, dict):
                            for item in inv.get("items") or []:
                                if not isinstance(item, dict):
                                    continue
                                iid = item.get("id")
                                iname = item.get("name")
                                if is_jungle_item(iid, iname):
                                    slot["jungle_item_count"] += 1
                                if is_support_item(iid, iname):
                                    slot["support_item_count"] += 1

                        # Early-game position check
                        if in_pos_window and "position" in pl and isinstance(pl["position"], dict):
                            px = pl["position"].get("x")
                            py = pl["position"].get("y")
                            zone = classify_position_zone(px, py)
                            if zone == "TOP":
                                slot["pos_top"] += 1
                            elif zone == "MID":
                                slot["pos_mid"] += 1
                            elif zone == "BOT":
                                slot["pos_bot"] += 1
                            elif zone == "JUNGLE":
                                slot["pos_jg"] += 1
                            if zone is not None:
                                slot["sum_x"] += float(px)
                                slot["sum_y"] += float(py)

                        # Early minion CS and gold (up to minute 15)
                        if in_cs_window:
                            gold = pl.get("totalMoneyEarned")
                            if gold is not None and float(gold) > slot["early_gold"]:
                                slot["early_gold"] = float(gold)
                            for uk in pl.get("unitKills") or []:
                                if isinstance(uk, dict) and uk.get("unitName") == "minion":
                                    cnt = int(uk.get("count") or 0)
                                    if cnt > slot["early_minion_kills"]:
                                        slot["early_minion_kills"] = cnt

        if any(ev.get("type") == "grid-ended-feed" for ev in events):
            self._current_game_by_series[state_key] = None

    def to_dataframe(self, parts: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for row in parts.itertuples(index=False):
            k = (str(row.series_id), str(row.session), str(row.game_id), str(row.player_id))
            slot = self.acc.get(k)
            if slot is None:
                rows.append(
                    {
                        "series_id": str(row.series_id),
                        "session": str(row.session),
                        "game_id": str(row.game_id),
                        "team_id": str(row.team_id),
                        "side": row.side,
                        "player_id": str(row.player_id),
                        "champion_id": str(row.champion_id),
                        "participation_status": row.participation_status,
                        "observed_in_feed": False,
                        "has_jungle_item": False,
                        "has_support_item": False,
                        "jungle_item_count": 0,
                        "support_item_count": 0,
                        "n_early_pos": 0,
                        "pos_top_share": np.nan,
                        "pos_mid_share": np.nan,
                        "pos_bot_share": np.nan,
                        "pos_jg_share": np.nan,
                        "mean_x": np.nan,
                        "mean_y": np.nan,
                        "early_minion_kills": np.nan,
                        "early_gold": np.nan,
                        "epic_monster_kills": 0,
                    }
                )
            else:
                n_pos = slot["pos_top"] + slot["pos_mid"] + slot["pos_bot"] + slot["pos_jg"]
                rows.append(
                    {
                        "series_id": str(row.series_id),
                        "session": str(row.session),
                        "game_id": str(row.game_id),
                        "team_id": str(row.team_id),
                        "side": row.side,
                        "player_id": str(row.player_id),
                        "champion_id": str(row.champion_id),
                        "participation_status": row.participation_status,
                        "observed_in_feed": bool(slot["observed_in_feed"]),
                        "has_jungle_item": slot["jungle_item_count"] > 0,
                        "has_support_item": slot["support_item_count"] > 0,
                        "jungle_item_count": int(slot["jungle_item_count"]),
                        "support_item_count": int(slot["support_item_count"]),
                        "n_early_pos": int(n_pos),
                        "pos_top_share": slot["pos_top"] / n_pos if n_pos > 0 else np.nan,
                        "pos_mid_share": slot["pos_mid"] / n_pos if n_pos > 0 else np.nan,
                        "pos_bot_share": slot["pos_bot"] / n_pos if n_pos > 0 else np.nan,
                        "pos_jg_share": slot["pos_jg"] / n_pos if n_pos > 0 else np.nan,
                        "mean_x": slot["sum_x"] / n_pos if n_pos > 0 else np.nan,
                        "mean_y": slot["sum_y"] / n_pos if n_pos > 0 else np.nan,
                        "early_minion_kills": float(slot["early_minion_kills"]) if slot["early_minion_kills"] >= 0 else np.nan,
                        "early_gold": float(slot["early_gold"]) if slot["early_gold"] >= 0 else np.nan,
                        "epic_monster_kills": int(slot["epic_monster_kills"]),
                    }
                )
        return pd.DataFrame(rows)


def extract_player_role_signals(
    data_dir: Path | str | None = None,
    games_path: Path | str = Path("derived/games.parquet"),
    participants_path: Path | str = Path("derived/participants.parquet"),
    cache_path: Path | str | None = Path("derived/research/F2/player_signals.parquet"),
    rebuild: bool = False,
    *,
    games_df: pd.DataFrame | None = None,
    participants_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Stream all valid GRID feeds once and extract per-(game, player) role signals.

    Caches the result in git-ignored ``derived/research/F2/player_signals.parquet``
    so the F2 notebook runs in seconds on repeat executions. When ``games_df`` and
    ``participants_df`` are passed directly, uses those in-memory frames instead
    of reading parquet files from disk.
    """
    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and cache.exists() and not rebuild:
        return pd.read_parquet(cache)

    data_root = Path(data_dir) if data_dir is not None else Path(os.environ.get("STL_DATA_DIR", DEFAULT_DATA_DIR))
    games = games_df if games_df is not None else pd.read_parquet(games_path)
    parts = participants_df if participants_df is not None else pd.read_parquet(participants_path)

    index_df = _read_csv(data_root / "lol" / "series.csv")
    indexed = {str(row["series_id"]): row for row in index_df.to_dict("records")}

    valid_keys_by_series: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for row in games[["series_id", "session", "game_id"]].itertuples(index=False):
        valid_keys_by_series[str(row.series_id)][str(row.session)].add(str(row.game_id))

    accumulator = RoleSignalAccumulator(valid_keys_by_series)

    for series_id in sorted(valid_keys_by_series):
        index_row = indexed.get(series_id, {})
        relative = index_row.get("file") or f"lol/events_{series_id}_grid.jsonl.zst"
        feed_path = (data_root / relative).resolve()
        if not feed_path.is_file():
            continue

        session = 0
        for envelope in _iter_envelopes(feed_path):
            events = envelope.get("events") or []
            starts = any(ev.get("type") == "grid-started-feed" for ev in events)
            if starts:
                session += 1
            elif session == 0:
                session = 1
            accumulator.process_events(series_id, str(session), events)

    out = accumulator.to_dataframe(parts)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache, index=False)
    return out


# ---------------------------------------------------------------------------
# Aggregate summaries for F2 notebook and RESULT.md
# ---------------------------------------------------------------------------


def _attach_game_meta(inferred_df: pd.DataFrame, games_df: pd.DataFrame) -> pd.DataFrame:
    meta_cols = ["league", "season", "draft_complete", "draft_undo_unresolved", "analysis_eligible"]
    meta = games_df[[*GAME_KEY_COLS, *meta_cols]].copy()
    for col in GAME_KEY_COLS:
        meta[col] = meta[col].astype(str)
    meta["league_group"] = meta["league"].map(map_league_group)
    meta["is_draft_universe"] = (
        meta["analysis_eligible"].astype(bool)
        & meta["draft_complete"].astype(bool)
        & (~meta["draft_undo_unresolved"].astype(bool))
    )
    drop_existing = [c for c in [*meta_cols, "league_group", "is_draft_universe"] if c in inferred_df.columns]
    out = inferred_df.drop(columns=drop_existing).copy()
    for col in GAME_KEY_COLS:
        out[col] = out[col].astype(str)
    return out.merge(meta, on=list(GAME_KEY_COLS), how="left")


def summarize_signal_availability(inferred_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate availability of each role signal across assigned player-game picks."""
    assigned = inferred_df.loc[inferred_df["realized_role"].notna()].copy()
    n_picks = len(assigned)
    n_games = assigned.groupby(list(GAME_KEY_COLS)).ngroups
    n_teams = assigned.groupby([*GAME_KEY_COLS, "team_id"]).ngroups

    jg_per_team = assigned.groupby([*GAME_KEY_COLS, "team_id"])["has_jungle_item"].sum()
    sup_per_team = assigned.groupby([*GAME_KEY_COLS, "team_id"])["has_support_item"].sum()
    pos_per_team = assigned.groupby([*GAME_KEY_COLS, "team_id"])["n_early_pos"].apply(lambda s: int((s > 0).sum()))

    rows = [
        {"signal": "Summoner spells (Smite)", "level": "feed", "available_count": 0, "denominator": n_picks, "rate": 0.0, "notes": "Not present in GRID feed"},
        {"signal": "Jungle item (exactly 1 per team)", "level": "team-game", "available_count": int((jg_per_team == 1).sum()), "denominator": n_teams, "rate": float((jg_per_team == 1).mean()), "notes": f"0 items: {int((jg_per_team == 0).sum())}, >=2 items: {int((jg_per_team >= 2).sum())}"},
        {"signal": "Support item (exactly 1 per team)", "level": "team-game", "available_count": int((sup_per_team == 1).sum()), "denominator": n_teams, "rate": float((sup_per_team == 1).mean()), "notes": f"0 items: {int((sup_per_team == 0).sum())}, >=2 items: {int((sup_per_team >= 2).sum())}"},
        {"signal": "Early positions (min 2-10, all 5 players)", "level": "team-game", "available_count": int((pos_per_team == 5).sum()), "denominator": n_teams, "rate": float((pos_per_team == 5).mean()), "notes": f"Median readings/player: {float(assigned['n_early_pos'].median()):.0f}"},
        {"signal": "Early minion CS (min 0-15)", "level": "pick", "available_count": int(assigned["early_minion_kills"].notna().sum()), "denominator": n_picks, "rate": float(assigned["early_minion_kills"].notna().mean()), "notes": f"Across {n_games:,} games"},
        {"signal": "Player leave-one-game-out prior (>=1 other game)", "level": "pick", "available_count": int((assigned["player_other_games"] >= 1).sum()), "denominator": n_picks, "rate": float((assigned["player_other_games"] >= 1).mean()), "notes": f"Median other games/pick: {float(assigned['player_other_games'].median()):.0f}"},
    ]
    return pd.DataFrame(rows)


def summarize_signal_agreement(inferred_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize how often each independent signal agrees with ``realized_role``, per role."""
    assigned = inferred_df.loc[inferred_df["realized_role"].notna()].copy()
    rows = []
    for role in list(ROLES) + ["ALL"]:
        sub = assigned if role == "ALL" else assigned.loc[assigned["realized_role"] == role]
        n_picks = len(sub)

        def _rate_and_n(col: str) -> tuple[float, int]:
            valid = sub[col].dropna()
            if len(valid) == 0:
                return np.nan, 0
            return float(valid.astype(bool).mean()), int(len(valid))

        item_rate, item_n = _rate_and_n("item_agrees")
        pos_rate, pos_n = _rate_and_n("pos_agrees")
        ig_rate, ig_n = _rate_and_n("ingame_agrees")
        pr_rate, pr_n = _rate_and_n("prior_agrees")

        # Pairwise agreement between purely in-game assignment and leave-one-game-out player prior
        both = sub.loc[sub["ingame_role"].notna() & sub["player_prior_role"].notna()]
        ig_vs_pr = float((both["ingame_role"] == both["player_prior_role"]).mean()) if len(both) else np.nan

        rows.append(
            {
                "role": role,
                "picks_n": n_picks,
                "item_agree_rate": item_rate,
                "item_denom": item_n,
                "pos_zone_agree_rate": pos_rate,
                "pos_denom": pos_n,
                "ingame_agree_rate": ig_rate,
                "ingame_denom": ig_n,
                "player_prior_agree_rate": pr_rate,
                "prior_denom": pr_n,
                "ingame_vs_prior_rate": ig_vs_pr,
                "ingame_vs_prior_denom": int(len(both)),
                "median_confidence": float(sub["role_inference_confidence"].median()) if n_picks else np.nan,
                "pct_confident": float(sub["is_confident"].mean()) if n_picks else np.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize_unresolved_games(
    inferred_df: pd.DataFrame,
    games_df: pd.DataFrame,
    confidence_threshold: float = 0.65,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize game-level completeness and confidence across State and Draft universes.

    Returns ``(coverage_table, low_conf_reasons_table)``.
    """
    merged = _attach_game_meta(inferred_df, games_df)

    game_stats = []
    for gkey, gdf in merged.groupby(list(GAME_KEY_COLS), sort=False):
        assigned = gdf.loc[gdf["realized_role"].notna()]
        n_assigned = len(assigned)
        n_distinct_per_team = assigned.groupby("team_id")["realized_role"].nunique()
        all_10 = (n_assigned == 10) and (len(n_distinct_per_team) == 2) and bool((n_distinct_per_team == 5).all())
        min_conf = float(assigned["role_inference_confidence"].min()) if n_assigned > 0 else 0.0
        n_low_conf = int((assigned["role_inference_confidence"].fillna(0.0) < confidence_threshold).sum())
        all_10_conf = all_10 and (n_low_conf == 0)

        # Classify primary reason if not all_10_conf
        n_pos_missing = int((assigned["n_early_pos"] == 0).sum())
        jg_teams = assigned.groupby("team_id")["has_jungle_item"].sum()
        sup_teams = assigned.groupby("team_id")["has_support_item"].sum()
        missing_item_team = bool(((jg_teams != 1) | (sup_teams != 1)).any()) if len(jg_teams) == 2 else True
        pos_disagree = int((assigned["pos_agrees"] == False).sum())  # noqa: E712
        prior_disagree = int((assigned["prior_agrees"] == False).sum())  # noqa: E712

        if all_10_conf:
            reason = "resolved_confident"
        elif not all_10:
            reason = "incomplete_roster_not_10"
        elif n_pos_missing > 0:
            reason = "missing_early_positions"
        elif missing_item_team:
            reason = "missing_or_duplicate_jg_sup_item"
        elif pos_disagree > 0 and prior_disagree == 0:
            reason = "lane_swap_or_early_roam"
        elif prior_disagree > 0:
            reason = "role_swap_or_new_player"
        else:
            reason = "close_margin_other"

        game_stats.append(
            {
                "series_id": gkey[0],
                "session": gkey[1],
                "game_id": gkey[2],
                "league_group": gdf["league_group"].iloc[0],
                "season": gdf["season"].iloc[0],
                "is_draft_universe": bool(gdf["is_draft_universe"].iloc[0]),
                "roster_rows": len(gdf),
                "n_assigned": n_assigned,
                "all_10_assigned": all_10,
                "all_10_confident": all_10_conf,
                "min_confidence": min_conf,
                "n_low_conf_players": n_low_conf,
                "reason": reason,
            }
        )

    gstats = pd.DataFrame(game_stats)

    cov_rows = []
    for label, sub in [
        ("State universe (all games)", gstats),
        ("Draft universe (draft_eligible)", gstats.loc[gstats["is_draft_universe"]]),
    ]:
        n = len(sub)
        cov_rows.append(
            {
                "universe": label,
                "games_n": n,
                "all_10_assigned_n": int(sub["all_10_assigned"].sum()),
                "all_10_assigned_pct": float(sub["all_10_assigned"].mean()) if n else np.nan,
                "all_10_confident_n": int(sub["all_10_confident"].sum()),
                "all_10_confident_pct": float(sub["all_10_confident"].mean()) if n else np.nan,
                "low_conf_or_incomplete_n": int((~sub["all_10_confident"]).sum()),
                "games_with_11_roster_rows": int((sub["roster_rows"] > 10).sum()),
            }
        )
    coverage_df = pd.DataFrame(cov_rows)

    reason_rows = []
    for reason, grp in gstats.groupby("reason"):
        reason_rows.append(
            {
                "reason": reason,
                "state_games_n": len(grp),
                "state_pct": len(grp) / len(gstats) if len(gstats) else np.nan,
                "draft_games_n": int(grp["is_draft_universe"].sum()),
                "draft_pct": float(grp["is_draft_universe"].sum()) / max(1, int(gstats["is_draft_universe"].sum())),
            }
        )
    reasons_df = pd.DataFrame(reason_rows).sort_values("state_games_n", ascending=False).reset_index(drop=True)
    return coverage_df, reasons_df


def summarize_player_main_role(inferred_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize each player's main-role share (to surface role swaps).

    Returns ``(per_player_summary, bucket_distribution)``.
    """
    assigned = inferred_df.loc[inferred_df["realized_role"].notna()].copy()
    p_rows = []
    for pid, grp in assigned.groupby("player_id"):
        counts = grp["realized_role"].value_counts()
        n_games = int(len(grp))
        main_role = str(counts.index[0])
        main_n = int(counts.iloc[0])
        p_rows.append(
            {
                "player_id": str(pid),
                "games_n": n_games,
                "main_role": main_role,
                "main_role_games": main_n,
                "main_role_share": main_n / n_games,
                "distinct_roles": int(len(counts)),
                "off_role_games": n_games - main_n,
            }
        )
    per_player = pd.DataFrame(p_rows).sort_values(["main_role_share", "games_n"], ascending=[True, False]).reset_index(drop=True)

    buckets = [
        ("100% single role", per_player["main_role_share"] == 1.0),
        ("95% to <100%", (per_player["main_role_share"] >= 0.95) & (per_player["main_role_share"] < 1.0)),
        ("80% to <95%", (per_player["main_role_share"] >= 0.80) & (per_player["main_role_share"] < 0.95)),
        ("<80% (multi-role / swap)", per_player["main_role_share"] < 0.80),
    ]
    b_rows = []
    n_players = len(per_player)
    total_picks = int(per_player["games_n"].sum())
    for label, mask in buckets:
        sub = per_player.loc[mask]
        b_rows.append(
            {
                "main_role_share_bucket": label,
                "players_n": len(sub),
                "players_pct": len(sub) / n_players if n_players else np.nan,
                "picks_n": int(sub["games_n"].sum()),
                "picks_pct": int(sub["games_n"].sum()) / total_picks if total_picks else np.nan,
                "off_role_picks_n": int(sub["off_role_games"].sum()),
            }
        )
    return per_player, pd.DataFrame(b_rows)


def summarize_champion_flex(
    inferred_df: pd.DataFrame,
    min_secondary_picks: int = 2,
    min_secondary_share: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize champions played in more than one role (answers DECISIONS.md D-004).

    Returns ``(summary_metrics_table, per_champion_role_table)``.
    """
    assigned = inferred_df.loc[inferred_df["realized_role"].notna()].copy()
    n_total_picks = len(assigned)

    c_rows = []
    for cid, grp in assigned.groupby("champion_id"):
        counts = grp["realized_role"].value_counts()
        n = int(len(grp))
        primary_role = str(counts.index[0])
        primary_n = int(counts.iloc[0])
        off_n = n - primary_n
        off_share = off_n / n
        second_role = str(counts.index[1]) if len(counts) > 1 else None
        second_n = int(counts.iloc[1]) if len(counts) > 1 else 0
        c_rows.append(
            {
                "champion_id": str(cid),
                "picks_n": n,
                "distinct_roles": int(len(counts)),
                "primary_role": primary_role,
                "primary_share": primary_n / n,
                "secondary_role": second_role,
                "secondary_picks": second_n,
                "off_role_picks": off_n,
                "off_role_share": off_share,
                "is_any_multi_role": len(counts) > 1,
                "is_meaningful_flex": (off_n >= min_secondary_picks) and (off_share >= min_secondary_share),
            }
        )
    per_champ = pd.DataFrame(c_rows).sort_values(["off_role_picks", "picks_n"], ascending=False).reset_index(drop=True)
    n_champs = len(per_champ)

    any_multi = per_champ.loc[per_champ["is_any_multi_role"]]
    meaningful = per_champ.loc[per_champ["is_meaningful_flex"]]

    summary = pd.DataFrame(
        [
            {
                "definition": "Any >1 role (>=1 off-role pick)",
                "champions_n": len(any_multi),
                "champions_denom": n_champs,
                "champions_pct": len(any_multi) / n_champs if n_champs else np.nan,
                "picks_on_these_champs_n": int(any_multi["picks_n"].sum()),
                "picks_denom": n_total_picks,
                "share_of_all_picks": int(any_multi["picks_n"].sum()) / n_total_picks if n_total_picks else np.nan,
                "off_role_picks_n": int(any_multi["off_role_picks"].sum()),
                "off_role_share_of_all_picks": int(any_multi["off_role_picks"].sum()) / n_total_picks if n_total_picks else np.nan,
            },
            {
                "definition": f"Meaningful flex (>={min_secondary_picks} off-role picks & >={int(min_secondary_share*100)}% off-role)",
                "champions_n": len(meaningful),
                "champions_denom": n_champs,
                "champions_pct": len(meaningful) / n_champs if n_champs else np.nan,
                "picks_on_these_champs_n": int(meaningful["picks_n"].sum()),
                "picks_denom": n_total_picks,
                "share_of_all_picks": int(meaningful["picks_n"].sum()) / n_total_picks if n_total_picks else np.nan,
                "off_role_picks_n": int(meaningful["off_role_picks"].sum()),
                "off_role_share_of_all_picks": int(meaningful["off_role_picks"].sum()) / n_total_picks if n_total_picks else np.nan,
            },
        ]
    )
    return summary, per_champ


# ---------------------------------------------------------------------------
# External validation checks & lane-swap summaries
# ---------------------------------------------------------------------------

WELL_KNOWN_PLAYERS: tuple[tuple[str, str], ...] = (
    # LCK (2025) — includes the 3 TOP/BOT players flagged by the owner + all 5 roles
    ("Zeus", "TOP"),
    ("Doran", "TOP"),
    ("Kiin", "TOP"),
    ("Oner", "JUNGLE"),
    ("Canyon", "JUNGLE"),
    ("Faker", "MID"),
    ("Chovy", "MID"),
    ("Gumayusi", "BOT"),
    ("Viper", "BOT"),
    ("Ruler", "BOT"),
    ("Keria", "SUPPORT"),
    # LEC (2025-2026)
    ("BrokenBlade", "TOP"),
    ("Razork", "JUNGLE"),
    ("Caps", "MID"),
    ("Hans Sama", "BOT"),
    ("Mikyx", "SUPPORT"),
    # LCS / LTA (2025-2026)
    ("Impact", "TOP"),
    ("Blaber", "JUNGLE"),
    ("Inspired", "JUNGLE"),
    ("Yeon", "BOT"),
    ("CoreJJ", "SUPPORT"),
)


def load_player_names(data_dir: Path | str | None = None) -> dict[str, str]:
    """Load ``player_id -> name`` mapping from ``<STL_DATA_DIR>/meta/players.csv``."""
    data_root = Path(data_dir) if data_dir is not None else Path(os.environ.get("STL_DATA_DIR", DEFAULT_DATA_DIR))
    players_csv = data_root / "meta" / "players.csv"
    if not players_csv.is_file():
        return {}
    df = pd.read_csv(players_csv, usecols=["player_id", "name"])
    df = df.dropna(subset=["player_id", "name"]).drop_duplicates("player_id")
    return dict(zip(df["player_id"].astype(str), df["name"].astype(str).str.strip()))


def summarize_lane_swaps(inferred_df: pd.DataFrame, games_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize the per-team-game ``lane_swap`` flag by league group and season."""
    merged = _attach_game_meta(inferred_df, games_df)
    merged["season"] = merged["season"].astype(str)
    assigned = merged.loc[merged["realized_role"].notna()].copy()

    team_df = (
        assigned.groupby([*GAME_KEY_COLS, "team_id", "league_group", "season"], as_index=False)["lane_swap"]
        .any()
    )
    rows = []
    for (lg, season), grp in team_df.groupby(["league_group", "season"]):
        n_tg = int(len(grp))
        n_sw = int(grp["lane_swap"].sum())
        rows.append(
            {
                "league_group": str(lg),
                "season": str(season),
                "team_games_n": n_tg,
                "lane_swap_n": n_sw,
                "lane_swap_rate": n_sw / n_tg if n_tg else np.nan,
            }
        )
    out = pd.DataFrame(rows).sort_values(["season", "league_group"]).reset_index(drop=True)
    tot_tg = int(len(team_df))
    tot_sw = int(team_df["lane_swap"].sum())
    total_row = pd.DataFrame(
        [
            {
                "league_group": "ALL",
                "season": "ALL",
                "team_games_n": tot_tg,
                "lane_swap_n": tot_sw,
                "lane_swap_rate": tot_sw / tot_tg if tot_tg else np.nan,
            }
        ]
    )
    return pd.concat([out, total_row], ignore_index=True)


def summarize_single_role_champion_check(
    inferred_df: pd.DataFrame,
    games_df: pd.DataFrame,
    *,
    reference_season: str = "2026",
    min_ref_picks: int = 5,
    min_ref_share: float = 0.90,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """External check: among champions that are >=90% single-role (TOP or BOT) in
    ``reference_season`` (2026, where Riot eliminated lane swaps), measure the share
    of picks assigned to the *other* lane (TOP<->BOT) by league group and season.

    Returns ``(summary_df, meta)`` where ``meta`` has ``n_pure_top`` and ``n_pure_bot``.
    """
    merged = _attach_game_meta(inferred_df, games_df)
    merged["season"] = merged["season"].astype(str)
    assigned = merged.loc[merged["realized_role"].notna()].copy()

    ref = assigned.loc[assigned["season"] == str(reference_season)]
    ref_counts = ref.groupby(["champion_id", "realized_role"]).size().unstack(fill_value=0)
    ref_tot = ref_counts.sum(axis=1)
    top_share = ref_counts.get("TOP", pd.Series(0, index=ref_counts.index)) / ref_tot
    bot_share = ref_counts.get("BOT", pd.Series(0, index=ref_counts.index)) / ref_tot

    pure_top = set(ref_tot[(ref_tot >= min_ref_picks) & (top_share >= min_ref_share)].index.astype(str))
    pure_bot = set(ref_tot[(ref_tot >= min_ref_picks) & (bot_share >= min_ref_share)].index.astype(str))

    sub = assigned.loc[assigned["champion_id"].astype(str).isin(pure_top | pure_bot)].copy()
    sub["expected_lane"] = sub["champion_id"].astype(str).map(lambda c: "TOP" if c in pure_top else "BOT")
    sub["assigned_other_lane"] = (
        ((sub["expected_lane"] == "TOP") & (sub["realized_role"] == "BOT"))
        | ((sub["expected_lane"] == "BOT") & (sub["realized_role"] == "TOP"))
    )

    rows = []
    for (lg, season), grp in sub.groupby(["league_group", "season"]):
        n_picks = int(len(grp))
        n_other = int(grp["assigned_other_lane"].sum())
        rows.append(
            {
                "league_group": str(lg),
                "season": str(season),
                "picks_n": n_picks,
                "other_lane_n": n_other,
                "other_lane_rate": n_other / n_picks if n_picks else np.nan,
            }
        )
    out = pd.DataFrame(rows).sort_values(["season", "league_group"]).reset_index(drop=True)
    tot_picks = int(len(sub))
    tot_other = int(sub["assigned_other_lane"].sum())
    total_row = pd.DataFrame(
        [
            {
                "league_group": "ALL",
                "season": "ALL",
                "picks_n": tot_picks,
                "other_lane_n": tot_other,
                "other_lane_rate": tot_other / tot_picks if tot_picks else np.nan,
            }
        ]
    )
    return pd.concat([out, total_row], ignore_index=True), {
        "n_pure_top": len(pure_top),
        "n_pure_bot": len(pure_bot),
    }


def summarize_known_players(
    inferred_df: pd.DataFrame,
    games_df: pd.DataFrame,
    player_names_map: dict[str, str],
    player_list: tuple[tuple[str, str], ...] = WELL_KNOWN_PLAYERS,
) -> pd.DataFrame:
    """External check: main inferred role and consistency for a curated list of ~20
    well-known pro players across LCK, LEC, LCS, and LTA.
    """
    merged = _attach_game_meta(inferred_df, games_df)
    merged["season"] = merged["season"].astype(str)
    assigned = merged.loc[merged["realized_role"].notna()].copy()
    assigned["player_name"] = assigned["player_id"].astype(str).map(player_names_map).fillna("")
    assigned["player_name_lower"] = assigned["player_name"].str.strip().str.lower()

    rows = []
    for name, expected_role in player_list:
        sub = assigned.loc[assigned["player_name_lower"] == name.lower()]
        if len(sub) == 0:
            continue
        vc = sub["realized_role"].value_counts()
        main_role = str(vc.index[0])
        main_n = int(vc.iloc[0])
        n_games = int(len(sub))
        leagues = "/".join(sorted(sub["league_group"].dropna().astype(str).unique()))
        seasons = "/".join(sorted(sub["season"].dropna().astype(str).unique()))
        rows.append(
            {
                "player_name": name,
                "leagues": leagues,
                "seasons": seasons,
                "games_n": n_games,
                "expected_role": expected_role,
                "inferred_main_role": main_role,
                "main_role_games": main_n,
                "main_role_share": main_n / n_games,
                "matches_expected": main_role == expected_role,
            }
        )
    return pd.DataFrame(rows)
