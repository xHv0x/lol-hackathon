"""v0 draft pricing engine: champion-average ratings, no screen code.

See docs/V0_BRIEF.md (step 1). Reads the existing tables in derived/, computes
everything in memory, and writes nothing to disk.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DERIVED_DIR = ROOT / "derived"
GAME_KEY = ["series_id", "session", "game_id"]
PRIOR_ROWS = 100
RATING_WEIGHT = 0.5


def logit(p):
    return math.log(p / (1 - p))


def inv_logit(x):
    return 1 / (1 + math.exp(-x))


def load_pick_rows(derived_dir=DERIVED_DIR):
    """One row per pick in a draft-eligible game, seen from the picking team.

    Columns: champion, side, won, behind (behind is NaN if gold at 15 is missing).
    """
    derived_dir = Path(derived_dir)
    eligible = _eligible_games(derived_dir)

    games = pd.read_parquet(derived_dir / "games.parquet").merge(eligible, on=GAME_KEY)
    games["blue_won"] = games["winner_team_id"] == games["blue_team_id"]

    grid = pd.read_parquet(derived_dir / "state_grid.parquet")
    gold = grid[grid["minute"] == 15].pivot_table(
        index=GAME_KEY, columns="side", values="gold"
    ).reset_index()
    gold = gold.rename(columns={"blue": "blue_gold", "red": "red_gold"})
    games = games.merge(gold[GAME_KEY + ["blue_gold", "red_gold"]], on=GAME_KEY, how="left")

    actions = pd.read_parquet(derived_dir / "draft_actions.parquet")
    picks = actions[actions["action_type"] == "pick"].merge(
        games[GAME_KEY + ["blue_won", "blue_gold", "red_gold"]], on=GAME_KEY
    )
    is_blue = picks["side"] == "blue"
    own_gold = picks["blue_gold"].where(is_blue, picks["red_gold"])
    opp_gold = picks["red_gold"].where(is_blue, picks["blue_gold"])
    behind = (own_gold < opp_gold).astype(float)
    behind[own_gold.isna() | opp_gold.isna()] = float("nan")

    return pd.DataFrame(
        {
            "game": picks[GAME_KEY].astype(str).agg("|".join, axis=1),
            "champion": picks["champion_name"],
            "side": picks["side"],
            "won": (picks["blue_won"] == is_blue).astype(float),
            "behind": behind,
        }
    ).reset_index(drop=True)


def _eligible_games(derived_dir):
    flags = pd.read_parquet(Path(derived_dir) / "quality_flags.parquet")
    return flags.loc[flags["draft_eligible"], GAME_KEY]


def load_champion_names(derived_dir=DERIVED_DIR):
    """Sorted champion names picked or banned in draft-eligible games."""
    derived_dir = Path(derived_dir)
    eligible = _eligible_games(derived_dir)
    actions = pd.read_parquet(derived_dir / "draft_actions.parquet")
    actions = actions[actions["action_type"].isin(["pick", "ban"])].merge(
        eligible, on=GAME_KEY
    )
    return sorted(actions["champion_name"].dropna().unique())


def _ratings(champions, successes):
    """Shrunk logit rating per champion, relative to the mean over these rows."""
    average = successes.mean()
    grouped = successes.groupby(champions).agg(["sum", "count"])
    adjusted = (grouped["sum"] + PRIOR_ROWS * average) / (grouped["count"] + PRIOR_ROWS)
    ratings = adjusted.map(logit) - logit(average)
    return float(average), ratings.to_dict()


def build_model(picks):
    """Base rates and the three champion ratings from pick rows."""
    blue = picks[picks["side"] == "blue"].drop_duplicates("game")
    with_gold = picks.dropna(subset=["behind"])
    behind_rows = with_gold[with_gold["behind"] == 1]

    _, win = _ratings(picks["champion"], picks["won"])
    _, behind = _ratings(with_gold["champion"], with_gold["behind"])
    recovery_average, recovery = _ratings(behind_rows["champion"], behind_rows["won"])

    return {
        "blue_win_rate": float(blue["won"].mean()),
        "blue_behind_rate": float(blue["behind"].dropna().mean()),
        "recovery_average": recovery_average,
        "win": win,
        "behind": behind,
        "recovery": recovery,
        "games": picks["champion"].value_counts().to_dict(),
    }


@lru_cache(maxsize=1)
def _model():
    return build_model(load_pick_rows())


def _sum(ratings, champions):
    return sum(ratings.get(champion, 0.0) for champion in champions)


def _blue_win(model, blue_picks, red_picks):
    gap = _sum(model["win"], blue_picks) - _sum(model["win"], red_picks)
    return inv_logit(logit(model["blue_win_rate"]) + RATING_WEIGHT * gap)


def _team_win(model, side, blue_picks, red_picks):
    blue_win = _blue_win(model, blue_picks, red_picks)
    return blue_win if side == "blue" else 1 - blue_win


def _without(picks, index):
    return picks[:index] + picks[index + 1:]


def _contributions(model, side, blue_picks, red_picks):
    own = blue_picks if side == "blue" else red_picks
    full = _team_win(model, side, blue_picks, red_picks)
    rows = []
    for index, champion in enumerate(own):
        if side == "blue":
            reduced = _team_win(model, side, _without(blue_picks, index), red_picks)
        else:
            reduced = _team_win(model, side, blue_picks, _without(red_picks, index))
        rows.append(
            {
                "champion": champion,
                "games": int(model["games"].get(champion, 0)),
                "win_change": full - reduced,
            }
        )
    return rows


def price(model, blue_picks, red_picks):
    """Price a draft with a given model (see price_draft)."""
    blue_picks, red_picks = list(blue_picks), list(red_picks)
    blue_win = _blue_win(model, blue_picks, red_picks)
    behind_gap = _sum(model["behind"], blue_picks) - _sum(model["behind"], red_picks)
    blue_behind = inv_logit(logit(model["blue_behind_rate"]) + RATING_WEIGHT * behind_gap)
    recovery_base = logit(model["recovery_average"])

    result = {}
    for side, own, win, behind in (
        ("blue", blue_picks, blue_win, blue_behind),
        ("red", red_picks, 1 - blue_win, 1 - blue_behind),
    ):
        result[side] = {
            "win": win,
            "behind_15": behind,
            "win_when_behind": inv_logit(
                recovery_base + RATING_WEIGHT * _sum(model["recovery"], own)
            ),
            "contributions": _contributions(model, side, blue_picks, red_picks),
        }
    return result


def list_champions():
    """All champions picked or banned in draft-eligible games, sorted by name."""
    return _cached_champion_names()


@lru_cache(maxsize=1)
def _cached_champion_names():
    return load_champion_names()


def price_draft(blue_picks, red_picks):
    """Win chance, behind at 15 and win chance when behind, for each side."""
    return price(_model(), blue_picks, red_picks)
