"""Unit tests for src/research/splits.py on synthetic data only."""

from __future__ import annotations

import pandas as pd
import pytest

from src.research.splits import (
    GAME_KEY_COLS,
    VALID_SPLITS,
    assign_splits,
    build_and_save_splits,
    get_block_date_ranges,
    get_training_games,
    get_training_games_for_block,
    get_training_games_for_vault_group,
    get_vault_window_starts,
    load_splits,
    map_league_group,
)


def _make_synthetic_games() -> pd.DataFrame:
    """Build a multi-league synthetic games table with multi-game series and ties.

    Includes:
    - All four league groups, with LTA split across North, South, Cross-Conference.
    - Multi-game series (Bo3 / Bo5), including a series crossing midnight UTC.
    - Multiple series sharing the same start date (including on a vault cut date).
    """
    rows: list[dict] = []
    game_counter = 1

    def add_series(series_id: int, league: str, dates: list[str], eligible: bool = True):
        nonlocal game_counter
        for dt in dates:
            rows.append(
                {
                    "series_id": series_id,
                    "session": 1,
                    "game_id": game_counter,
                    "league": league,
                    "date": dt,
                    "analysis_eligible": eligible,
                }
            )
            game_counter += 1

    # LCK: 10 series, 20 games (20% = 4 games).
    # Latest date 2025-05-10 has 1 series (2 games); cut date 2025-05-05 has 2 tied series (4 games).
    # Both tied series on 2025-05-05 must enter the vault -> 6 vault games, window_start = 2025-05-05.
    lck_specs = [
        (101, ["2025-01-10T10:00:00Z", "2025-01-10T11:00:00Z"]),
        (102, ["2025-01-20T10:00:00Z", "2025-01-20T11:00:00Z"]),
        (103, ["2025-02-05T10:00:00Z", "2025-02-05T11:00:00Z"]),
        (104, ["2025-02-15T10:00:00Z", "2025-02-15T11:00:00Z"]),
        # Series crossing midnight UTC: starts 2025-03-01, game 2 on 2025-03-02
        (105, ["2025-03-01T23:30:00Z", "2025-03-02T00:30:00Z"]),
        (106, ["2025-03-15T10:00:00Z", "2025-03-15T11:00:00Z"]),
        (107, ["2025-04-01T10:00:00Z", "2025-04-01T11:00:00Z"]),
        # Tied cut date 2025-05-05 (two series)
        (108, ["2025-05-05T08:00:00Z", "2025-05-05T09:00:00Z"]),
        (109, ["2025-05-05T12:00:00Z", "2025-05-05T13:00:00Z"]),
        (110, ["2025-05-10T10:00:00Z", "2025-05-10T11:00:00Z"]),
    ]
    for sid, dts in lck_specs:
        add_series(sid, "LCK", dts)

    # LEC: 8 series, 16 games (20% = 3.2 -> 4 games). Latest two dates hold 4 games -> window_start 2025-06-01.
    lec_specs = [
        (201, ["2025-01-12T15:00:00Z", "2025-01-12T16:00:00Z"]),
        (202, ["2025-01-25T15:00:00Z", "2025-01-25T16:00:00Z"]),
        (203, ["2025-02-10T15:00:00Z", "2025-02-10T16:00:00Z"]),
        (204, ["2025-02-22T15:00:00Z", "2025-02-22T16:00:00Z"]),
        (205, ["2025-03-10T15:00:00Z", "2025-03-10T16:00:00Z"]),
        (206, ["2025-04-12T15:00:00Z", "2025-04-12T16:00:00Z"]),
        (207, ["2025-06-01T15:00:00Z", "2025-06-01T16:00:00Z"]),
        (208, ["2025-06-10T15:00:00Z", "2025-06-10T16:00:00Z"]),
    ]
    for sid, dts in lec_specs:
        add_series(sid, "LEC", dts)

    # LTA (North + South + Cross-Conference combined): 10 series, 20 games (20% = 4 games).
    lta_specs = [
        (301, "LTA North", ["2025-01-15T18:00:00Z", "2025-01-15T19:00:00Z"]),
        (302, "LTA South", ["2025-01-28T18:00:00Z", "2025-01-28T19:00:00Z"]),
        (303, "LTA North", ["2025-02-12T18:00:00Z", "2025-02-12T19:00:00Z"]),
        (304, "LTA South", ["2025-02-25T18:00:00Z", "2025-02-25T19:00:00Z"]),
        (305, "LTA North", ["2025-03-18T18:00:00Z", "2025-03-18T19:00:00Z"]),
        (306, "LTA South", ["2025-04-05T18:00:00Z", "2025-04-05T19:00:00Z"]),
        (307, "LTA North", ["2025-04-20T18:00:00Z", "2025-04-20T19:00:00Z"]),
        (308, "LTA South", ["2025-04-28T18:00:00Z", "2025-04-28T19:00:00Z"]),
        (309, "LTA Cross-Conference", ["2025-05-15T18:00:00Z", "2025-05-15T19:00:00Z"]),
        (310, "LTA Cross-Conference", ["2025-05-20T18:00:00Z", "2025-05-20T19:00:00Z"]),
    ]
    for sid, lg, dts in lta_specs:
        add_series(sid, lg, dts)

    # LCS (2026 only): 5 series, 10 games (20% = 2 games).
    lcs_specs = [
        (401, ["2026-01-20T20:00:00Z", "2026-01-20T21:00:00Z"]),
        (402, ["2026-02-10T20:00:00Z", "2026-02-10T21:00:00Z"]),
        (403, ["2026-03-05T20:00:00Z", "2026-03-05T21:00:00Z"]),
        (404, ["2026-04-01T20:00:00Z", "2026-04-01T21:00:00Z"]),
        (405, ["2026-05-01T20:00:00Z", "2026-05-01T21:00:00Z"]),
    ]
    for sid, dts in lcs_specs:
        add_series(sid, "LCS", dts)

    return pd.DataFrame(rows)


def test_map_league_group_combines_lta_and_rejects_unknown():
    assert map_league_group("LCK") == "LCK"
    assert map_league_group("LEC") == "LEC"
    assert map_league_group("LCS") == "LCS"
    assert map_league_group("LTA North") == "LTA"
    assert map_league_group("LTA South") == "LTA"
    assert map_league_group("LTA Cross-Conference") == "LTA"
    with pytest.raises(ValueError, match="Unknown league"):
        map_league_group("CBLOL")


def test_every_game_assigned_exactly_once_and_ineligible_excluded():
    games = _make_synthetic_games()
    ineligible = pd.DataFrame(
        [
            {
                "series_id": 999,
                "session": 1,
                "game_id": 9999,
                "league": "LCK",
                "date": "2025-01-01T10:00:00Z",
                "analysis_eligible": False,
            }
        ]
    )
    combined = pd.concat([games, ineligible], ignore_index=True)
    assignment = assign_splits(combined, target_block_size=8)

    assert len(assignment) == len(games)
    assert not assignment.duplicated(subset=list(GAME_KEY_COLS)).any()
    assert set(assignment["game_id"]) == set(games["game_id"])
    assert 9999 not in set(assignment["game_id"])
    assert set(assignment["split"]) <= set(VALID_SPLITS)


def test_whole_series_and_dates_are_never_split():
    games = _make_synthetic_games()
    assignment = assign_splits(games, target_block_size=8)

    # Every series has exactly one split and at most one block.
    assert (assignment.groupby("series_id")["split"].nunique() == 1).all()
    dev = assignment[assignment["split"] != "vault"]
    assert (dev.groupby("series_id")["block"].nunique() == 1).all()

    # The midnight-crossing series (105) gets a single series_start_date = 2025-03-01.
    s105 = assignment[assignment["series_id"] == 105]
    assert len(s105) == 2
    assert set(s105["series_start_date"]) == {"2025-03-01"}

    # No calendar date in dev is split across multiple blocks.
    assert (dev.groupby("series_start_date")["block"].nunique() == 1).all()


def test_vault_cut_respects_20_percent_and_date_ties():
    games = _make_synthetic_games()
    assignment = assign_splits(games, target_block_size=8)

    # LCK: 20 games -> >= 4 in vault; tied date 2025-05-05 pulls in both series 108 and 109 -> 6 games.
    lck_vault = assignment[(assignment["league_group"] == "LCK") & (assignment["split"] == "vault")]
    assert set(lck_vault["series_id"]) == {108, 109, 110}
    assert len(lck_vault) == 6

    windows = get_vault_window_starts(assignment)
    assert windows == {
        "LCK": "2025-05-05",
        "LCS": "2026-05-01",
        "LEC": "2025-06-01",
        "LTA": "2025-05-15",
    }

    # Every league group has at least 20% of its games in the vault.
    for lg, grp in assignment.groupby("league_group"):
        vault_share = (grp["split"] == "vault").mean()
        assert vault_share >= 0.20, f"{lg} vault share {vault_share:.3f} < 0.20"


def test_odd_scored_blocks_assign_extra_to_confirmation():
    games = _make_synthetic_games()
    # Non-vault games = 66 - (6 + 4 + 4 + 2) = 50 games.
    # With target_block_size=7, we expect 7 blocks: 2 train_only + 5 scored (2 tuning, 3 confirmation).
    assignment = assign_splits(games, target_block_size=7, train_only_blocks=2)
    ranges = get_block_date_ranges(assignment)

    train_only = ranges[ranges["split"] == "train_only"]["block"].tolist()
    tuning = ranges[ranges["split"] == "tuning"]["block"].tolist()
    confirmation = ranges[ranges["split"] == "confirmation"]["block"].tolist()

    assert train_only == [1, 2]
    assert len(tuning) + len(confirmation) == len(ranges) - 2
    assert len(confirmation) - len(tuning) in (0, 1)
    if (len(tuning) + len(confirmation)) % 2 == 1:
        assert len(confirmation) == len(tuning) + 1
    assert max(tuning) < min(confirmation)


def test_training_sets_exclude_vault_and_strictly_precede_cutoff():
    games = _make_synthetic_games()
    assignment = assign_splits(games, target_block_size=8, train_only_blocks=2)
    ranges = get_block_date_ranges(assignment)
    scored = ranges[ranges["split"].isin(["tuning", "confirmation"])]
    assert not scored.empty

    for _, row in scored.iterrows():
        b = int(row["block"])
        b_start = str(row["start_date"])
        train_df = get_training_games_for_block(assignment, b)
        assert not train_df.empty
        assert (train_df["split"] != "vault").all()
        assert (train_df["series_start_date"] < b_start).all()
        # Wrapper returns identical result
        pd.testing.assert_frame_equal(train_df, get_training_games(assignment, block=b))

    # Train-only block should raise
    with pytest.raises(ValueError, match="only scored blocks"):
        get_training_games_for_block(assignment, 1)

    # Vault group training sets: non-vault games from ANY group strictly before window_start
    windows = get_vault_window_starts(assignment)
    for lg, w_start in windows.items():
        train_df = get_training_games_for_vault_group(assignment, lg)
        assert (train_df["split"] != "vault").all()
        assert (train_df["series_start_date"] < w_start).all()
        pd.testing.assert_frame_equal(
            train_df, get_training_games(assignment, vault_group=lg)
        )

    # LCS vault starts 2026-05-01, so its training set includes 2025 non-vault games from other leagues too
    lcs_train = get_training_games_for_vault_group(assignment, "LCS")
    assert set(lcs_train["league_group"]) == {"LCK", "LEC", "LTA", "LCS"}


def test_deterministic_under_row_shuffling():
    games = _make_synthetic_games()
    first = assign_splits(games, target_block_size=8)
    shuffled = games.sample(frac=1.0, random_state=42).reset_index(drop=True)
    second = assign_splits(shuffled, target_block_size=8)
    pd.testing.assert_frame_equal(first, second)


def test_build_and_save_round_trip(tmp_path):
    games = _make_synthetic_games()
    games_path = tmp_path / "games.parquet"
    out_path = tmp_path / "research" / "splits" / "assignment.parquet"
    games.to_parquet(games_path, index=False)

    written = build_and_save_splits(games_path, out_path, target_block_size=8)
    loaded = load_splits(out_path)
    pd.testing.assert_frame_equal(written, loaded)
