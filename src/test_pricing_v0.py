import math

import pandas as pd
import pytest

from src.pricing_v0 import (
    DERIVED_DIR,
    build_model,
    inv_logit,
    list_champions,
    load_champion_names,
    load_pick_rows,
    logit,
    price,
    price_draft,
)


EXAMPLE_BLUE = ["Xin Zhao", "Ezreal", "Azir", "Rell", "Taliyah"]
EXAMPLE_RED = ["Rumble", "Corki", "Alistar", "Rakan", "Ambessa"]


def _toy_picks():
    # Four games, one pick per side. A always on blue, B always on red.
    # Blue wins games 1-3; blue is behind at 15 in games 1 and 4.
    rows = []
    for game, blue_won, blue_behind in [(1, 1, 1), (2, 1, 0), (3, 1, 0), (4, 0, 1)]:
        rows.append({"game": game, "champion": "A", "side": "blue", "won": blue_won, "behind": blue_behind})
        rows.append({"game": game, "champion": "B", "side": "red", "won": 1 - blue_won, "behind": 1 - blue_behind})
    return pd.DataFrame(rows).astype({"won": float, "behind": float})


def _expected_rating(successes, rows, average):
    adjusted = (successes + 100 * average) / (rows + 100)
    return logit(adjusted) - logit(average)


def test_build_model_follows_brief_formulas():
    model = build_model(_toy_picks())

    assert model["blue_win_rate"] == pytest.approx(0.75)
    assert model["blue_behind_rate"] == pytest.approx(0.5)
    # Win rows: 8 picks, 4 wins -> average 0.5. A won 3 of 4.
    assert model["win"]["A"] == pytest.approx(_expected_rating(3, 4, 0.5))
    assert model["win"]["B"] == pytest.approx(_expected_rating(1, 4, 0.5))
    # Behind rows: 4 of 8 behind. A behind 2 of 4.
    assert model["behind"]["A"] == pytest.approx(0.0)
    # Recovery rows: picks whose team was behind (A in games 1, 4; B in games 2, 3).
    # Team won in A-game 1 only -> 1 of 4, average 0.25.
    assert model["recovery_average"] == pytest.approx(0.25)
    assert model["recovery"]["A"] == pytest.approx(_expected_rating(1, 2, 0.25))
    assert model["recovery"]["B"] == pytest.approx(_expected_rating(0, 2, 0.25))
    assert model["games"] == {"A": 4, "B": 4}


def test_price_uses_brief_formulas_and_sides_are_complementary():
    model = build_model(_toy_picks())
    result = price(model, ["A"], ["B"])

    blue_win = inv_logit(logit(0.75) + 0.5 * (model["win"]["A"] - model["win"]["B"]))
    assert result["blue"]["win"] == pytest.approx(blue_win)
    assert result["red"]["win"] == pytest.approx(1 - blue_win)
    assert result["red"]["behind_15"] == pytest.approx(1 - result["blue"]["behind_15"])
    assert result["blue"]["win_when_behind"] == pytest.approx(
        inv_logit(logit(0.25) + 0.5 * model["recovery"]["A"])
    )
    assert result["red"]["win_when_behind"] == pytest.approx(
        inv_logit(logit(0.25) + 0.5 * model["recovery"]["B"])
    )


def test_load_champion_names_includes_bans_and_excludes_ineligible_games(tmp_path):
    pd.DataFrame(
        [
            {"series_id": 1, "session": 1, "game_id": 1, "draft_eligible": True},
            {"series_id": 1, "session": 1, "game_id": 2, "draft_eligible": False},
        ]
    ).to_parquet(tmp_path / "quality_flags.parquet", index=False)
    pd.DataFrame(
        [
            {"series_id": 1, "session": 1, "game_id": 1, "action_type": "pick", "champion_name": "Zed"},
            {"series_id": 1, "session": 1, "game_id": 1, "action_type": "ban", "champion_name": "Aatrox"},
            {"series_id": 1, "session": 1, "game_id": 2, "action_type": "ban", "champion_name": "Excluded"},
        ]
    ).to_parquet(tmp_path / "draft_actions.parquet", index=False)

    assert load_champion_names(tmp_path) == ["Aatrox", "Zed"]


def test_empty_board_returns_base_rates_and_unknown_champion_rates_zero():
    model = build_model(_toy_picks())
    empty = price(model, [], [])
    unknown = price(model, ["Nobody"], ["Nobody Else"])

    for result in (empty, unknown):
        assert result["blue"]["win"] == pytest.approx(0.75)
        assert result["blue"]["behind_15"] == pytest.approx(0.5)
        assert result["blue"]["win_when_behind"] == pytest.approx(0.25)
        assert result["red"]["win_when_behind"] == pytest.approx(0.25)
    assert empty["blue"]["contributions"] == []
    assert unknown["blue"]["contributions"] == [
        {"champion": "Nobody", "games": 0, "win_change": pytest.approx(0.0)}
    ]


def test_contributions_are_win_change_against_removing_the_pick():
    model = build_model(_toy_picks())
    result = price(model, ["A"], ["B"])

    blue_without_a = price(model, [], ["B"])["blue"]["win"]
    red_without_b = price(model, ["A"], [])["red"]["win"]
    assert result["blue"]["contributions"] == [
        {"champion": "A", "games": 4, "win_change": pytest.approx(result["blue"]["win"] - blue_without_a)}
    ]
    assert result["red"]["contributions"] == [
        {"champion": "B", "games": 4, "win_change": pytest.approx(result["red"]["win"] - red_without_b)}
    ]


needs_data = pytest.mark.skipif(
    not (DERIVED_DIR / "quality_flags.parquet").exists(),
    reason="derived/ tables not built on this machine",
)


# Expected values below match the tables rebuilt after D-010 (1,680 draft-eligible games);
# the original values (1,628 games) are in docs/V0_BRIEF.md.
@needs_data
def test_uses_the_1680_draft_eligible_games():
    picks = load_pick_rows()
    assert picks["game"].nunique() == 1680
    assert len(picks) == 1680 * 10


@pytest.mark.parametrize(
    "blue, red, expected",
    [
        ([], [], {"blue": (0.5250, 0.4643, 0.2984), "red": (0.4750, 0.5357, 0.2984)}),
        (EXAMPLE_BLUE, EXAMPLE_RED, {"blue": (0.5280, 0.5032, 0.3363), "red": (0.4720, 0.4968, 0.3085)}),
    ],
    ids=["empty_board", "example_draft"],
)
@needs_data
def test_matches_expected_answers_in_brief(blue, red, expected):
    result = price_draft(blue, red)
    for side, (win, behind, recovery) in expected.items():
        assert result[side]["win"] == pytest.approx(win, abs=0.001)
        assert result[side]["behind_15"] == pytest.approx(behind, abs=0.001)
        assert result[side]["win_when_behind"] == pytest.approx(recovery, abs=0.001)


@needs_data
def test_price_draft_works_for_zero_to_five_picks_and_lists_champions():
    champions = list_champions()
    assert champions == sorted(champions)
    assert set(EXAMPLE_BLUE + EXAMPLE_RED) <= set(champions)

    for count in range(6):
        result = price_draft(EXAMPLE_BLUE[:count], EXAMPLE_RED[:count])
        for side in ("blue", "red"):
            assert set(result[side]) == {"win", "behind_15", "win_when_behind", "contributions"}
            assert len(result[side]["contributions"]) == count
            for value in (result[side]["win"], result[side]["behind_15"], result[side]["win_when_behind"]):
                assert 0 < value < 1 and not math.isnan(value)
            for row in result[side]["contributions"]:
                assert row["games"] > 0


@needs_data
def test_ban_only_champions_are_listed_without_pick_ratings():
    assert {"Darius", "Graves"} <= set(list_champions())

    contribution = price_draft(["Darius"], [])["blue"]["contributions"][0]
    assert contribution["games"] == 0
    assert contribution["win_change"] == pytest.approx(0.0)
