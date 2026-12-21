import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pricing_v0 import list_champions, price_draft

st.set_page_config(layout="wide")

MIN_SUGGESTION_GAMES = 50
SUGGESTION_COUNT = 5


BLUE_START_ORDER = [
    ("blue", "ban"),
    ("red", "ban"),
    ("blue", "ban"),
    ("red", "ban"),
    ("blue", "ban"),
    ("red", "ban"),
    ("blue", "pick"),
    ("red", "pick"),
    ("red", "pick"),
    ("blue", "pick"),
    ("blue", "pick"),
    ("red", "pick"),
    ("red", "ban"),
    ("blue", "ban"),
    ("red", "ban"),
    ("blue", "ban"),
    ("red", "pick"),
    ("blue", "pick"),
    ("blue", "pick"),
    ("red", "pick"),
]


def _reset_board():
    st.session_state.actions = []
    for key in list(st.session_state.keys()):
        if key.startswith("champion_"):
            del st.session_state[key]


def _undo():
    if st.session_state.actions:
        step = len(st.session_state.actions) - 1
        st.session_state.actions.pop()
        st.session_state.pop(f"champion_{step}", None)


def _lock_in(step):
    champion = st.session_state.get(f"champion_{step}")
    if champion is not None:
        st.session_state.actions.append(champion)


def _draft_order(starting_side):
    if starting_side == "Blue":
        return BLUE_START_ORDER
    return [
        ("red" if side == "blue" else "blue", action)
        for side, action in BLUE_START_ORDER
    ]


def _summary_sentence(side, result):
    return (
        f"{side.title()} has a {result['win']:.0%} win chance. "
        f"It is behind at 15 in {result['behind_15']:.0%} of games "
        f"and wins {result['win_when_behind']:.0%} of those."
    )


@st.cache_data(show_spinner=False)
def _suggestions(side, blue_picks, red_picks, unavailable):
    """Top available champions for the picking side, each priced by calling price_draft."""
    rows = []
    for champion in list_champions():
        if champion in unavailable:
            continue
        if side == "blue":
            priced = price_draft(list(blue_picks) + [champion], list(red_picks))[side]
        else:
            priced = price_draft(list(blue_picks), list(red_picks) + [champion])[side]
        games = priced["contributions"][-1]["games"]
        if games < MIN_SUGGESTION_GAMES:
            continue
        rows.append(
            {
                "Champion": champion,
                "Games": games,
                "Win chance": priced["win"],
                "Behind at 15": priced["behind_15"],
                "Win when behind": priced["win_when_behind"],
            }
        )
    rows.sort(key=lambda row: row["Win chance"], reverse=True)
    return rows[:SUGGESTION_COUNT]


if "actions" not in st.session_state:
    st.session_state.actions = []

st.warning("v0: deliberately crude. Based only on champion averages. Not for real draft decisions.")
starting_side = st.radio(
    "Which side starts?",
    ["Blue", "Red"],
    horizontal=True,
    key="starting_side",
    on_change=_reset_board,
)

steps = _draft_order(starting_side)
actions = st.session_state.actions
blue_picks = []
red_picks = []
blue_bans = []
red_bans = []
for (side, action_type), champion in zip(steps, actions):
    if action_type == "pick":
        (blue_picks if side == "blue" else red_picks).append(champion)
    else:
        (blue_bans if side == "blue" else red_bans).append(champion)

results = price_draft(blue_picks, red_picks)
blue_result, red_result = st.columns(2)
for column, side, bans, picks in (
    (blue_result, "blue", blue_bans, blue_picks),
    (red_result, "red", red_bans, red_picks),
):
    with column:
        st.subheader(f"{side.title()} side")
        st.write("Bans: " + (", ".join(bans) if bans else "—"))
        st.write("Picks: " + (", ".join(picks) if picks else "—"))
        win_column, behind_column, recovery_column = st.columns(3)
        win_column.metric("Win chance", f"{results[side]['win']:.1%}")
        behind_column.metric("Behind at 15", f"{results[side]['behind_15']:.1%}")
        recovery_column.metric(
            "Win when behind", f"{results[side]['win_when_behind']:.1%}"
        )

choose_column, suggest_column = st.columns(2)
with choose_column:
    if len(actions) < len(steps):
        side, action_type = steps[len(actions)]
        st.subheader(f"Step {len(actions) + 1}/20: {side.title()} — {action_type}")
        available_champions = [
            champion for champion in list_champions() if champion not in set(actions)
        ]
        champion = st.selectbox(
            "Champion",
            available_champions,
            index=None,
            placeholder="Search champions...",
            key=f"champion_{len(actions)}",
        )
        st.button(
            "Lock in",
            disabled=champion is None,
            on_click=_lock_in,
            args=(len(actions),),
            key="lock_in",
        )
    else:
        st.subheader("Draft complete")

with suggest_column:
    if len(actions) < len(steps) and action_type == "pick":
        st.subheader(f"Suggestions for {side.title()}")
        suggestions = _suggestions(
            side, tuple(blue_picks), tuple(red_picks), tuple(actions)
        )
        if suggestions:
            suggestions_table = pd.DataFrame(suggestions)
            for percent_column in ("Win chance", "Behind at 15", "Win when behind"):
                suggestions_table[percent_column] = suggestions_table[percent_column] * 100
            st.dataframe(
                suggestions_table,
                hide_index=True,
                width="stretch",
                column_config={
                    "Win chance": st.column_config.NumberColumn(format="%.1f%%"),
                    "Behind at 15": st.column_config.NumberColumn(format="%.1f%%"),
                    "Win when behind": st.column_config.NumberColumn(format="%.1f%%"),
                },
            )
            st.caption(
                f"Top {SUGGESTION_COUNT} available champions by win chance for {side.title()} "
                f"(champions with fewer than {MIN_SUGGESTION_GAMES} games are skipped)."
            )
        else:
            st.write("No available champion has enough games to suggest.")

explain_blue, explain_red = st.columns(2)
for column, side in ((explain_blue, "blue"), (explain_red, "red")):
    with column:
        st.write(_summary_sentence(side, results[side]))
        st.caption("What each pick added")
        if results[side]["contributions"]:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Champion": row["champion"],
                            "Games": row["games"],
                            "Change in win chance (pp)": round(row["win_change"] * 100, 1),
                        }
                        for row in results[side]["contributions"]
                    ]
                ),
                hide_index=True,
                width="stretch",
                column_config={
                    "Change in win chance (pp)": st.column_config.NumberColumn(format="%+.1f"),
                },
            )
        else:
            st.write("No picks yet.")

undo_column, reset_column = st.columns(2)
undo_column.button("Undo", disabled=not actions, on_click=_undo, key="undo")
reset_column.button("Reset", on_click=_reset_board, key="reset")