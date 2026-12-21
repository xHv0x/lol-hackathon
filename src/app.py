import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pricing_v0 import list_champions, price_draft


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

blue_result, red_result = st.columns(2)
results = price_draft(blue_picks, red_picks)
for column, side, bans, picks in (
    (blue_result, "blue", blue_bans, blue_picks),
    (red_result, "red", red_bans, red_picks),
):
    with column:
        st.subheader(f"{side.title()} side")
        st.write("Bans: " + (", ".join(bans) if bans else "—"))
        st.write("Picks: " + (", ".join(picks) if picks else "—"))
        st.metric("Win chance", f"{results[side]['win']:.1%}")
        st.metric("Behind at 15", f"{results[side]['behind_15']:.1%}")
        st.metric("Win chance when behind", f"{results[side]['win_when_behind']:.1%}")

undo_column, reset_column = st.columns(2)
undo_column.button("Undo", disabled=not actions, on_click=_undo, key="undo")
reset_column.button("Reset", on_click=_reset_board, key="reset")