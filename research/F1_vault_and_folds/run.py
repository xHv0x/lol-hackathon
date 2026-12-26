"""Run F1: key checks across derived/ tables, build vault and folds, print aggregates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.research.splits import (
    DEFAULT_ASSIGNMENT_PATH,
    DEFAULT_GAMES_PATH,
    GAME_KEY_COLS,
    build_and_save_splits,
    get_block_date_ranges,
    get_training_games_for_block,
    get_training_games_for_vault_group,
    get_vault_window_starts,
)

DERIVED_DIR = REPO_ROOT / "derived"
OUT_DIR = DERIVED_DIR / "research" / "F1"

TABLE_KEYS: dict[str, list[str]] = {
    "games.parquet": list(GAME_KEY_COLS),
    "quality_flags.parquet": list(GAME_KEY_COLS),
    "coverage_by_game.parquet": list(GAME_KEY_COLS),
    "consistency_checks.parquet": [*GAME_KEY_COLS, "team_id"],
    "participants.parquet": [*GAME_KEY_COLS, "team_id", "player_id"],
    "draft_actions.parquet": [*GAME_KEY_COLS, "order"],
    "state_grid.parquet": [*GAME_KEY_COLS, "team_id", "minute"],
    "objectives.parquet": [*GAME_KEY_COLS, "event_id"],
}

DRAFT_VAULT_MIN_GAMES = 40


def check_derived_keys(derived_dir: Path = DERIVED_DIR) -> list[dict]:
    """Check key uniqueness, nulls, orphans, and missing games across derived/ parquets."""
    games_df = pd.read_parquet(derived_dir / "games.parquet")
    game_set = set(games_df[list(GAME_KEY_COLS)].itertuples(index=False, name=None))

    results: list[dict] = []
    for filename, key_cols in TABLE_KEYS.items():
        path = derived_dir / filename
        df = pd.read_parquet(path)
        n_rows = len(df)
        n_null_key = int(df[key_cols].isna().any(axis=1).sum())
        n_dup = int(df.duplicated(subset=key_cols).sum())
        table_games = set(df[list(GAME_KEY_COLS)].itertuples(index=False, name=None))
        n_orphans = len(table_games - game_set)
        n_missing = len(game_set - table_games)
        results.append(
            {
                "table": filename,
                "rows": n_rows,
                "key": ", ".join(key_cols),
                "null_in_key": n_null_key,
                "duplicate_keys": n_dup,
                "distinct_games": len(table_games),
                "orphan_games": n_orphans,
                "missing_from_table": n_missing,
            }
        )
    return results


def main() -> None:
    key_report = check_derived_keys()
    print("=== KEY CHECKS (derived/*.parquet) ===")
    key_df = pd.DataFrame(key_report)
    print(key_df.to_string(index=False))

    has_issues = any(
        r["null_in_key"] > 0 or r["duplicate_keys"] > 0 or r["orphan_games"] > 0
        for r in key_report
    )
    if has_issues:
        raise RuntimeError(
            "Key check failed: duplicates, nulls in key, or orphan games detected. "
            "Stop and report before building splits."
        )

    assignment = build_and_save_splits(
        games_path=REPO_ROOT / DEFAULT_GAMES_PATH,
        output_path=REPO_ROOT / DEFAULT_ASSIGNMENT_PATH,
    )

    games = pd.read_parquet(REPO_ROOT / DEFAULT_GAMES_PATH)[
        [*GAME_KEY_COLS, "season", "league", "analysis_eligible"]
    ]
    qf = pd.read_parquet(DERIVED_DIR / "quality_flags.parquet")[
        [*GAME_KEY_COLS, "draft_eligible"]
    ]
    merged = assignment.merge(games, on=list(GAME_KEY_COLS), how="left").merge(
        qf, on=list(GAME_KEY_COLS), how="left"
    )
    merged["draft_eligible"] = merged["draft_eligible"].astype(bool)

    n_state = len(merged)
    n_draft = int(merged["draft_eligible"].sum())
    print(f"\nTotals: State universe = {n_state} games, Draft universe = {n_draft} games")
    assert n_state == 1697, f"Expected 1697 State games, got {n_state}"
    assert n_draft == 1628, f"Expected 1628 Draft games, got {n_draft}"

    # Vault summary per league group
    windows = get_vault_window_starts(assignment)
    vault_rows = []
    for lg in ("LCK", "LEC", "LCS", "LTA"):
        grp = merged[merged["league_group"] == lg]
        v_grp = grp[grp["split"] == "vault"]
        train_v = get_training_games_for_vault_group(assignment, lg)
        train_v_draft = int(
            train_v.merge(qf, on=list(GAME_KEY_COLS), how="left")["draft_eligible"].sum()
        )
        v_state = len(v_grp)
        v_draft = int(v_grp["draft_eligible"].sum())
        vault_rows.append(
            {
                "league_group": lg,
                "window_start": windows[lg],
                "total_state": len(grp),
                "vault_state": v_state,
                "vault_state_pct": round(100.0 * v_state / len(grp), 1),
                "total_draft": int(grp["draft_eligible"].sum()),
                "vault_draft": v_draft,
                "vault_draft_pct": round(100.0 * v_draft / int(grp["draft_eligible"].sum()), 1),
                "train_state": len(train_v),
                "train_draft": train_v_draft,
                "flag_under_40_draft": v_draft < DRAFT_VAULT_MIN_GAMES,
            }
        )
    vault_df = pd.DataFrame(vault_rows)
    print("\n=== VAULT SUMMARY PER LEAGUE GROUP ===")
    print(vault_df.to_string(index=False))

    # Counts per league group and season, State and Draft universes
    split_order = ["train_only", "tuning", "confirmation", "vault"]
    for label, sub in [("STATE UNIVERSE", merged), ("DRAFT UNIVERSE", merged[merged["draft_eligible"]])]:
        piv = (
            sub.pivot_table(
                index=["league_group", "season"],
                columns="split",
                values="game_id",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(columns=split_order, fill_value=0)
        )
        piv["total"] = piv.sum(axis=1)
        totals_row = piv.sum(axis=0).to_frame().T
        totals_row.index = pd.MultiIndex.from_tuples([("ALL", "all")], names=["league_group", "season"])
        piv_with_total = pd.concat([piv, totals_row])
        print(f"\n=== GAMES BY LEAGUE GROUP AND SEASON ({label}) ===")
        print(piv_with_total.to_string())

    # Block date ranges and sizes
    blocks_df = get_block_date_ranges(assignment)
    draft_per_block = (
        merged[merged["split"] != "vault"]
        .groupby("block")["draft_eligible"]
        .sum()
        .astype(int)
        .rename("n_draft_games")
    )
    blocks_df = blocks_df.merge(draft_per_block, on="block", how="left")
    train_state_list = []
    train_draft_list = []
    for _, row in blocks_df.iterrows():
        if row["split"] in ("tuning", "confirmation"):
            tr = get_training_games_for_block(assignment, int(row["block"]))
            tr_d = int(tr.merge(qf, on=list(GAME_KEY_COLS), how="left")["draft_eligible"].sum())
            train_state_list.append(len(tr))
            train_draft_list.append(tr_d)
        else:
            train_state_list.append(None)
            train_draft_list.append(None)
    blocks_df["train_state"] = pd.Series(train_state_list, dtype="Int64")
    blocks_df["train_draft"] = pd.Series(train_draft_list, dtype="Int64")
    print("\n=== DEVELOPMENT BLOCKS ===")
    print(blocks_df.to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "totals": {"state_games": n_state, "draft_games": n_draft},
        "key_checks": key_report,
        "vault_summary": vault_rows,
        "blocks": blocks_df.to_dict(orient="records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved assignment to {DEFAULT_ASSIGNMENT_PATH} and summary to derived/research/F1/summary.json")


if __name__ == "__main__":
    main()
