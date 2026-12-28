# Champion labeling guide (owner)

Agreed 2026-12-28 (`DECISIONS.md` D-013). The owner's game hypotheses (H1–H3 in `docs/IDEAS.md`) need champion characteristics the data doesn't contain. The owner supplies them from knowledge of pro play, **before any champion outcome is seen**. That way the labels can't be fitted to the results.

## The sheet

`derived/research/labels/champion_labels.csv`. It is local only: it lists champions from the GRID data, so it is never committed. It opens in Excel.

- One row per champion picked in the data: 154 rows, sorted by main role, then by picks.
- `main_role` and `other_roles` come from F2's inferred roles; `other_roles` lists any role with at least 10% of the champion's picks. `picks` is the number of games picked.
- **There are no win rates or other outcomes in the sheet, on purpose.** Don't look them up while labeling.

## The three columns to fill in

Judge each champion **as played in pro play in 2025–26, in its main role.** If it plays very differently in another role, say so in `notes`.

| Column | Values | Meaning |
|---|---|---|
| `scaling` | 1 / 2 / 3 | 1 = early: strongest before about 20 minutes, falls off. 2 = neutral. 3 = late: needs items and levels, strongest after about 30 minutes. |
| `engage` | 0 / 1 / 2 | 0 = can't start a fight. 1 = some: can start fights in the right situation, or follows up well. 2 = primary: reliably starts fights from range or on a target of its choosing. |
| `hard_cc` | 0 / 1 / 2 | Hard crowd control (stun, knock-up, suppression, root, charm, taunt). 0 = little or none. 1 = some. 2 = a lot, or very reliable. |

Leave `notes` blank unless something matters, for example "engage only with ultimate" or "plays as late scaler in mid, early in top".

## Rules

- Label all 154. Rare champions (few picks) can be quick; they carry little weight anyway.
- Use the full scale; don't put everything at the middle value.
- **Once handed in, the labels are frozen.** Record the date. If a label is changed after any result is seen, the change and the reason go into `DECISIONS.md`, and any test that used the old labels is reported both ways.
- Rough time: about two hours.

## How they're used

A composition's score is the average of its five champions' labels, for example the average `scaling` of a team's draft. Each hypothesis is then one pre-registered test on one score:

- **H1:** scaling drives exposure (B4).
- **H2:** engage drives recovery (B5).
- **H3:** engage × crowd control helps recovery (B5, secondary).

A6 also checks how stable these composition scores are, next to per-champion effects. Alongside the labels, empirical profiles from the data (for example a champion's share of team gold at 10 and 20 minutes) are built inside each training fold. Agreement or disagreement between the two sources is itself a finding.
