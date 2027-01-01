"""Tier numbers shared by training, validation, the spec test and the dashboard.

Generated levels come in seven tiers that climb from plain rooms (1) to levels like real maps (7), see doomai.maps.ladder.
Until 2027-01-01 they were 1 combat, 2 rooms, 3 one keycard, 4 two keycards in either order, 5 the gauntlet, 6 a bigger
gauntlet, 7 the complex gauntlet (generate_classic): results from before then are not comparable. Tiers 1, 2, 3 and 5 stood in
for the official scorer's four categories (docs/EVALUATION.md) and keep their weights in the score. Other numbers tag where a game came from:
8 Freedoom, 9 community packs, 10 real maps started near the exit (practice), 11-14 the curated pool
(10 + the official category each pool map was labelled with), 15 the spec test's classic tier 3 row with mechanics,
16 and 17 are unused: 2026-12-22-gru-arenas and 2027-01-01-gru-arenas-kill-to-exit logged kill-to-win practice there, removed since;
18 levels in the second style, scattered
rooms (doomai.maps.scatter): practice levels of any tier 2-7, and a test row with tier 5's contents;
19 scattered levels with real-map features (doomai.maps.terrain), practice only.

Before the 7-tier split there were four generated tiers; old tier 4 is today's tier 5 and the old "complex
tier 4" is tier 7. practice_row_now and spec_record_now read records written then in today's numbers.
"""

from __future__ import annotations

TIER_COUNT = 7
OFFICIAL_TIERS = {1: 1, 2: 2, 3: 3, 4: 5}  # official category -> the generated tier that stands in for it
FREEDOOM = 8
PACKS = 9
NEAR_EXIT = 10
POOL_BASE = 10
MECHANICS_ROW = 15
SCATTER = 18
TERRAIN = 19

OLD_TIER_COUNT = 4
# diag.jsonl practice tiers before the split: 4 gauntlet, 5 Freedoom, 6 complex, 7 packs, 8 near exit.
OLD_PRACTICE = {"4": "5", "5": "8", "6": "7", "7": "9", "8": "10"}
# spec-test rows before the split: 4 gauntlet, 7 tier 3 with mechanics, 8 complex, 9 Freedoom, 10 packs.
OLD_SPEC = {4: 5, 7: 15, 8: 7, 9: 8, 10: 9}


def practice_row_now(row: dict) -> dict:
    """A diag.jsonl row in today's tier numbers (rows from before the split have 4-entry curriculum lists)."""
    if len(row.get("difficulty") or []) != OLD_TIER_COUNT:
        return row
    row = dict(row)
    row["tiers"] = {OLD_PRACTICE.get(t, t): s for t, s in row.get("tiers", {}).items()}
    for key in ("difficulty", "combat", "tier_weights"):
        if row.get(key) is not None:
            t1, t2, t3, old4 = row[key]
            row[key] = [t1, t2, t3, None, old4, None, None]
    return row


def spec_record_now(record: dict) -> dict:
    """A spec-test record in today's tier numbers (old records call tier 4 "Full gauntlet")."""
    tiers = record.get("summary", {}).get("tiers", {})
    if tiers.get("4", {}).get("name") != "Full gauntlet":
        return record
    record = dict(record, summary=dict(record["summary"]))
    record["summary"]["tiers"] = {str(OLD_SPEC.get(int(t), int(t))): s for t, s in tiers.items()}
    record["maps"] = [dict(m, tier=OLD_SPEC.get(m["tier"], m["tier"])) for m in record.get("maps", [])]
    return record
