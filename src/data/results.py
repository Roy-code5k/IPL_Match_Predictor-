"""Actual outcomes of finished IPL matches, for showing next to a retrospective simulation.

A dedicated table, separate from the feature-building history the predictor uses:
this one keeps the full scorecard result (winner, margin, D/L, super over) and is
looked up by date and the two teams playing, which is unique for every decided
match in the dataset.

    table = MatchResults.load()                           # committed models/release-*/match_results.csv
    table.find(match_date="2019-05-12", team1="Mumbai Indians", team2="Chennai Super Kings")

`match_results.csv` is written by `src.models.release` (same RESULT_COLUMNS) from
data/processed/matches_clean.csv, and is committed under models/release-<version>/ so
it ships with the API in every environment, unlike the gitignored processed CSVs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data import mappings

# Independent of src.models.release (kept import-light: this module must not pull in
# matplotlib/sklearn just to read a CSV path). Mirror its RELEASE_VERSION if that changes.
ROOT = Path(__file__).resolve().parents[2]
RELEASE_VERSION = "1.0.0"
DEFAULT_PATH = ROOT / "models" / f"release-{RELEASE_VERSION}" / "match_results.csv"


@dataclass(frozen=True)
class ActualResult:
    """One decided match's real outcome."""

    match_id: int
    date: str
    season: int
    team1: str
    team2: str
    venue: str
    winner: str
    result: str | None       # "runs", "wickets" or "tie" (tie: resolved by super over)
    result_margin: float | None
    method: str | None       # "D/L" when Duckworth-Lewis decided the result
    super_over: bool


def _value(x):
    return None if pd.isna(x) else x


@dataclass
class MatchResults:
    """Finished-match outcomes, keyed by match date and the unordered pair of teams."""

    _by_key: dict[tuple[str, frozenset[str]], ActualResult]

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "MatchResults":
        df = pd.read_csv(path, parse_dates=["date"])
        by_key: dict[tuple[str, frozenset[str]], ActualResult] = {}
        for row in df.itertuples(index=False):
            team1, team2 = mappings.normalize_team(row.team1), mappings.normalize_team(row.team2)
            winner = mappings.normalize_team(row.winner)
            key = (row.date.date().isoformat(), frozenset((team1, team2)))
            by_key[key] = ActualResult(
                match_id=int(row.match_id),
                date=row.date.date().isoformat(),
                season=int(row.season),
                team1=team1,
                team2=team2,
                venue=mappings.normalize_venue(row.venue),
                winner=winner,
                result=_value(row.result),
                result_margin=None if pd.isna(row.result_margin) else float(row.result_margin),
                method=_value(row.method),
                super_over=bool(row.super_over),
            )
        return cls(_by_key=by_key)

    def find(self, *, match_date: str, team1: str, team2: str) -> ActualResult | None:
        """The real result of the match on `match_date` between team1 and team2, if any.

        Team names are normalized the same way the predictor does (aliases, whitespace);
        team order does not matter. Returns None for an unknown team, an unplayed date, or
        a date with no decided match between these two teams.
        """
        try:
            t1, t2 = mappings.normalize_team(team1), mappings.normalize_team(team2)
        except mappings.UnknownNameError:
            return None
        return self._by_key.get((match_date, frozenset((t1, t2))))
