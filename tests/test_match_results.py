"""src.data.results: looking up the actual outcome of a decided match."""

import pandas as pd

from src.data.results import MatchResults


def write_csv(tmp_path, rows):
    path = tmp_path / "match_results.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def row(**overrides):
    base = {"match_id": 1, "date": "2019-05-12", "season": 2019, "team1": "Mumbai Indians",
            "team2": "Chennai Super Kings", "venue": "Wankhede Stadium, Mumbai",
            "winner": "Mumbai Indians", "result": "runs", "result_margin": 1,
            "method": None, "super_over": False, "is_playoff": True}
    base.update(overrides)
    return base


def test_finds_a_match_by_date_and_teams_regardless_of_order(tmp_path):
    table = MatchResults.load(write_csv(tmp_path, [row()]))
    forward = table.find(match_date="2019-05-12", team1="Mumbai Indians", team2="Chennai Super Kings")
    backward = table.find(match_date="2019-05-12", team1="Chennai Super Kings", team2="Mumbai Indians")
    assert forward == backward
    assert forward.winner == "Mumbai Indians" and forward.result == "runs" and forward.result_margin == 1.0


def test_team_aliases_are_normalized(tmp_path):
    table = MatchResults.load(write_csv(tmp_path, [
        row(team1="Kings XI Punjab", team2="Chennai Super Kings", winner="Kings XI Punjab")]))
    found = table.find(match_date="2019-05-12", team1="Punjab Kings", team2="Chennai Super Kings")
    assert found is not None and found.winner == "Punjab Kings"


def test_unknown_pair_date_or_team_returns_none(tmp_path):
    table = MatchResults.load(write_csv(tmp_path, [row()]))
    assert table.find(match_date="2019-05-13", team1="Mumbai Indians", team2="Chennai Super Kings") is None
    assert table.find(match_date="2019-05-12", team1="Mumbai Indians", team2="Rajasthan Royals") is None
    assert table.find(match_date="2019-05-12", team1="Mumbai Indians", team2="Not A Team") is None


def test_tie_keeps_the_super_over_winner(tmp_path):
    table = MatchResults.load(write_csv(tmp_path, [row(result="tie", result_margin=None, super_over=True)]))
    found = table.find(match_date="2019-05-12", team1="Mumbai Indians", team2="Chennai Super Kings")
    assert found.result == "tie" and found.result_margin is None and found.super_over is True


def test_committed_release_file_has_the_known_first_match():
    """models/release-1.0.0/match_results.csv is committed; this is a fixed historical fact."""
    table = MatchResults.load()
    found = table.find(match_date="2008-04-18", team1="Royal Challengers Bangalore",
                       team2="Kolkata Knight Riders")
    assert found is not None
    assert found.winner == "Kolkata Knight Riders"
    assert found.result == "runs" and found.result_margin == 140.0
    assert found.method is None and found.super_over is False
