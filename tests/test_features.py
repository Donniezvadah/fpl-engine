"""Feature pipeline: cross-season continuity and no-leakage guarantees."""

import pandas as pd

from fpl_engine.models.features import PLAYER_KEY, compute_features


def _fixtures(season_events: list[tuple[str, int, int]]) -> pd.DataFrame:
    """One finished fixture per (season, event) with a fixed 2-1 scoreline."""
    rows = []
    for season, event, fid in season_events:
        rows.append(
            {
                "season": season,
                "fixture_id": fid,
                "event": event,
                "team_h": 1,
                "team_a": 2,
                "team_h_score": 2,
                "team_a_score": 1,
                "team_h_difficulty": 3,
                "team_a_difficulty": 3,
                "finished": True,
                "kickoff_time": pd.Timestamp("2026-01-01"),
            }
        )
    return pd.DataFrame(rows)


def _pgw(season: str, player_id: int, code: int, event: int, fid: int, **stats) -> dict:
    row = {
        "season": season,
        "player_id": player_id,
        "code": code,
        "fixture_id": fid,
        "event": event,
        "team_id": 1,
        "opponent_team": 2,
        "was_home": True,
        "position": 3,
        "minutes": 90,
        "started": 1,
        "total_points": 0,
        "goals_scored": 0,
        "assists": 0,
        "clean_sheets": 0,
        "goals_conceded": 0,
        "own_goals": 0,
        "penalties_saved": 0,
        "penalties_missed": 0,
        "yellow_cards": 0,
        "red_cards": 0,
        "saves": 0,
        "bonus": 0,
        "bps": 0,
        "defensive_contribution": 0,
        "expected_goals": 0.0,
        "expected_assists": 0.0,
        "expected_goal_involvements": 0.0,
        "expected_goals_conceded": 0.0,
        "influence": 0.0,
        "creativity": 0.0,
        "threat": 0.0,
        "ict_index": 0.0,
        "value": 50,
        "selected": 1000,
        "transfers_in": 0,
        "transfers_out": 0,
    }
    row.update(stats)
    return row


class TestCrossSeasonContinuity:
    """A player's element id changes between seasons but `code` does not, so
    last season's form must carry into the new season's first gameweek."""

    N_PRIOR = 20  # a realistic partial season of history

    def build(self) -> pd.DataFrame:
        # Same player: id 100 in 2025-26 (prolific), id 7 in 2026-27 (no data yet).
        rows = [
            _pgw("2025-26", 100, 555, ev, ev, expected_goals=0.8, goals_scored=1)
            for ev in range(1, self.N_PRIOR + 1)
        ]
        rows.append(_pgw("2026-27", 7, 555, 1, 101, minutes=0))  # upcoming fixture
        fixtures = _fixtures(
            [("2025-26", ev, ev) for ev in range(1, self.N_PRIOR + 1)]
            + [("2026-27", 1, 101)]
        )
        return compute_features(pd.DataFrame(rows), fixtures)

    def test_new_season_row_inherits_last_season_form(self):
        feats = self.build()
        new = feats[(feats["season"] == "2026-27") & (feats["event"] == 1)].iloc[0]
        # Prolific last season (0.8 xG/90) must not be reset to the league prior.
        assert new["xg90"] > 0.5
        assert new["roll8_minutes"] == 90.0
        assert new["roll4_started"] == 1.0

    def test_identity_key_is_the_stable_code(self):
        feats = self.build()
        assert set(feats[PLAYER_KEY].unique()) == {555}

    def test_player_without_code_is_isolated(self):
        rows = [
            _pgw("2025-26", 100, 555, 1, 1, expected_goals=0.9),
            _pgw("2026-27", 7, None, 1, 101, minutes=0),
        ]
        feats = compute_features(
            pd.DataFrame(rows), _fixtures([("2025-26", 1, 1), ("2026-27", 1, 101)])
        )
        # Distinct keys: the code-less row must not inherit another player's form.
        assert feats[PLAYER_KEY].nunique() == 2
        new = feats[feats["season"] == "2026-27"].iloc[0]
        assert new["roll8_minutes"] == 0.0

    def test_end_of_season_rotation_does_not_sink_carryover(self):
        """A nailed starter rested for the final gameweeks must still read as a
        starter in the new season — the flaw that put Haaland at 53% to start."""
        rows = [_pgw("2025-26", 100, 777, ev, ev) for ev in range(1, 35)]
        # Final two matches rested (dead rubbers).
        rows += [
            _pgw("2025-26", 100, 777, ev, ev, minutes=0, started=0)
            for ev in range(35, 37)
        ]
        rows.append(_pgw("2026-27", 9, 777, 1, 201, minutes=0))
        fixtures = _fixtures(
            [("2025-26", ev, ev) for ev in range(1, 37)] + [("2026-27", 1, 201)]
        )
        feats = compute_features(pd.DataFrame(rows), fixtures)
        new = feats[feats["season"] == "2026-27"].iloc[0]
        # 34 starts in 36 => ~0.94, not the 0.5 a trailing window would give.
        assert new["roll4_started"] > 0.85
        assert new["roll8_minutes"] > 80.0


class TestNoLeakage:
    def test_features_exclude_the_current_match(self):
        # A player who blanks then hauls: the haul row's features must not see it.
        rows = [
            _pgw("2025-26", 1, 11, 1, 1, goals_scored=0, expected_goals=0.0, total_points=2),
            _pgw("2025-26", 1, 11, 2, 2, goals_scored=3, expected_goals=2.5, total_points=20),
        ]
        feats = compute_features(
            pd.DataFrame(rows), _fixtures([("2025-26", 1, 1), ("2025-26", 2, 2)])
        )
        haul = feats[feats["event"] == 2].iloc[0]
        first = feats[feats["event"] == 1].iloc[0]
        # GW2's xg90 reflects only GW1 (0.0 xG), shrunk toward the prior — well
        # below what including its own 2.5 xG would produce.
        assert haul["xg90"] < 0.2
        assert first["roll8_minutes"] == 0.0  # nothing before the first match


class TestFutureRowsDoNotDegrade:
    """Placeholder rows for unplayed fixtures must not feed their own zeros back
    into the rolling windows — that made every later gameweek in a plan look
    worse than the one before it."""

    def build(self, n_future: int = 6) -> pd.DataFrame:
        rows = [_pgw("2026-27", 5, 900, 1, 1, minutes=90, started=1)]
        rows += [
            {**_pgw("2026-27", 5, 900, ev, 100 + ev, minutes=0, started=0), "synthetic": True}
            for ev in range(2, 2 + n_future)
        ]
        rows[0]["synthetic"] = False
        fixtures = _fixtures(
            [("2026-27", 1, 1)] + [("2026-27", ev, 100 + ev) for ev in range(2, 2 + n_future)]
        )
        return compute_features(pd.DataFrame(rows), fixtures)

    def test_availability_form_is_flat_across_the_horizon(self):
        feats = self.build()
        future = feats[feats["synthetic"].fillna(False)].sort_values("event")
        for col in ("roll4_minutes", "roll8_minutes", "roll4_started", "last1_minutes"):
            assert future[col].nunique() == 1, f"{col} drifts across the horizon"

    def test_a_regular_starter_still_reads_as_one_in_the_last_gameweek(self):
        feats = self.build()
        last = feats[feats["synthetic"].fillna(False)].sort_values("event").iloc[-1]
        assert last["roll4_minutes"] > 50.0
        assert last["roll4_started"] > 0.5

    def test_real_history_is_untouched(self):
        feats = self.build()
        real = feats[~feats["synthetic"].fillna(False)]
        # The one real row has nothing before it, so its window is still empty.
        assert real["roll4_minutes"].iloc[0] == 0.0


class TestLiveMatchesTraining:
    """Features for upcoming fixtures must mean what they meant in training."""

    def test_upcoming_fixture_gets_real_team_form(self):
        fx = _fixtures([("2026-27", 1, 1), ("2026-27", 2, 2), ("2026-27", 3, 3)])
        fx["finished"] = [True, True, False]
        df = pd.DataFrame([_pgw("2026-27", 1, 100, gw, gw) for gw in (1, 2, 3)])
        live = compute_features(df, fx).set_index("event").loc[3]
        # Team 1 won both matches 2-1; the old fallback gave every club 1.4.
        assert live["team_goals_for_r6"] == 2.0
        assert live["team_goals_against_r6"] == 1.0
        assert live["opp_goals_for_r6"] == 1.0

    def test_ownership_is_a_fraction_of_managers(self):
        fx = _fixtures([("2026-27", 1, 1)])
        # 15 players picked by all 1000 managers' worth of slots: 14 at 1000, two at 500.
        picks = [1000] * 14 + [500, 500]
        df = pd.DataFrame(
            [_pgw("2026-27", i, 100 + i, 1, 1, selected=n) for i, n in enumerate(picks)]
        )
        own = compute_features(df, fx).sort_values("player_id")["own_pct"]
        assert own.iloc[0] == 1.0
        assert own.iloc[-1] == 0.5

    def test_unrecorded_stat_does_not_drag_the_rate_down(self):
        """Defensive contributions are stored as 0 before the rule existed."""
        old = [("2024-25", gw, gw) for gw in range(1, 11)]
        fx = _fixtures([*old, ("2025-26", 1, 101)])
        df = pd.DataFrame(
            [_pgw(s, 1, 100, gw, fid) for s, gw, fid in old]
            + [_pgw("2025-26", 1, 100, 1, 101, defensive_contribution=12)]
        )
        out = compute_features(df, fx)
        assert out[out["season"] == "2025-26"]["defcon90"].iloc[0] == 6.0  # league prior
