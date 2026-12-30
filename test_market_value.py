import unittest

import pandas as pd

from market_value import forecast_rows, split_seasons, with_match_form


def valuations(records):
    frame = pd.DataFrame(records, columns=["player_id", "date", "market_value_in_eur"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


class BenchmarkTest(unittest.TestCase):
    def test_next_actual_update_and_temporal_split(self):
        source = valuations([
            (1, "2024-10-01", 100), (1, "2025-01-01", 200),
            (1, "2025-07-03", 300), (1, "2025-10-01", 400),
            (1, "2026-07-01", 500), (1, "2026-10-01", 600),
        ])
        train, test = split_seasons(forecast_rows(source))
        self.assertEqual(train["target_value"].tolist(), [200])
        self.assertEqual(test["target_value"].tolist(), [400])
        self.assertEqual(test["market_value_in_eur"].tolist(), [300])

    def test_zero_target_is_excluded_without_skipping_forward(self):
        source = valuations([
            (1, "2025-10-01", 100), (1, "2025-11-01", 0), (1, "2025-12-01", 300),
        ])
        self.assertTrue(forecast_rows(source).empty)

    def test_form_excludes_same_day_future_and_other_players(self):
        source = valuations([(1, "2025-10-01", 100), (1, "2025-12-01", 200)])
        matches = pd.DataFrame(
            [
                (1, "2025-07-02", 90, 6, 0),
                (1, "2025-07-03", 12, 1, 0),  # Exactly 90 days before forecast.
                (1, "2025-09-30", 30, 2, 1),
                (1, "2025-10-01", 60, 8, 1),
                (1, "2025-10-02", 60, 9, 0),
                (2, "2025-09-30", 90, 4, 0),
            ],
            columns=["player_id", "date", "minutes_played", "goals", "assists"],
        )
        matches["date"] = pd.to_datetime(matches["date"])
        row = with_match_form(forecast_rows(source), matches).iloc[0]
        self.assertEqual((row["appearances_90d"], row["minutes_played_90d"]), (2, 42))
        self.assertEqual((row["goals_90d"], row["assists_90d"]), (3, 1))
        self.assertEqual(row["goals_365d"], 9)
