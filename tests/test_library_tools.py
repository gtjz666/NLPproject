import shutil
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.library.tools import DATA_PATH, SHANGHAI, LibraryTools


class LibraryToolsTest(unittest.TestCase):
    now = datetime(2026, 12, 14, 10, tzinfo=SHANGHAI)

    def setUp(self):
        self.tools = LibraryTools()

    def call(self, tool="query_seat_availability", at=None, **kwargs):
        return self.tools.call(tool, kwargs, at or self.now)[1]

    def tomorrow(self, **changes):
        return self.call(**{"library": "钱伟长馆", "room": "301", "date": "2026-12-15",
                            "start": "14:00", "end": "16:00", **changes})

    def test_list_both_libraries_and_room_capacity(self):
        data = self.call("get_library_info")["data"]
        self.assertEqual([lib["id"] for lib in data["libraries"]], ["baoshan", "qian"])
        self.assertTrue(all(lib["floors"] == [2, 3] for lib in data["libraries"]))
        scoped = self.call("get_library_info", library="钱伟长馆", floor=3)["data"]
        self.assertEqual(scoped["libraries"][0]["rooms"][0]["capacity"], 4)

    def test_interval_excludes_conflicts_and_disabled_seats(self):
        data = self.tomorrow()["data"]
        self.assertEqual(data["date"], "2026-12-15")
        self.assertEqual(data["available_count"], 2)
        room = data["rooms"][0]
        self.assertEqual(room["available_seats"], ["001", "004"])
        self.assertEqual(room["reserved_seats"], ["002"])
        self.assertEqual(room["disabled_seats"], ["003"])

    def test_half_open_boundary_and_closing_time(self):
        data = self.tomorrow(start="16:00", end="22:00")["data"]
        self.assertEqual(data["rooms"][0]["available_seats"], ["001", "002", "004"])
        at_close = self.now.replace(hour=22)
        self.assertEqual(self.call(at=at_close, library="qian")["error"]["code"], "outside_open_hours")

    def test_full_room_is_success_with_zero_seats(self):
        result = self.tomorrow(library="baoshan", room="202")
        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["available_count"], 0)
        self.assertEqual(result["data"]["available_seats"], [])

    def test_current_aggregation_preserves_room_and_seat_identity(self):
        result = self.call(library="校本部", floor=2, at=self.now.astimezone(timezone.utc))
        self.assertTrue(result["ok"])
        data = result["data"]
        self.assertEqual((data["capacity"], data["available_count"]), (8, 7))
        self.assertIn({"room": "201", "seat": "002"}, data["available_seats"])
        self.assertIn({"room": "202", "seat": "002"}, data["available_seats"])
        self.assertEqual(data["at"], "2026-12-14T10:00:00+08:00")

    def test_scope_and_parameter_errors(self):
        for params, expected in [
            ({"floor": 3}, "library_required"),
            ({"library": "别馆"}, "invalid_library"),
            ({"library": "qian", "floor": 9}, "invalid_floor"),
            ({"library": "qian", "floor": 2, "room": "301"}, "invalid_room"),
            ({"library": "qian", "room": "202"}, "invalid_room"),
            ({"library": "qian", "floor": True}, "invalid_arguments"),
            ({"library": "qian", "date": "2026-12-15"}, "incomplete_window"),
        ]:
            with self.subTest(params=params):
                self.assertEqual(self.call(**params)["error"]["code"], expected)
        self.assertEqual(self.call("get_library_info", room="301")["error"]["code"], "library_required")

    def test_invalid_windows(self):
        for params, expected in [
            ({"date": "2026-12-16"}, "date_out_of_range"),
            ({"date": "2026-02-31"}, "invalid_date"),
            ({"end": "13:00"}, "invalid_interval"),
            ({"start": "07:00"}, "outside_open_hours"),
            ({"start": "14:00+08:00"}, "invalid_time"),
        ]:
            with self.subTest(params=params):
                self.assertEqual(self.tomorrow(**params)["error"]["code"], expected)

    def test_relative_dates_and_unicode_path(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp) / "本地 测试"
            directory.mkdir()
            path = Path(shutil.copyfile(DATA_PATH, directory / "数据.json"))
            self.tools = LibraryTools(path)
            result = self.call(library="qian", room="301", at=self.now.replace(day=31),
                               date="2027-01-01", start="14:00", end="16:00")
            self.assertEqual(result["data"]["available_count"], 2)
            path.unlink()
            self.assertEqual(self.call("get_library_info")["error"]["code"], "data_unavailable")
