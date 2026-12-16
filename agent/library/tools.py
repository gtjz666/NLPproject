"""Schemas and business rules for querying the course simulator."""

import json
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

SHANGHAI = timezone(timedelta(hours=8), "Asia/Shanghai")
DATA_PATH = Path(__file__).with_name("seats.json")
_CHINESE_FLOORS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_TIME_PATTERN = re.compile(r"^(\d{1,2}):(\d{2})$")
_ROOM_SUFFIX = re.compile(r"(?:\s*(?:阅览室|自习室|房间|室))+$")
SCOPE = {
    "library": {"type": "string", "description": "场馆正式名称，或 baoshan、qian"},
    "floor": {"type": "integer", "description": "楼层数字，例如三楼填 3"},
    "room": {"type": "string", "description": "房间 ID，例如 301"},
}


def _schema(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    _schema("get_library_info", "查询场馆、阅览室、开放时间和容量。列出全部场馆时可省略参数。", SCOPE, []),
    _schema(
        "query_seat_availability",
        "查询模拟可预约座位。查询当前时点时省略日期及起止时间，查询时段时三项都须提供。",
        {
            **SCOPE,
            "date": {"type": "string", "description": "上海日期，YYYY-MM-DD"},
            "start": {"type": "string", "description": "上海时间，24 小时制 HH:MM"},
            "end": {"type": "string", "description": "上海时间，24 小时制 HH:MM"},
        },
        ["library"],
    ),
]
TOOL_PROPERTIES = {item["function"]["name"]: item["function"]["parameters"]["properties"] for item in TOOLS}


class QueryError(ValueError):
    def __init__(self, code, message, *fields):
        super().__init__(message)
        self.code = code
        self.fields = list(fields)


def failure(code, message, fields=()):
    return {"ok": False, "simulated": True, "error": {"code": code, "message": message, "fields": list(fields)}}


def _room_info(room):
    return {"id": room["id"], "name": room["name"], "floor": room["floor"], "capacity": len(room["seats"])}


def _normalize_floor(value):
    if isinstance(value, bool):
        raise QueryError("invalid_arguments", "楼层参数应为整数，例如 2 或 3。", "floor")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip().rstrip("楼层Ff").strip()
        if cleaned.isdigit():
            return int(cleaned)
        if cleaned in _CHINESE_FLOORS:
            return _CHINESE_FLOORS[cleaned]
    raise QueryError("invalid_arguments", "请检查 floor 的参数类型或取值。", "floor")


def _normalize_room(value):
    if isinstance(value, bool):
        raise QueryError("invalid_arguments", "房间号参数应为字符串，例如 301。", "room")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str) and value.strip():
        cleaned = _ROOM_SUFFIX.sub("", value.strip()).strip()
        if cleaned:
            return cleaned
    raise QueryError("invalid_arguments", "请检查 room 的参数类型或取值。", "room")


def _normalize_time_str(raw, field):
    match = _TIME_PATTERN.match(raw.strip())
    if not match:
        raise QueryError("invalid_time", "时间须采用 24 小时制 HH:MM。", field)
    hour, minute = int(match.group(1)), int(match.group(2))
    try:
        parsed = time(hour=hour, minute=minute)
    except ValueError as error:
        raise QueryError("invalid_time", "时间须采用 24 小时制 HH:MM。", field) from error
    return parsed, parsed.isoformat(timespec="minutes")


class LibraryTools:
    def __init__(self, path=DATA_PATH):
        self.path = Path(path)

    def call(self, name, arguments, now):
        """Return the normalized query alongside the result for the call trace."""
        normalized = {}
        try:
            if name not in TOOL_PROPERTIES:
                raise QueryError("unknown_tool", "系统不提供该工具。")
            if not isinstance(arguments, dict):
                raise QueryError("invalid_arguments", "工具参数必须是 JSON 对象。")
            for field, value in arguments.items():
                property_ = TOOL_PROPERTIES[name].get(field)
                if property_ is None:
                    raise QueryError("invalid_arguments", "工具参数包含未定义字段。", field)
                if field == "floor":
                    normalized[field] = _normalize_floor(value)
                elif field == "room":
                    normalized[field] = _normalize_room(value)
                elif property_["type"] == "string" and type(value) is str and value.strip():
                    normalized[field] = value.strip()
                elif property_["type"] == "integer" and type(value) is int:
                    normalized[field] = value
                else:
                    raise QueryError("invalid_arguments", f"请检查 {field} 的参数类型或取值。", field)

            corpus = json.loads(self.path.read_text(encoding="utf-8"))
            if name == "query_seat_availability" and "library" not in normalized:
                raise QueryError("library_required", "请提供要查座位的场馆。", "library")
            libraries = self._scope(corpus["libraries"], normalized)
            opens = corpus["opens"]
            closes = corpus["closes"]
            if name == "get_library_info":
                data = {
                    "opens": opens, "closes": closes,
                    "libraries": [
                        {"id": lib["id"], "name": lib["name"],
                         "floors": sorted({room["floor"] for room in rooms}),
                         "rooms": [_room_info(room) for room in rooms]}
                        for lib, rooms in libraries
                    ],
                }
            else:
                lib, rooms = libraries[0]
                data = self._availability(lib, rooms, normalized, now.astimezone(SHANGHAI), opens, closes)
            return normalized, {"ok": True, "simulated": True, "data": data}
        except QueryError as error:
            return normalized, failure(error.code, str(error), error.fields)
        except (OSError, ValueError, KeyError, TypeError):
            return normalized, failure("data_unavailable", "模拟座位数据读取失败，请稍后再试。")

    @staticmethod
    def _scope(libraries, selection):
        name = selection.get("library")
        floor = selection.get("floor")
        room = selection.get("room")
        if name is None:
            if floor is not None or room is not None:
                raise QueryError("library_required", "请先指定场馆。", "library")
            return [(lib, lib["rooms"]) for lib in libraries]
        match = next(
            (
                lib for lib in libraries
                if name.strip().lower() in {item.lower() for item in (lib["id"], lib["name"], *lib["aliases"])}
            ),
            None,
        )
        if match is None:
            names = "、".join(lib["name"] for lib in libraries)
            raise QueryError("invalid_library", f"暂不支持该场馆，请选择 {names}。", "library")
        selection["library"] = match["id"]
        floor_rooms = [item for item in match["rooms"] if floor is None or item["floor"] == floor]
        if not floor_rooms:
            available_floors = sorted({item["floor"] for item in match["rooms"]})
            floor_hint = "或".join(f"{f}楼" for f in available_floors)
            raise QueryError("invalid_floor", f"{match['name']}没有这个模拟楼层，请选择{floor_hint}。", "floor")
        rooms = [
            item for item in floor_rooms
            if room is None or item["id"] == room or _ROOM_SUFFIX.sub("", item["name"]).strip() == room
        ]
        if not rooms:
            room_ids = "、".join(item["id"] for item in floor_rooms)
            raise QueryError("invalid_room", f"所选场馆或楼层中没有这个模拟房间（可选：{room_ids}）。", "room", "floor")
        if room is not None:
            selection["room"] = rooms[0]["id"]
        return [(match, rooms)]

    @staticmethod
    def _availability(library, rooms, selection, now, opens, closes):
        window = {"date", "start", "end"} & selection.keys()
        if window and len(window) != 3:
            raise QueryError("incomplete_window", "请补全查询日期和起止时间。", *sorted({"date", "start", "end"} - window))
        lower, upper = time.fromisoformat(opens), time.fromisoformat(closes)
        point = not window
        if point:
            query_date, start, end = now.date(), now.time(), now.time()
        else:
            try:
                query_date = date.fromisoformat(selection["date"])
                if query_date.isoformat() != selection["date"]:
                    raise ValueError
            except ValueError as error:
                raise QueryError("invalid_date", "日期须采用 YYYY-MM-DD。", "date") from error
            start, start_text = _normalize_time_str(selection["start"], "start")
            end, end_text = _normalize_time_str(selection["end"], "end")
            selection["start"] = start_text
            selection["end"] = end_text
            if start >= end:
                raise QueryError("invalid_interval", "开始时间必须早于结束时间。", "start", "end")
        day = (query_date - now.date()).days
        if day not in (0, 1):
            raise QueryError("date_out_of_range", "模拟数据只支持今天和明天。", "date")
        if not (lower <= start < upper and end <= upper):
            if point:
                raise QueryError(
                    "outside_open_hours",
                    f"当前时间（{now.strftime('%H:%M')}）处于闭馆时段，模拟开放时间为 {opens}–{closes}；您可以指定今天或明天 {opens}–{closes} 内的具体时段查询。",
                )
            raise QueryError("outside_open_hours", f"所选时段超出模拟开放时间，请查询 {opens}–{closes} 内的时段。", "start", "end")

        result = []
        for room in rooms:
            occupied = set()
            for booking in room["reservations"]:
                if booking["day"] != day:
                    continue
                booked_start, booked_end = time.fromisoformat(booking["start"]), time.fromisoformat(booking["end"])
                overlaps = booked_start <= start < booked_end if point else booked_start < end and booked_end > start
                if overlaps:
                    occupied.add(booking["seat"])
            disabled = set(room["disabled"])
            occupied -= disabled
            available = [seat for seat in room["seats"] if seat not in occupied | disabled]
            result.append({
                **_room_info(room), "available_count": len(available), "available_seats": available,
                "reserved_seats": sorted(occupied), "disabled_seats": sorted(disabled),
            })
        data = {
            "library": library["id"], "library_name": library["name"],
            "date": query_date.isoformat(), "mode": "current" if point else "interval",
            "rooms": result, "capacity": sum(room["capacity"] for room in result),
            "available_count": sum(room["available_count"] for room in result),
            "available_seats": [
                {"room": room["id"], "seat": seat} for room in result for seat in room["available_seats"]
            ],
        }
        if point:
            data["at"] = now.isoformat(timespec="seconds")
        else:
            data.update(start=selection["start"], end=selection["end"])
        return data
