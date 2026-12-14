import json
import unittest
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.library.dialog import LibraryAgent
from agent.library.tools import SHANGHAI, LibraryTools


def model_call(name, arguments, identifier="call-one"):
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"role": "assistant", "content": None, "tool_calls": [
        {"type": "function", "id": identifier, "function": {"name": name, "arguments": raw}}
    ]}


class ScriptedModel:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.requests = []

    def chat_with_tools(self, messages, tools, *, allow_calls):
        self.requests.append((deepcopy(messages), tools, allow_calls))
        turn = next(self.turns)
        if isinstance(turn, Exception):
            raise turn
        return {"role": "assistant", "content": turn} if isinstance(turn, str) else turn


class LibraryAgentTest(unittest.TestCase):
    def setUp(self):
        self.seats = {"library": "钱伟长馆", "room": "301", "date": "2026-12-15",
                      "start": "14:00", "end": "16:00"}

    def agent(self, *turns, tools=None):
        self.model = ScriptedModel(*turns)
        return LibraryAgent(self.model, tools=tools,
                            clock=lambda: datetime(2026, 12, 14, 10, tzinfo=SHANGHAI))

    def test_native_calls_and_same_id_tool_feedback(self):
        agent = self.agent(model_call("query_seat_availability", self.seats), "模拟可预约 2 座，001、004。")
        response = agent.ask("钱伟长馆301明天下午两点到四点")
        self.assertEqual(response["status"], "answered")
        record, = response["trace"]
        self.assertEqual(record["normalized_arguments"]["library"], "qian")
        self.assertEqual(record["result"]["data"]["available_count"], 2)
        messages, tools, _ = self.model.requests[-1]
        self.assertEqual([item["function"]["name"] for item in tools],
                         ["get_library_info", "query_seat_availability"])
        self.assertEqual(messages[-1]["tool_call_id"], messages[-2]["tool_calls"][0]["id"])
        self.assertEqual(json.loads(messages[-1]["content"]), record["result"])

    def test_clarification_follow_up_and_reset(self):
        agent = self.agent(
            "【澄清】请问哪个场馆？",
            model_call("query_seat_availability", {"library": "qian", "floor": 3}), "三楼模拟座位。",
            "【澄清】请问哪个场馆？",
        )
        self.assertEqual(agent.ask("三楼还有空位吗？")["status"], "clarify")
        self.assertEqual(agent.ask("钱伟长馆")["status"], "answered")
        self.assertEqual(self.model.requests[1][0][1]["content"], "三楼还有空位吗？")
        self.assertEqual(agent.confirmed, {"library": "qian", "floor": 3})
        agent.reset()
        agent.ask("二楼呢？")
        self.assertEqual(len(self.model.requests[-1][0]), 2)
        self.assertEqual(agent.confirmed, {})

    def test_floor_follow_up_uses_scope_from_previous_turn(self):
        next_room = {key: value for key, value in self.seats.items() if key != "room"}
        next_room["floor"] = 2
        agent = self.agent(model_call("query_seat_availability", self.seats), "模拟 301 可预约 2 座。",
                           model_call("query_seat_availability", next_room), "二楼模拟空位。")
        agent.ask("明天查询 301")
        previous = self.model.requests[1][0][0]["content"]
        self.assertIn("明天 2026-12-15", previous)
        result = agent.ask("那二楼呢？")
        self.assertIn('"room": "301"', self.model.requests[2][0][0]["content"])
        self.assertEqual(result["trace"][0]["result"]["data"]["available_count"], 3)
        self.assertNotIn("room", agent.confirmed)

    def test_invalid_arguments_and_unknown_tool_are_traced(self):
        for tool, params, code in [
            ("query_seat_availability", "{", "invalid_arguments"),
            ("reserve_seat", {}, "unknown_tool"),
        ]:
            with self.subTest(tool=tool):
                agent = self.agent(model_call(tool, params), "编造的回答")
                response = agent.ask("请查询")
                self.assertEqual(response["status"], "error")
                self.assertEqual(response["trace"][0]["result"]["error"]["code"], code)
                self.assertNotIn("编造", response["answer"])

    def test_missing_data_and_model_recovery(self):
        with TemporaryDirectory() as temp:
            agent = self.agent(model_call("get_library_info", {}), "有九个图书馆。",
                               tools=LibraryTools(Path(temp) / "missing.json"))
            failed = agent.ask("有几个馆？")
            self.assertEqual(failed["trace"][0]["result"]["error"]["code"], "data_unavailable")
            self.assertNotIn("九", failed["answer"])
        agent = self.agent(ConnectionError("connection interrupted"),
                           model_call("get_library_info", {}), "可查询两个模拟图书馆。")
        self.assertEqual(agent.ask("有几个馆？")["status"], "error")
        self.assertEqual(agent.ask("再查一次")["status"], "answered")

    def test_no_claim_without_tools_and_out_of_scope(self):
        agent = self.agent("有 999 个座位。", "【说明】系统只支持查询。")
        response = agent.ask("有座吗")
        self.assertEqual(response["status"], "clarify")
        self.assertNotIn("999", response["answer"])
        response = agent.ask("帮我预约")
        self.assertEqual(response["trace"], [])
        self.assertIn("查询", response["answer"])

    def test_tool_calls_are_bounded(self):
        agent = self.agent(*(model_call("get_library_info", {}, f"call-{i}") for i in range(4)))
        result = agent.ask("有哪个馆？")
        self.assertEqual(result["status"], "error")
        self.assertEqual(len(result["trace"]), 3)
        self.assertFalse(self.model.requests[-1][-1])
