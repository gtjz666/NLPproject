"""Orchestrate native model calls over the two read-only tools."""

import json
import logging
from datetime import datetime, timedelta

from agent.library.tools import SHANGHAI, TOOLS, LibraryTools, failure

logger = logging.getLogger(__name__)
MAX_TOOL_CALLS = 3
SYSTEM_PROMPT = """你是上海大学课程演示中的图书馆座位查询助手。所有业务数据均为模拟数据。
场馆仅限宝山校本部图书馆（baoshan）和钱伟长图书馆（qian）。
用 get_library_info 查场馆、房间、开放时间和容量，用 query_seat_availability 查可预约座位。
你必须通过当前轮工具结果获得数据。只读查询，不接受预约或取消，也不处理其他领域问题。
如果条件不够，先澄清，回复以【澄清】开头。首次询问座位却没说场馆时，问用户选择哪一个。
超出本助手功能时，回复以【说明】开头，建议用户查询可预约座位或场馆信息。
可继承下方已确认条件和待补充问题。用户明确换馆或换楼层时，清除不再适用的旧房间；
换馆时也清除旧楼层。仅缺少场馆、房间、日期等条件时，用户的下一句可能只补这项。
遇到日期和时段，用给定的上海日期换算为 YYYY-MM-DD 和 24 小时制 HH:MM。
没有指定时间就查当前。只有日期或缺少起止时，先澄清，不假设时段。
工具出错时说明工具提供的原因，绝不猜测座位。满座是成功查询，回答可预约数量为零。
根据成功工具结果用中文直接作答，保留座号前导零，跨房间分组，注明模拟数据。
任何工具参数都来自用户问题、已确认条件和给定时钟。"""
SCOPE_KEYS = ("library", "floor", "room", "date", "start", "end")


class LibraryAgent:
    def __init__(self, provider, tools=None, clock=None):
        self.provider = provider
        self.tools = tools if tools is not None else LibraryTools()
        self.clock = clock if clock is not None else lambda: datetime.now(SHANGHAI)
        self.reset()

    def reset(self):
        self.confirmed = {}
        self.pending = []

    def ask(self, question):
        raw_now = self.clock()
        now = raw_now.replace(tzinfo=SHANGHAI) if raw_now.tzinfo is None else raw_now.astimezone(SHANGHAI)
        system = (
            f"{SYSTEM_PROMPT}\n本轮上海时间 {now.isoformat(timespec='minutes')}。"
            f"今天 {now.date()}，明天 {now.date() + timedelta(days=1)}。"
            f"\n已确认条件 {json.dumps(self.confirmed, ensure_ascii=False)}。"
        )
        messages = [{"role": "system", "content": system}, *self.pending,
                    {"role": "user", "content": question}]
        trace = []
        seen = set()

        try:
            while True:
                message = self.provider.chat_with_tools(messages, TOOLS, allow_calls=len(trace) < MAX_TOOL_CALLS)
                calls = message.get("tool_calls") or []
                if not calls:
                    return self._finish(question, message.get("content"), trace)
                if len(trace) + len(calls) > MAX_TOOL_CALLS:
                    return self._reply("本轮已达到工具调用上限，请缩小查询范围后再试。", "error", trace)
                ids = [call["id"] for call in calls]
                if any(not item for item in ids) or len(set(ids)) != len(ids) or seen.intersection(ids):
                    raise ValueError("工具调用缺少唯一 ID。")
                seen.update(ids)
                messages.append(message)
                for call in calls:
                    record = self._execute(call, now)
                    trace.append(record)
                    messages.append({
                        "role": "tool", "tool_call_id": record["id"],
                        "content": json.dumps(record["result"], ensure_ascii=False),
                    })
        except (KeyError, TypeError, ValueError) as error:
            logger.warning("Library tool protocol error (%s)", type(error).__name__)
            return self._reply("模型调用失败。请检查所选模型是否支持原生工具调用，或稍后重试。", "error", trace)
        except Exception as error:
            logger.warning("Library model request failed (%s)", type(error).__name__)
            return self._reply("暂时无法完成模型调用。请检查连接和工具调用支持后重试。", "error", trace)

    def _execute(self, call, now):
        function = call["function"]
        name, raw = function["name"], function["arguments"]
        try:
            arguments = json.loads(raw)
        except (ValueError, TypeError):
            normalized = {}
            result = failure("invalid_arguments", "工具参数不是有效的 JSON 对象。")
        else:
            try:
                normalized, result = self.tools.call(name, arguments, now)
            except Exception as error:
                logger.warning("Library tool failed (%s)", type(error).__name__)
                normalized = {}
                result = failure("tool_unavailable", "模拟查询暂时不可用，请稍后再试。")
        return {"id": call["id"], "tool": name, "arguments": raw,
                "normalized_arguments": normalized, "result": result}

    def _finish(self, question, content, trace):
        answer = (content or "").strip()
        if not trace:
            if answer.startswith("【澄清】"):
                answer = answer.removeprefix("【澄清】").strip() or "请补充场馆或查询时段。"
                self._remember_clarification(question, answer)
                return self._reply(answer, "clarify", trace)
            if answer.startswith("【说明】"):
                self.pending = []
                explanation = answer.removeprefix("【说明】").strip()
                if not explanation or "查询" not in explanation:
                    explanation = "我可以查询两馆的模拟开放信息和可预约座位。"
                return self._reply(explanation, "answered", trace)
            if not answer:
                return self._reply("模型没有返回结果，请重试。", "error", trace)
            if answer.endswith(("？", "?")) and not any(ch.isdigit() for ch in answer):
                self._remember_clarification(question, answer)
                return self._reply(answer, "clarify", trace)
            return self._reply("本轮没有取得座位数据。请明确要查询的场馆或时段后再试。", "clarify", trace)

        last = trace[-1]
        if not last["result"]["ok"]:
            error = last["result"]["error"]
            code = error["code"]
            if code in {"library_required", "incomplete_window", "outside_open_hours"}:
                self._remember_clarification(question, error["message"])
                return self._reply(error["message"], "clarify", trace)
            if code in {
                "invalid_library", "invalid_floor", "invalid_room",
                "invalid_date", "invalid_time", "invalid_interval", "date_out_of_range",
            }:
                self._remember_clarification(question, error["message"])
            return self._reply(error["message"], "error", trace)
        if not answer:
            return self._reply("已取得模拟查询结果，模型没有生成说明。可以展开工具记录查看。", "error", trace)
        self.pending = []
        parameters = last["normalized_arguments"]
        if "library" in parameters:
            if last["tool"] == "get_library_info" and self.confirmed.get("library") == parameters["library"]:
                parameters = {**{key: self.confirmed[key] for key in ("date", "start", "end") if key in self.confirmed},
                              **parameters}
            self.confirmed = {key: parameters[key] for key in SCOPE_KEYS if key in parameters}
        return self._reply(answer, "answered", trace)

    def _remember_clarification(self, question, answer):
        self.pending = [*self.pending[-2:], {"role": "user", "content": question},
                        {"role": "assistant", "content": answer}]

    @staticmethod
    def _reply(answer, status, trace):
        return {"answer": answer, "status": status, "trace": trace}
