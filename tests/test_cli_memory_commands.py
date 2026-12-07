import unittest

from main import _handle_memory_command


class FakeMemoryAgent:
    def __init__(self):
        self.approved = []
        self.discarded = []
        self.clear_called = False

    def get_long_term_memory_status(self):
        return {
            "enabled": True,
            "path": "data/memory/memory.md",
            "confirmed_markdown": "### 当前学习目标\n- 用户正在复习采样定理。",
            "drafts": [
                {
                    "id": "mem_1",
                    "category": "用户偏好",
                    "content": "用户偏好先看例子。",
                }
            ],
        }

    def approve_memory_draft(self, draft_id):
        self.approved.append(draft_id)
        return draft_id == "mem_1"

    def discard_memory_draft(self, draft_id):
        self.discarded.append(draft_id)
        return draft_id == "mem_1"

    def clear_long_term_memory(self):
        self.clear_called = True
        return self.get_long_term_memory_status()


class CLIMemoryCommandsTest(unittest.TestCase):
    def test_memory_command_prints_status(self):
        agent = FakeMemoryAgent()
        output = []

        handled = _handle_memory_command(agent, "/memory", print_func=output.append)

        self.assertTrue(handled)
        self.assertTrue(any("data/memory/memory.md" in line for line in output))
        self.assertTrue(any("mem_1" in line for line in output))

    def test_approve_and_discard_commands_use_ids(self):
        agent = FakeMemoryAgent()
        output = []

        self.assertTrue(
            _handle_memory_command(
                agent,
                "/memory-approve mem_1",
                print_func=output.append,
            )
        )
        self.assertTrue(
            _handle_memory_command(
                agent,
                "/memory-discard mem_1",
                print_func=output.append,
            )
        )

        self.assertEqual(agent.approved, ["mem_1"])
        self.assertEqual(agent.discarded, ["mem_1"])
        self.assertTrue(any("已确认" in line for line in output))
        self.assertTrue(any("已丢弃" in line for line in output))

    def test_memory_clear_requires_yes_confirmation(self):
        agent = FakeMemoryAgent()
        output = []

        _handle_memory_command(
            agent,
            "/memory-clear",
            input_func=lambda _: "no",
            print_func=output.append,
        )
        self.assertFalse(agent.clear_called)

        _handle_memory_command(
            agent,
            "/memory-clear",
            input_func=lambda _: "yes",
            print_func=output.append,
        )
        self.assertTrue(agent.clear_called)


if __name__ == "__main__":
    unittest.main()
