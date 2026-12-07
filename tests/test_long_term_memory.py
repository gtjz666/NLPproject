import shutil
import unittest
from pathlib import Path

from agent.long_term_memory import LongTermMemoryStore


class LongTermMemoryStoreTest(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / ".test_tmp" / "long_term_memory"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.template = self.root / "memory.template.md"
        self.memory = self.root / "memory.md"
        self.template.write_text(
            """# 长期记忆

## 已确认记忆

### 用户偏好
- 暂无

### 当前学习目标
- 暂无

### 已掌握知识
- 暂无

### 薄弱点/常见误区
- 暂无

### 复习队列
- 暂无

## 待确认草稿记忆

- 暂无
""",
            encoding="utf-8",
        )

    def tearDown(self):
        shutil.rmtree(self.root.parent, ignore_errors=True)

    def test_missing_memory_file_is_created_from_template(self):
        store = LongTermMemoryStore(self.memory, template_path=self.template)

        snapshot = store.snapshot()

        self.assertTrue(self.memory.exists())
        self.assertIn("# 长期记忆", snapshot.raw_markdown)
        self.assertEqual(snapshot.drafts, [])

    def test_draft_lifecycle_and_deduplication(self):
        store = LongTermMemoryStore(self.memory, template_path=self.template)

        draft = store.add_draft("用户偏好用类比解释概念。", "用户偏好")
        duplicate = store.add_draft("用户偏好用类比解释概念。", "用户偏好")

        self.assertIsNotNone(draft)
        self.assertIsNone(duplicate)
        snapshot = store.snapshot()
        self.assertEqual(len(snapshot.drafts), 1)

        approved = store.approve_draft(draft.id)
        self.assertIsNotNone(approved)
        snapshot = store.snapshot()
        self.assertEqual(snapshot.drafts, [])
        self.assertIn("用户偏好用类比解释概念。", snapshot.confirmed_sections["用户偏好"])

        confirmed_duplicate = store.add_draft("用户偏好用类比解释概念。", "用户偏好")
        self.assertIsNone(confirmed_duplicate)

    def test_discard_and_clear_restore_template_state(self):
        store = LongTermMemoryStore(self.memory, template_path=self.template)
        draft = store.add_draft("用户正在复习采样定理。", "当前学习目标")

        discarded = store.discard_draft(draft.id)
        self.assertIsNotNone(discarded)
        self.assertEqual(store.snapshot().drafts, [])

        store.add_draft("用户正在复习采样定理。", "当前学习目标")
        store.clear()
        snapshot = store.snapshot()

        self.assertEqual(snapshot.drafts, [])
        self.assertEqual(snapshot.confirmed_sections["当前学习目标"], [])
        self.assertIn("- 暂无", snapshot.raw_markdown)


if __name__ == "__main__":
    unittest.main()
