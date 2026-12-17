"""
RAG 学习助手 - 主入口
"""
import logging
import sys

from agent.study_agent import StudyAgent
from config import PROVIDER, validate_runtime_config


def _configure_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )


def _print_config_errors(errors: list[str]):
    print("配置错误，程序无法启动：")
    for error in errors:
        print(f"  - {error}")


def _print_runtime_status(agent: StudyAgent, use_rag: bool):
    status = agent.get_runtime_status()
    print("当前运行状态:")
    print(f"  RAG: {'on' if use_rag else 'off'}")
    print(
        "  盲区策略: "
        f"mode={status['low_confidence_mode']}, "
        f"allow_general={status['low_confidence_allow_general']}, "
        f"threshold={status['relevance_threshold']:.2f}"
    )
    print(f"  重排: {'on' if status['rerank_enabled'] else 'off'}")
    print(
        f"  连续对话：{'开' if status['memory_enabled'] else '关'}，"
        f"近期问答 {status['history_turns']}/{status['history_limit']} 轮，"
        f"压缩上下文{'已生成' if status['has_memory_summary'] else '暂无'}"
    )
    print(
        "  长期记忆: "
        f"enabled={status['long_term_memory_enabled']}, "
        f"drafts={status['long_term_memory_draft_count']}"
    )


def _print_long_term_memory_status(status: dict, print_func=print):
    if not status.get("enabled"):
        print_func("长期记忆未启用")
        return

    print_func(f"长期记忆文件: {status.get('path')}")
    learning_items = status.get("learning_items") or []
    if learning_items:
        print_func("\n[结构化学习记忆（按薄弱权重排序）]")
        for item in learning_items:
            print_func(
                f"- {item['topic']} [{item.get('mastery_label', item.get('mastery'))}] "
                f"对 {item['correct_count']} / 错 {item['wrong_count']} / 权重 {item['weight']:.2f}"
            )
    confirmed = (status.get("confirmed_markdown") or "").strip()
    print_func("\n[已确认记忆]")
    print_func(confirmed or "（暂无已确认长期记忆）")

    drafts = status.get("drafts") or []
    print_func("\n[待确认草稿]")
    if not drafts:
        print_func("（暂无待确认草稿）")
        return
    for draft in drafts:
        print_func(
            f"- {draft['id']} [{draft['category']}] {draft['content']}"
        )


def _handle_memory_command(
    agent: StudyAgent,
    command: str,
    input_func=input,
    print_func=print,
) -> bool:
    parts = command.strip().split(maxsplit=1)
    name = parts[0].lower() if parts else ""
    arg = parts[1].strip() if len(parts) > 1 else ""

    if name == "/memory":
        _print_long_term_memory_status(
            agent.get_long_term_memory_status(),
            print_func=print_func,
        )
        return True

    if name == "/memory-approve":
        if not arg:
            print_func("用法: /memory-approve <id>")
            return True
        if agent.approve_memory_draft(arg):
            print_func("已确认该长期记忆草稿")
        else:
            print_func("未找到该草稿，或长期记忆未启用")
        return True

    if name == "/memory-discard":
        if not arg:
            print_func("用法: /memory-discard <id>")
            return True
        if agent.discard_memory_draft(arg):
            print_func("已丢弃该长期记忆草稿")
        else:
            print_func("未找到该草稿，或长期记忆未启用")
        return True

    if name == "/memory-clear":
        confirm = input_func("确认清空长期 memory？请输入 yes 继续: ").strip()
        if confirm != "yes":
            print_func("已取消清空长期 memory")
            return True
        agent.clear_long_term_memory()
        print_func("长期 memory 已清空并恢复模板")
        return True

    return False


# 主循环命令表：每个 handler 接收 (agent, ctx) 并返回 (handled, ctx_updates)。
# ctx 里只有 use_rag 一个用户态变量；以后再扩字段直接加进 dict 即可。
def _cmd_quit(agent, ctx):
    print("\n再见！")
    return True, {"__exit__": True}


def _cmd_reset(agent, ctx):
    agent.reset()
    print("对话历史已重置")
    return True, {"use_rag": True}


def _cmd_no_rag(agent, ctx):
    print("已关闭知识库检索")
    return True, {"use_rag": False}


def _cmd_rag(agent, ctx):
    print("已开启知识库检索")
    return True, {"use_rag": True}


def _cmd_blindspot_advisory(agent, ctx):
    agent.set_low_confidence_mode("advisory")
    agent.set_low_confidence_allow_general(True)
    print("已切换为 advisory：低相关时允许通用知识回答，并强提醒未经过私有库校验")
    return True, {}


def _cmd_blindspot_cautious(agent, ctx):
    agent.set_low_confidence_mode("advisory")
    agent.set_low_confidence_allow_general(False)
    print("已切换为 advisory + 不允许通用知识：低相关时只给方向性建议，不补通用知识")
    return True, {}


def _cmd_blindspot_strict(agent, ctx):
    agent.set_low_confidence_mode("strict")
    print("已切换为 strict：低相关时优先提示未命中私有知识库")
    return True, {}


def _cmd_rerank_on(agent, ctx):
    agent.set_rerank_enabled(True)
    print("已开启 LLM 重排")
    return True, {}


def _cmd_rerank_off(agent, ctx):
    agent.set_rerank_enabled(False)
    print("已关闭 LLM 重排")
    return True, {}


def _cmd_memory_on(agent, ctx):
    agent.set_memory_enabled(True)
    print("已开启连续对话")
    return True, {}


def _cmd_memory_off(agent, ctx):
    agent.set_memory_enabled(False)
    print("已关闭连续对话，当前会话上下文已清空")
    return True, {}


def _cmd_ltm_on(agent, ctx):
    agent.set_long_term_memory_enabled(True)
    print("已开启长期学习记忆")
    return True, {}


def _cmd_ltm_off(agent, ctx):
    agent.set_long_term_memory_enabled(False)
    print("已关闭长期学习记忆（已保存数据保留，可用于有/无记忆对照）")
    return True, {}


def _cmd_status(agent, ctx):
    _print_runtime_status(agent, ctx["use_rag"])
    return True, {}


def _cmd_help(agent, ctx):
    _print_help()
    return True, {}


_SIMPLE_COMMANDS = {
    "/quit": _cmd_quit,
    "/exit": _cmd_quit,
    "quit": _cmd_quit,
    "exit": _cmd_quit,
    "/reset": _cmd_reset,
    "/no-rag": _cmd_no_rag,
    "/rag": _cmd_rag,
    "/blindspot-advisory": _cmd_blindspot_advisory,
    "/blindspot-cautious": _cmd_blindspot_cautious,
    "/blindspot-strict": _cmd_blindspot_strict,
    "/rerank-on": _cmd_rerank_on,
    "/rerank-off": _cmd_rerank_off,
    "/memory-on": _cmd_memory_on,
    "/memory-off": _cmd_memory_off,
    "/ltm-on": _cmd_ltm_on,
    "/ltm-off": _cmd_ltm_off,
    "/status": _cmd_status,
    "/help": _cmd_help,
    "/?": _cmd_help,
}


def _print_help():
    print("命令说明:")
    print("  /reset  - 重置对话历史")
    print("  /no-rag - 关闭知识库检索（纯对话模式）")
    print("  /rag    - 开启知识库检索")
    print("  /blindspot-advisory - 低相关度时允许通用知识回答（带提醒）")
    print("  /blindspot-cautious - advisory + 不允许通用知识")
    print("  /blindspot-strict   - 低相关度时严格未命中策略")
    print("  /rerank-on | /rerank-off - 开关 LLM 重排")
    print("  /memory-on | /memory-off - 开关连续对话，关闭时清除本次会话上下文")
    print("  /ltm-on | /ltm-off - 开关长期学习记忆（便于对照有/无记忆效果）")
    print("  /memory - 查看长期 memory 与待确认草稿")
    print("  /memory-approve <id> - 确认长期 memory 草稿")
    print("  /memory-discard <id> - 丢弃长期 memory 草稿")
    print("  /memory-clear - 清空长期 memory（需二次确认）")
    print("  /status - 查看当前运行策略")
    print("  /help   - 显示本帮助")
    print("  /quit   - 退出程序")


def main():
    _configure_logging()
    config_errors = validate_runtime_config(require_embedding=False)
    if config_errors:
        _print_config_errors(config_errors)
        sys.exit(1)

    print("=" * 50)
    print("RAG 学习助手已启动")
    print(f"当前模型提供商: {PROVIDER}")
    print("=" * 50 + "\n")
    _print_help()
    print("=" * 50)

    # 初始化 Agent
    agent = StudyAgent()
    ctx = {"use_rag": True}

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue

            normalized = user_input.lower()
            handler = _SIMPLE_COMMANDS.get(normalized)
            if handler is not None:
                _, updates = handler(agent, ctx)
                if updates.get("__exit__"):
                    break
                ctx.update({k: v for k, v in updates.items() if not k.startswith("__")})
                continue

            if normalized.split(" ", 1)[0] in {
                "/memory",
                "/memory-approve",
                "/memory-discard",
                "/memory-clear",
            }:
                _handle_memory_command(agent, user_input)
                continue

            # 非命令视为提问
            response = agent.ask_with_metadata(user_input, use_rag=ctx["use_rag"])
            print(f"\nAI: {response.answer}")
            for index, citation in enumerate(response.citations, 1):
                location = ""
                if citation.get("page_no") is not None:
                    location = f" 第 {citation['page_no']} 页"
                elif citation.get("table_index") is not None:
                    location = f" 表 {citation['table_index']}"
                print(f"  [{citation.get('id', index)}] {citation['source']}{location}")

        except KeyboardInterrupt:
            print("\n\n程序被中断，再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}")


if __name__ == "__main__":
    main()
