"""
Agent 包初始化
"""
__all__ = ["StudyAgent"]


def __getattr__(name):
    if name == "StudyAgent":
        from agent.study_agent import StudyAgent

        return StudyAgent
    raise AttributeError(name)
