from a2a.server.agent_execution import AgentExecutor

from agent.CoordinatorAgent import get_coordinator_agent
from app.BaseApp import BaseApp
from execute.MyExecutor import MyExecutor


class CoordinatorApp(BaseApp):
    """羽毛球总控编排智能体 A2A 服务（端口 3601）。"""

    def app_type(self) -> str:
        return "coordinator"

    def agent_executor(self) -> AgentExecutor:
        return MyExecutor(get_coordinator_agent())


coordinator_app = CoordinatorApp()
