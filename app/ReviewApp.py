from a2a.server.agent_execution import AgentExecutor

from agent.ReviewAgent import get_review_agent
from app.BaseApp import BaseApp
from execute.ReviewExecutor import ReviewExecutor


class ReviewApp(BaseApp):
    """羽毛球单打复盘智能体 A2A 服务（端口 3602）。"""

    def app_type(self) -> str:
        return "review"

    def agent_executor(self) -> AgentExecutor:
        return ReviewExecutor(get_review_agent())


review_app = ReviewApp()
