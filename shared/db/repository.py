from datetime import datetime
from typing import Any

from sqlalchemy import desc, or_
from sqlalchemy.orm import Session

from shared.db.models import (
    ChatMessage,
    ChatSession,
    GearProduct,
    MatchCVStats,
    MatchReviewReport,
    MatchTask,
    UserProfile,
)


class BadmintonRepository:
    """统一业务数据仓储层。"""

    def __init__(self, session: Session):
        self.session = session

    # ---------- UserProfile ----------
    def get_or_create_profile(self, user_id: str = "default_user") -> UserProfile:
        profile = self.session.get(UserProfile, user_id)
        if profile is None:
            profile = UserProfile(user_id=user_id)
            self.session.add(profile)
            self.session.commit()
            self.session.refresh(profile)
        return profile

    def update_profile(self, user_id: str, data: dict[str, Any]) -> UserProfile:
        profile = self.get_or_create_profile(user_id)
        allowed = {
            "nickname",
            "skill_level",
            "dominant_hand",
            "play_style",
            "training_goal",
            "city",
            "budget_range",
        }
        for key, value in data.items():
            if key in allowed and value is not None:
                setattr(profile, key, value)
        self.session.commit()
        self.session.refresh(profile)
        return profile

    # ---------- MatchTask & Stats & Report ----------
    def create_match_task(
        self,
        *,
        analysis_id: str,
        a2a_task_id: str,
        user_id: str,
        video_path: str,
        video_filename: str = "",
        video_md5: str = "",
        user_side: str = "near",
        sport_type: str = "badminton_singles",
        options: dict[str, Any] | None = None,
    ) -> MatchTask:
        task = MatchTask(
            analysis_id=analysis_id,
            a2a_task_id=a2a_task_id,
            user_id=user_id,
            sport_type=sport_type,
            user_side=user_side,
            video_filename=video_filename,
            video_path=video_path,
            video_md5=video_md5,
            options_json=options or {},
            status="queued",
            progress=0,
            stage_message="已接收视频，等待分析",
        )
        self.session.add(task)
        self.session.commit()
        self.session.refresh(task)
        return task

    def get_task(self, analysis_id: str) -> MatchTask | None:
        return self.session.get(MatchTask, analysis_id)

    def get_task_by_a2a_id(self, a2a_task_id: str) -> MatchTask | None:
        return self.session.query(MatchTask).filter(MatchTask.a2a_task_id == a2a_task_id).first()

    def find_completed_by_md5(self, video_md5: str, user_side: str) -> MatchTask | None:
        if not video_md5:
            return None
        return (
            self.session.query(MatchTask)
            .filter(
                MatchTask.video_md5 == video_md5,
                MatchTask.user_side == user_side,
                MatchTask.status == "completed",
            )
            .order_by(desc(MatchTask.created_at))
            .first()
        )

    def list_tasks(self, user_id: str = "default_user", limit: int = 20) -> list[MatchTask]:
        return (
            self.session.query(MatchTask)
            .filter(MatchTask.user_id == user_id)
            .order_by(desc(MatchTask.created_at))
            .limit(limit)
            .all()
        )

    def update_task_status(
        self,
        analysis_id: str,
        *,
        status: str,
        progress: int | None = None,
        stage_message: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        retryable: bool | None = None,
    ) -> MatchTask | None:
        task = self.session.get(MatchTask, analysis_id)
        if task is None:
            return None
        task.status = status
        if progress is not None:
            task.progress = max(0, min(100, progress))
        if stage_message is not None:
            task.stage_message = stage_message
        if error_code is not None:
            task.error_code = error_code
        if error_message is not None:
            task.error_message = error_message
        if retryable is not None:
            task.retryable = retryable
        self.session.commit()
        self.session.refresh(task)
        return task

    def save_analysis_bundle(
        self,
        *,
        analysis_id: str,
        user_side: str,
        video_meta: dict[str, Any],
        court: dict[str, Any],
        metrics: dict[str, Any],
        rally_outcomes: dict[str, Any],
        replay_file_path: str,
        title: str,
        summary_markdown: str,
        report_json: dict[str, Any],
        weakness_tags: list[str],
        strength_tags: list[str],
    ) -> None:
        stats = self.session.get(MatchCVStats, analysis_id)
        if stats is None:
            stats = MatchCVStats(analysis_id=analysis_id)
            self.session.add(stats)
        stats.video_meta_json = video_meta
        stats.court_json = court
        stats.metrics_json = metrics
        stats.rally_outcomes_json = rally_outcomes
        stats.replay_file_path = replay_file_path

        report = self.session.get(MatchReviewReport, analysis_id)
        if report is None:
            report = MatchReviewReport(analysis_id=analysis_id)
            self.session.add(report)
        report.user_side = user_side
        report.title = title
        report.summary_markdown = summary_markdown
        report.report_json = report_json
        report.weakness_tags = weakness_tags
        report.strength_tags = strength_tags

        task = self.session.get(MatchTask, analysis_id)
        if task is not None:
            task.status = "completed"
            task.progress = 100
            task.stage_message = "复盘报告生成完成"
            task.error_code = None
            task.error_message = None

        self.session.commit()

    def get_stats(self, analysis_id: str) -> MatchCVStats | None:
        return self.session.get(MatchCVStats, analysis_id)

    def get_report(self, analysis_id: str) -> MatchReviewReport | None:
        return self.session.get(MatchReviewReport, analysis_id)

    def update_rally_outcomes(
        self,
        analysis_id: str,
        rally_outcomes: dict[str, Any],
        *,
        summary_markdown: str | None = None,
        report_json: dict[str, Any] | None = None,
    ) -> None:
        stats = self.session.get(MatchCVStats, analysis_id)
        if stats is None:
            return
        stats.rally_outcomes_json = rally_outcomes
        report = self.session.get(MatchReviewReport, analysis_id)
        if report is not None:
            if summary_markdown is not None:
                report.summary_markdown = summary_markdown
            if report_json is not None:
                report.report_json = report_json
        self.session.commit()

    # ---------- GearProduct ----------
    def search_gear(
        self,
        *,
        category: str | None = None,
        skill_level: str | None = None,
        play_style: str | None = None,
        brand: str | None = None,
        max_price: float | None = None,
        min_price: float | None = None,
        keyword: str | None = None,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        query = self.session.query(GearProduct).filter(GearProduct.stock > 0)
        if category:
            query = query.filter(GearProduct.category == category)
        if skill_level:
            query = query.filter(GearProduct.skill_level.contains(skill_level))
        if play_style:
            query = query.filter(GearProduct.play_style.contains(play_style))
        if brand:
            query = query.filter(GearProduct.brand.contains(brand))
        if max_price is not None:
            query = query.filter(GearProduct.price <= max_price)
        if min_price is not None:
            query = query.filter(GearProduct.price >= min_price)
        if keyword:
            pattern = f"%{keyword}%"
            query = query.filter(
                or_(
                    GearProduct.model_name.like(pattern),
                    GearProduct.brand.like(pattern),
                    GearProduct.highlights.like(pattern),
                    GearProduct.play_style.like(pattern),
                    GearProduct.category.like(pattern),
                )
            )
        rows = query.order_by(desc(GearProduct.rating), GearProduct.price).limit(limit).all()

        # 若严格过滤后无命中，放宽为仅按品类/价格兜底，保证卡片推荐有结果
        if not rows and (skill_level or play_style or keyword):
            fallback = self.session.query(GearProduct).filter(GearProduct.stock > 0)
            if category:
                fallback = fallback.filter(GearProduct.category == category)
            if max_price is not None:
                fallback = fallback.filter(GearProduct.price <= max_price * 1.15)
            rows = fallback.order_by(desc(GearProduct.rating), GearProduct.price).limit(limit).all()

        return [
            {
                "id": r.id,
                "sku": r.sku,
                "category": r.category,
                "brand": r.brand,
                "model_name": r.model_name,
                "price": r.price,
                "weight_spec": r.weight_spec,
                "balance_point": r.balance_point,
                "shaft_stiffness": r.shaft_stiffness,
                "recommended_tension": r.recommended_tension,
                "skill_level": r.skill_level,
                "play_style": r.play_style,
                "tags": r.tags or [],
                "highlights": r.highlights,
                "image_url": r.image_url,
                "stock": r.stock,
                "rating": r.rating,
            }
            for r in rows
        ]

    # ---------- ChatSession & ChatMessage ----------
    def get_or_create_session(
        self,
        session_id: str,
        *,
        user_id: str = "default_user",
        title: str | None = None,
        analysis_id: str | None = None,
    ) -> ChatSession:
        chat_session = self.session.get(ChatSession, session_id)
        if chat_session is None:
            chat_session = ChatSession(
                session_id=session_id,
                user_id=user_id,
                title=title or "新的羽毛球对话",
                analysis_id=analysis_id,
            )
            self.session.add(chat_session)
            self.session.commit()
            self.session.refresh(chat_session)
        elif analysis_id and chat_session.analysis_id != analysis_id:
            chat_session.analysis_id = analysis_id
            self.session.commit()
            self.session.refresh(chat_session)
        return chat_session

    def list_sessions(self, user_id: str = "default_user", limit: int = 30) -> list[ChatSession]:
        return (
            self.session.query(ChatSession)
            .filter(ChatSession.user_id == user_id)
            .order_by(desc(ChatSession.updated_at))
            .limit(limit)
            .all()
        )

    def delete_session(self, session_id: str) -> bool:
        chat_session = self.session.get(ChatSession, session_id)
        if chat_session is None:
            return False
        self.session.delete(chat_session)
        self.session.commit()
        return True

    def add_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        cards: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ChatMessage:
        msg = ChatMessage(
            session_id=session_id,
            role=role,
            content=content,
            cards_json=cards or [],
            metadata_json=metadata or {},
        )
        self.session.add(msg)
        chat_session = self.session.get(ChatSession, session_id)
        if chat_session is not None:
            chat_session.updated_at = datetime.now()
            if role == "user" and chat_session.title == "新的羽毛球对话" and content.strip():
                chat_session.title = content.strip()[:28]
        self.session.commit()
        self.session.refresh(msg)
        return msg

    def list_messages(self, session_id: str, limit: int = 50) -> list[ChatMessage]:
        rows = (
            self.session.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(desc(ChatMessage.id))
            .limit(limit)
            .all()
        )
        return list(reversed(rows))
