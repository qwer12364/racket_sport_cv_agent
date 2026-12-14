from enum import Enum

# ============================
# Server & Logger 配置键
# ============================
SERVER_LOGGER_FILE = "server.logger.file"
SERVER_LOGGER_LEVEL = "server.logger.level"

# ============================
# AI / LLM 配置键
# ============================
AI_PROVIDER = "ai.provider"
AI_DEEPSEEK_MODEL = "ai.deepseek.model"
AI_DEEPSEEK_API_KEY = "ai.deepseek.api-key"
AI_DEEPSEEK_BASE_URL = "ai.deepseek.base-url"
AI_DEEPSEEK_TEMPERATURE = "ai.deepseek.temperature"
AI_DEEPSEEK_TIMEOUT = "ai.deepseek.timeout"

# ============================
# 运动与分析常量
# ============================
DEFAULT_SPORT_TYPE = "badminton_singles"

# RAG 知识域 source 标签映射
RAG_SOURCE_MAP = {
    "00_rules_比赛规则": "tactics",
    "01_technique_基础与专项技术": "technique",
    "02_tactics_战术与比赛阅读": "tactics",
    "03_training_plan_训练计划与体能": "training_plan",
    "04_rehab_recovery_运动康复与安全营养": "rehab",
    "05_equipment_terminology_装备与术语": "equipment",
    "06_templates_训练与复盘模板": "template",
}

VALID_RAG_SOURCES = tuple(RAG_SOURCE_MAP.values())


class TaskStatusEnum(str, Enum):
    QUEUED = "queued"
    PREPROCESSING = "preprocessing"
    ANALYZING = "analyzing"
    SUMMARIZING = "summarizing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ErrorCode(str, Enum):
    INVALID_VIDEO = "invalid_video"
    VIDEO_NOT_FOUND = "video_not_found"
    UNSUPPORTED_SPORT = "unsupported_sport"
    CV_UNAVAILABLE = "cv_unavailable"
    CV_RATE_LIMITED = "cv_rate_limited"
    INVALID_CV_PAYLOAD = "invalid_cv_payload"
    LLM_UNAVAILABLE = "llm_unavailable"
    LLM_RATE_LIMITED = "llm_rate_limited"
    TASK_TIMEOUT = "task_timeout"
    INTERNAL_ERROR = "internal_error"


RETRYABLE_ERRORS = frozenset({
    ErrorCode.CV_UNAVAILABLE,
    ErrorCode.CV_RATE_LIMITED,
    ErrorCode.LLM_UNAVAILABLE,
    ErrorCode.LLM_RATE_LIMITED,
    ErrorCode.TASK_TIMEOUT,
})


def is_error_retryable(code: ErrorCode) -> bool:
    return code in RETRYABLE_ERRORS
