from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Type, TypeVar

import orjson
from pydantic import BaseModel

T = TypeVar("T")


class JsonUtil:
    """高性能 JSON 序列化/反序列化工具，支持 dataclass 与 Pydantic BaseModel。"""

    @staticmethod
    def to_str(data: Any) -> str:
        def default(obj: Any) -> Any:
            if isinstance(obj, BaseModel):
                return obj.model_dump(mode="json")
            if is_dataclass(obj):
                return asdict(obj)
            if isinstance(obj, (datetime, date)):
                return obj.isoformat()
            if isinstance(obj, Decimal):
                return float(obj)
            raise TypeError(f"对象类型 {type(obj)} 不可序列化")

        return orjson.dumps(data, default=default).decode("utf-8")

    @staticmethod
    def to_obj(json_str: str | bytes, cls: Type[T] | None = None) -> Any:
        obj = orjson.loads(json_str)
        if cls is not None:
            if isinstance(cls, type) and issubclass(cls, BaseModel):
                return cls.model_validate(obj)
            if is_dataclass(cls):
                return cls(**obj)
        return obj
