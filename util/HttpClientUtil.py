from typing import Any
from urllib.parse import urlparse

import httpx


def is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def httpx_client_kwargs(url: str, *, timeout: float = 30.0) -> dict[str, Any]:
    """对本地回环地址禁用系统代理，防止 Windows 代理环境变量拦截 localhost 请求。"""
    kwargs: dict[str, Any] = {"timeout": timeout}
    if is_loopback_url(url):
        kwargs["trust_env"] = False
    return kwargs


class HttpClientUtil:
    @staticmethod
    def get(url: str, params: dict | None = None, headers: dict | None = None, timeout: float = 30.0) -> dict[str, Any]:
        with httpx.Client(**httpx_client_kwargs(url, timeout=timeout)) as client:
            resp = client.get(url, params=params, headers=headers)
            resp.raise_for_status()
            return resp.json()

    @staticmethod
    def post(url: str, json_body: dict | None = None, headers: dict | None = None, timeout: float = 30.0) -> dict[str, Any]:
        with httpx.Client(**httpx_client_kwargs(url, timeout=timeout)) as client:
            resp = client.post(url, json=json_body, headers=headers)
            resp.raise_for_status()
            return resp.json()
