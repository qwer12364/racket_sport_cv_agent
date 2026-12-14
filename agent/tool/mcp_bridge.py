"""
MCP Client 桥接层：
优先通过标准 MCP Streamable HTTP 协议调用对应独立 MCP Server（3611 RAG / 3612 Gear / 3613 Venue）；
若在单测或单进程模式下对应端口尚未启动，则自动回退到同签名本地函数，确保联调与单测无缝衔接。
"""

from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from config import config_manager, logger
from mcp_servers.gear_mcp_server import query_gear_cards
from mcp_servers.rag_mcp_server import retrieve_knowledge_items
from mcp_servers.venue_mcp_server import search_venue_cards
from util import JsonUtil


async def _call_remote_mcp_tool(url: str, tool_name: str, arguments: dict[str, Any]) -> str | None:
    try:
        async with streamable_http_client(url) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                texts = [
                    getattr(part, "text", "")
                    for part in (result.content or [])
                    if getattr(part, "text", None)
                ]
                return "\n".join(texts) if texts else None
    except Exception as exc:
        logger.debug(f"远程 MCP ({url} / {tool_name}) 不可达，使用本地回退: {exc}")
        return None


async def call_rag_mcp(
    query: str,
    sources: list[str] | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    url = str(config_manager.get("mcp.rag.url", "http://127.0.0.1:3611/mcp"))
    args: dict[str, Any] = {"query": query, "top_k": top_k}
    if sources:
        args["sources"] = sources
    raw = await _call_remote_mcp_tool(url, "search_badminton_knowledge", args)
    if raw:
        try:
            return JsonUtil.to_obj(raw)
        except Exception:
            pass
    items = retrieve_knowledge_items(query=query, sources=sources, top_k=top_k)
    return {"query": query, "sources": sources or [], "items": items}


async def call_gear_mcp(
    *,
    category: str | None = None,
    skill_level: str | None = None,
    play_style: str | None = None,
    brand: str | None = None,
    max_price: float | None = None,
    min_price: float | None = None,
    keyword: str | None = None,
    limit: int = 4,
    session_factory=None,
) -> dict[str, Any]:
    url = str(config_manager.get("mcp.gear.url", "http://127.0.0.1:3612/mcp"))
    args = {
        k: v
        for k, v in {
            "category": category,
            "skill_level": skill_level,
            "play_style": play_style,
            "brand": brand,
            "max_price": max_price,
            "min_price": min_price,
            "keyword": keyword,
            "limit": limit,
        }.items()
        if v is not None
    }
    if session_factory is None:
        raw = await _call_remote_mcp_tool(url, "query_badminton_gear", args)
        if raw:
            try:
                return JsonUtil.to_obj(raw)
            except Exception:
                pass
    return query_gear_cards(
        category=category,
        skill_level=skill_level,
        play_style=play_style,
        brand=brand,
        max_price=max_price,
        min_price=min_price,
        keyword=keyword,
        limit=limit,
        session_factory=session_factory,
    )


async def call_venue_mcp(
    *,
    city: str = "北京",
    district: str | None = None,
    keyword: str = "羽毛球馆",
    longitude: float | None = None,
    latitude: float | None = None,
    radius_m: int = 5000,
    limit: int = 4,
) -> dict[str, Any]:
    url = str(config_manager.get("mcp.venue.url", "http://127.0.0.1:3613/mcp"))
    args = {
        k: v
        for k, v in {
            "city": city,
            "district": district,
            "keyword": keyword,
            "longitude": longitude,
            "latitude": latitude,
            "radius_m": radius_m,
            "limit": limit,
        }.items()
        if v is not None
    }
    raw = await _call_remote_mcp_tool(url, "search_nearby_badminton_venues", args)
    if raw:
        try:
            return JsonUtil.to_obj(raw)
        except Exception:
            pass
    return search_venue_cards(
        city=city,
        district=district,
        keyword=keyword,
        longitude=longitude,
        latitude=latitude,
        radius_m=radius_m,
        limit=limit,
    )
