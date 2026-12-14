"""
附近羽毛球馆查询 MCP Server（端口 3613，Streamable HTTP /mcp）。

VenueProvider 双模式设计：
1. 若 .env 中配置了 AMAP_MAPS_API_KEY：优先调用高德地图官方 MCP / POI 周边搜索接口获取真实球馆；
2. 若未配置 Key（当前默认）：自动返回高质量模拟球馆数据卡，并标注 provider='mock' 与接入提示，
   后续只需在 .env 填入 AMAP_MAPS_API_KEY 即可零代码切换真实高德服务。
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
import httpx
from mcp.server import MCPServer
from starlette.routing import Route
from starlette.types import Receive, Scope, Send
import uvicorn

from config import config_manager, logger
from util import JsonUtil

_MOCK_VENUES_BY_CITY: dict[str, list[dict[str, Any]]] = {
    "北京": [
        {
            "id": "mock-bj-01",
            "name": "奥体中心羽毛球馆",
            "city": "北京",
            "district": "朝阳区",
            "address": "朝阳区安定路1号奥林匹克体育中心内",
            "distance_m": 1250,
            "rating": 4.9,
            "price_per_hour": "80-120元/小时",
            "court_count": 24,
            "open_hours": "07:00-22:30",
            "phone": "010-84375000",
            "tags": ["木地板+专业地胶", "层高充足", "免费停车2小时", "空调开放"],
        },
        {
            "id": "mock-bj-02",
            "name": "羽林风暴羽毛球中心（望京店）",
            "city": "北京",
            "district": "朝阳区",
            "address": "朝阳区望京广顺北大街33号院",
            "distance_m": 2180,
            "rating": 4.8,
            "price_per_hour": "70-100元/小时",
            "court_count": 16,
            "open_hours": "08:00-23:00",
            "phone": "010-64718899",
            "tags": ["无眩光侧灯", "可租拍穿线", "淋浴间", "支持单打约球"],
        },
        {
            "id": "mock-bj-03",
            "name": "清羽运动空间（中关村馆）",
            "city": "北京",
            "district": "海淀区",
            "address": "海淀区知春路27号量子芯座旁",
            "distance_m": 3400,
            "rating": 4.7,
            "price_per_hour": "65-95元/小时",
            "court_count": 12,
            "open_hours": "09:00-22:30",
            "phone": "010-82616622",
            "tags": ["防滑地胶", "性价比高", "教练驻场"],
        },
    ],
    "上海": [
        {
            "id": "mock-sh-01",
            "name": "源深体育中心羽毛球馆",
            "city": "上海",
            "district": "浦东新区",
            "address": "浦东新区张杨路1458号源深体育中心",
            "distance_m": 1400,
            "rating": 4.9,
            "price_per_hour": "75-110元/小时",
            "court_count": 20,
            "open_hours": "07:00-22:00",
            "phone": "021-58852000",
            "tags": ["专业地胶", "地铁直达", "冷暖空调"],
        },
        {
            "id": "mock-sh-02",
            "name": "羽跃联盟羽毛球馆（徐汇店）",
            "city": "上海",
            "district": "徐汇区",
            "address": "徐汇区田林路140号越界创意园",
            "distance_m": 2350,
            "rating": 4.8,
            "price_per_hour": "70-105元/小时",
            "court_count": 14,
            "open_hours": "08:00-23:00",
            "phone": "021-64859911",
            "tags": ["专业照明", "穿线服务", "独立更衣室"],
        },
    ],
    "广州": [
        {
            "id": "mock-gz-01",
            "name": "天河体育中心羽毛球馆",
            "city": "广州",
            "district": "天河区",
            "address": "天河区天河路299号天河体育中心内",
            "distance_m": 1100,
            "rating": 4.9,
            "price_per_hour": "60-90元/小时",
            "court_count": 28,
            "open_hours": "07:00-22:30",
            "phone": "020-85515600",
            "tags": ["羽球圣地", "氛围极佳", "专业场地"],
        },
        {
            "id": "mock-gz-02",
            "name": "羽动羊城球馆（海珠店）",
            "city": "广州",
            "district": "海珠区",
            "address": "海珠区新港中路397号TIT创意园旁",
            "distance_m": 2500,
            "rating": 4.7,
            "price_per_hour": "55-85元/小时",
            "court_count": 16,
            "open_hours": "08:00-23:00",
            "phone": "020-84217788",
            "tags": ["透气挑高", "可约单打", "提供淋浴"],
        },
    ],
}


class VenueProvider:
    """高德官方 MCP / Web API 与 Mock 自动切换的球馆查询提供方。"""

    def __init__(self) -> None:
        self.api_key = str(config_manager.get("amap.api-key", "") or "").strip()
        self.mcp_url = str(config_manager.get("amap.mcp-url", "https://mcp.amap.com/mcp")).strip()

    def is_amap_configured(self) -> bool:
        return bool(self.api_key)

    def search(
        self,
        *,
        city: str = "北京",
        keyword: str = "羽毛球馆",
        district: str | None = None,
        longitude: float | None = None,
        latitude: float | None = None,
        radius_m: int = 5000,
        limit: int = 4,
    ) -> dict[str, Any]:
        if self.is_amap_configured():
            try:
                items = self._search_amap_web_api(
                    city=city,
                    keyword=keyword,
                    district=district,
                    longitude=longitude,
                    latitude=latitude,
                    radius_m=radius_m,
                    limit=limit,
                )
                return {
                    "card_type": "venue_cards",
                    "title": f"{city}{district or ''}附近羽毛球馆（高德实时数据）",
                    "provider": "amap",
                    "count": len(items),
                    "items": items,
                }
            except Exception as exc:
                logger.warning(f"高德接口调用失败，自动降级为模拟球馆数据: {exc}")

        items = self._search_mock(city=city, district=district, limit=limit)
        return {
            "card_type": "venue_cards",
            "title": f"{city}{district or ''}附近羽毛球馆（示例数据，配置 AMAP_MAPS_API_KEY 可切换高德实时搜索）",
            "provider": "mock",
            "count": len(items),
            "items": items,
        }

    def _search_amap_web_api(
        self,
        *,
        city: str,
        keyword: str,
        district: str | None,
        longitude: float | None,
        latitude: float | None,
        radius_m: int,
        limit: int,
    ) -> list[dict[str, Any]]:
        with httpx.Client(timeout=10.0) as client:
            if longitude is not None and latitude is not None:
                resp = client.get(
                    "https://restapi.amap.com/v3/place/around",
                    params={
                        "key": self.api_key,
                        "location": f"{longitude},{latitude}",
                        "keywords": keyword,
                        "types": "080105",
                        "radius": radius_m,
                        "offset": limit,
                        "extensions": "all",
                    },
                )
            else:
                q_kw = f"{district or ''}{keyword}".strip()
                resp = client.get(
                    "https://restapi.amap.com/v3/place/text",
                    params={
                        "key": self.api_key,
                        "keywords": q_kw,
                        "city": city,
                        "types": "080105",
                        "offset": limit,
                        "extensions": "all",
                    },
                )
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") != "1":
                raise RuntimeError(f"高德返回错误: {data.get('info')}")
            pois = data.get("pois") or []
            results = []
            for poi in pois[:limit]:
                biz = poi.get("biz_ext") or {}
                dist_raw = poi.get("distance")
                results.append(
                    {
                        "id": str(poi.get("id") or ""),
                        "name": str(poi.get("name") or ""),
                        "city": str(poi.get("cityname") or city),
                        "district": str(poi.get("adname") or district or ""),
                        "address": str(poi.get("address") or ""),
                        "distance_m": int(float(dist_raw)) if dist_raw and str(dist_raw).replace(".", "", 1).isdigit() else None,
                        "rating": float(biz.get("rating")) if biz.get("rating") else 4.6,
                        "price_per_hour": f"人均约{biz.get('cost')}元" if biz.get("cost") else "以场馆实际为准",
                        "court_count": None,
                        "open_hours": str(biz.get("open_time") or "请致电确认"),
                        "phone": str(poi.get("tel") or "暂无电话"),
                        "tags": ["高德实时POI", "羽毛球馆"],
                    }
                )
            return results

    @staticmethod
    def _search_mock(*, city: str, district: str | None, limit: int) -> list[dict[str, Any]]:
        city_clean = city.replace("市", "").strip() or "北京"
        venues = _MOCK_VENUES_BY_CITY.get(city_clean)
        if not venues:
            # 针对其他城市动态生成贴合当地的演示球馆卡片
            venues = [
                {
                    "id": f"mock-{city_clean}-01",
                    "name": f"{city_clean}市体育中心羽毛球馆",
                    "city": city_clean,
                    "district": district or "市中心",
                    "address": f"{city_clean}市{district or ''}体育中心路88号",
                    "distance_m": 1500,
                    "rating": 4.8,
                    "price_per_hour": "60-90元/小时",
                    "court_count": 18,
                    "open_hours": "07:30-22:30",
                    "phone": "请以高德实时电话为准",
                    "tags": ["专业地胶", "挑高充足", "免费停车"],
                },
                {
                    "id": f"mock-{city_clean}-02",
                    "name": f"羽翼星光羽毛球俱乐部（{city_clean}店）",
                    "city": city_clean,
                    "district": district or "高新区",
                    "address": f"{city_clean}市{district or ''}科技大道168号文体公园",
                    "distance_m": 2600,
                    "rating": 4.7,
                    "price_per_hour": "55-80元/小时",
                    "court_count": 12,
                    "open_hours": "08:00-23:00",
                    "phone": "请以高德实时电话为准",
                    "tags": ["防眩光灯光", "可约单打", "穿线租拍"],
                },
            ]
        elif district:
            matched = [v for v in venues if district in v.get("district", "") or district in v.get("address", "")]
            if matched:
                venues = matched + [v for v in venues if v not in matched]
        return venues[:limit]


def search_venue_cards(
    *,
    city: str = "北京",
    keyword: str = "羽毛球馆",
    district: str | None = None,
    longitude: float | None = None,
    latitude: float | None = None,
    radius_m: int = 5000,
    limit: int = 4,
) -> dict[str, Any]:
    return VenueProvider().search(
        city=city,
        keyword=keyword,
        district=district,
        longitude=longitude,
        latitude=latitude,
        radius_m=radius_m,
        limit=max(1, min(8, limit)),
    )


class _MCPTransport:
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await scope["app"].state.mcp_transport(scope, receive, send)


def create_venue_mcp_app() -> FastAPI:
    def _build() -> tuple[MCPServer, Any]:
        server = MCPServer("badminton-venue-mcp")

        @server.tool()
        def search_nearby_badminton_venues(
            city: str = "北京",
            district: str | None = None,
            keyword: str = "羽毛球馆",
            longitude: float | None = None,
            latitude: float | None = None,
            radius_m: int = 5000,
            limit: int = 4,
        ) -> str:
            """搜索附近羽毛球馆（配置 AMAP_MAPS_API_KEY 自动走高德实时接口，未配置返回演示球馆数据卡）。"""
            payload = search_venue_cards(
                city=city,
                district=district,
                keyword=keyword,
                longitude=longitude,
                latitude=latitude,
                radius_m=radius_m,
                limit=limit,
            )
            return JsonUtil.to_str(payload)

        transport = server.streamable_http_app(
            streamable_http_path="/mcp", stateless_http=True, json_response=True
        )
        return server, transport

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        mcp_server, transport = _build()
        async with mcp_server.session_manager.run():
            app.state.mcp_transport = transport
            yield

    app = FastAPI(title="badminton-venue-mcp", version="1.0.0", lifespan=lifespan)
    app.router.routes.append(Route("/mcp", endpoint=_MCPTransport()))

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "badminton-venue-mcp", "mcp_endpoint": "/mcp"}

    return app


def run_venue_mcp_server() -> None:
    host = str(config_manager.get("mcp.venue.host", "127.0.0.1"))
    port = config_manager.get_int("mcp.venue.port", 3613)
    logger.info(f"启动服务【Venue MCP Server】，监听地址：http://{host}:{port}/mcp")
    uvicorn.run(create_venue_mcp_app(), host=host, port=port, access_log=False)


if __name__ == "__main__":
    run_venue_mcp_server()
