# 羽迹 AI · 羽毛球单打智能复盘与多 Agent 系统（A2A + MCP + CV + RAG）

## 架构总览（单仓库多进程）

| 端口 | 服务 | 协议 / 职责 |
| --- | --- | --- |
| `3600` | `AgentCenter` (`center/app.py`) | 统一 HTTP/SSE 网关、视频上传与首帧提取、任务/会话/档案持久化、A2A AgentCard 注册表 |
| `3601` | `CoordinatorAgent` (`app/CoordinatorApp.py`) | A2A 总控编排智能体：意图识别、多意图规划、A2A 委派复盘 Agent、调用 3 个 MCP 服务 |
| `3602` | `BadmintonReviewAgent` (`app/ReviewApp.py`) | A2A 羽毛球单打复盘智能体：异步 CV 分析、8 类统计 + 得失分推断（含 BWF 发球规则校验）、报告生成与本场问答 |
| `3611` | `RAG MCP Server` (`mcp_servers/rag_mcp_server.py`) | Streamable HTTP MCP：Milvus 混合检索（BGE-M3 + BGE-Reranker）+ 6 领域标签过滤 |
| `3612` | `Gear MCP Server` (`mcp_servers/gear_mcp_server.py`) | Streamable HTTP MCP：查询本地 MySQL 羽毛球装备库，输出前端「装备数据卡」 |
| `3613` | `Venue MCP Server` (`mcp_servers/venue_mcp_server.py`) | Streamable HTTP MCP：附近羽毛球馆查询（配置 `AMAP_MAPS_API_KEY` 自动走高德实时接口，未配返回演示卡片） |
| `8100` | `cv_service` (`cv_service/app.py`，独立启动) | 四模型真实 CV 推理服务（KeypointRCNN + RTMPose + TrackNetV3 + BST+） |
| `5173` | `frontend` (Vue3 + Element Plus + ECharts) | 智能对话（数据卡）、上传复盘（首帧选边/标角 + SSE 进度）、可视化复盘报告（人工比分校正 + 追问抽屉）、我的档案 |

## 快速启动

### 1. 启动 Docker 中间件（MySQL :3307 + Milvus :19531）
```powershell
docker-compose up -d
```

### 2. 配置 `.env`
```powershell
Copy-Item .env.example .env
# 编辑 .env：填入你的 DEEPSEEK_API_KEY（模型默认 deepseek-v4-flash）
# 如需高德实时球馆搜索，填入 AMAP_MAPS_API_KEY
# 如需对接真实四模型 CV，设置 CV_PROVIDER=http
```

### 3. 安装 Python 依赖并启动后端 6 进程
```powershell
uv venv --python 3.11
uv pip install --python .\.venv\Scripts\python.exe -e ".[dev]"
# 若要启用本地 BGE-M3 + Milvus 入库，额外安装 rag-local：
# uv pip install --python .\.venv\Scripts\python.exe -e ".[rag-local]"

.\.venv\Scripts\python.exe main.py
```

### 4. 导入羽毛球知识库到 Milvus（可选）
先将 `G:\数据集\Rag` 中 6 个中文分类目录复制到 `data\knowledge\`（或直接用 `--source-dir` 指定）：
```powershell
.\.venv\Scripts\python.exe -m rag.ingest --source-dir "G:\数据集\Rag"
```

### 5. 启动真实 CV 推理服务（可选，当 `CV_PROVIDER=http` 时）
使用原有 GPU Python 3.12 环境，在项目根目录运行：
```powershell
D:\AIProject\gemini_codex\cv_agent\cv_service\.venv\Scripts\python.exe -m cv_service.app
```

### 6. 启动 Vue 3 + Element Plus 前端
```powershell
cd frontend
npm install
npm run dev
```
打开浏览器访问 `http://127.0.0.1:5173`。
