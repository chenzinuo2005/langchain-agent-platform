import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from .api import (
    agents,
    chat,
    conversations,
    datasets,
    eval,
    observability,
    providers,
    share,
    tasks,
    tools,
    workflows,
)
from .db import init_db

logger = logging.getLogger("app")

# workflow_io 由并行 Agent 本轮新建（backend/app/api/workflow_io.py，router 变量名 router，
# prefix="/api/workflows"）；文件未创建前跳过挂载，集成轮自动生效。
_WORKFLOW_IO_FILE = Path(__file__).parent / "api" / "workflow_io.py"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield
    # 函数内 import 避免循环依赖（persistence 不 import main，但 core 侧无依赖更稳）
    from .core.persistence import close_saver

    await close_saver()


app = FastAPI(title="Agent Platform", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "internal server error"})


@app.get("/health")
def health():
    return {"status": "ok"}

app.add_middleware(
    GZipMiddleware,
    minimum_size=1024,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # MVP 内网共享，前端 dev server 用
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(providers.router)
app.include_router(tools.router)
app.include_router(agents.router)
app.include_router(datasets.router)
app.include_router(chat.router)
app.include_router(workflows.router)
app.include_router(conversations.router)
app.include_router(share.router)
app.include_router(tasks.router)
app.include_router(observability.router)
app.include_router(eval.router)
if _WORKFLOW_IO_FILE.exists():
    from .api import workflow_io

    app.include_router(workflow_io.router)
else:
    logger.warning("app/api/workflow_io.py 尚未创建（并行 Agent 进行中），workflow_io 路由待集成轮挂载")