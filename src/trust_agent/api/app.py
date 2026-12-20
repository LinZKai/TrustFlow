from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from trust_agent.api.review import router as review_router
from trust_agent.api.routes import router
from trust_agent.knowledge.search import KnowledgeService
from trust_agent.runtime import (
    open_underwriting_service,
    optional_knowledge_service,
)
from trust_agent.service import UnderwritingService


class UTF8JSONResponse(JSONResponse):
    """明確標示 UTF-8：Windows PowerShell 5.1 遇到未標示 charset 的 JSON 會以
    ISO-8859-1 解碼，中文報告會變成亂碼。"""

    media_type = "application/json; charset=utf-8"


def create_app(
    service: UnderwritingService | None = None,
    knowledge_service: KnowledgeService | None = None,
) -> FastAPI:
    """建立 API；測試可注入 Service，正式啟動則由 lifespan 建立資源。"""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.underwriting_service = service
            app.state.knowledge_service = knowledge_service
            yield
            return

        app.state.knowledge_service = (
            knowledge_service or optional_knowledge_service()
        )
        with open_underwriting_service() as underwriting_service:
            app.state.underwriting_service = underwriting_service
            yield

    application = FastAPI(
        title="Trust Underwriting API",
        version="0.1.0",
        lifespan=lifespan,
        default_response_class=UTF8JSONResponse,
    )
    application.include_router(router)
    application.include_router(review_router)
    return application


app = create_app()
