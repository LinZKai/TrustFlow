from fastapi import APIRouter, Depends, HTTPException, Request, status
import psycopg

from trust_agent.api.schemas import (
    ApplicationMessageBody,
    HealthResponse,
    PolicySearchBody,
    PolicySearchResponse,
    StartApplicationBody,
    WorkflowResponse,
)
from trust_agent.contracts import StartApplicationRequest
from trust_agent.errors import (
    ApplicationActionConflictError,
    ApplicationNotFoundError,
)
from trust_agent.knowledge.search import (
    KnowledgeIndexUnavailableError,
    KnowledgeService,
)
from trust_agent.service import UnderwritingService


router = APIRouter()


def get_underwriting_service(request: Request) -> UnderwritingService:
    """從 FastAPI lifespan 建立的 application state 取得共用服務。"""

    return request.app.state.underwriting_service


def get_knowledge_service(request: Request) -> KnowledgeService | None:
    """規範檢索為選用能力；未啟用時回傳 None。"""

    return getattr(request.app.state, "knowledge_service", None)


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.post(
    "/v1/applications",
    response_model=WorkflowResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["applications"],
)
def start_application(
    body: StartApplicationBody,
    service: UnderwritingService = Depends(get_underwriting_service),
) -> WorkflowResponse:
    try:
        result = service.start_application(
            StartApplicationRequest(
                initial_message=body.initial_message,
                known_application=body.known_application.model_dump(
                    exclude_none=True
                ),
            )
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="案件服務目前無法處理此申請，請稍後再試",
        ) from exc
    return WorkflowResponse.from_result(result)


@router.post(
    "/v1/applications/{application_id}/messages",
    response_model=WorkflowResponse,
    tags=["applications"],
)
def continue_application(
    application_id: str,
    body: ApplicationMessageBody,
    service: UnderwritingService = Depends(get_underwriting_service),
) -> WorkflowResponse:
    try:
        result = service.continue_application_by_id(
            application_id,
            body.message,
        )
    except ApplicationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ApplicationActionConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return WorkflowResponse.from_result(result)


@router.post(
    "/v1/applications/{application_id}/retry",
    response_model=WorkflowResponse,
    tags=["applications"],
)
def retry_application(
    application_id: str,
    service: UnderwritingService = Depends(get_underwriting_service),
) -> WorkflowResponse:
    try:
        result = service.retry_application_by_id(application_id)
    except ApplicationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ApplicationActionConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return WorkflowResponse.from_result(result)


@router.get(
    "/v1/applications/{application_id}",
    response_model=WorkflowResponse,
    tags=["applications"],
)
def get_application(
    application_id: str,
    service: UnderwritingService = Depends(get_underwriting_service),
) -> WorkflowResponse:
    try:
        result = service.get_application_by_id(application_id)
    except ApplicationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return WorkflowResponse.from_result(result)


@router.post(
    "/v1/policy/search",
    response_model=PolicySearchResponse,
    tags=["knowledge"],
)
def search_policy(
    body: PolicySearchBody,
    knowledge_service: KnowledgeService | None = Depends(get_knowledge_service),
) -> PolicySearchResponse:
    if knowledge_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="規範檢索未啟用",
        )
    try:
        result = knowledge_service.search_policy(
            body.query,
            top_k=body.top_k,
            effective_at=body.effective_at,
            document_types=body.document_types,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except KnowledgeIndexUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except psycopg.Error as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="知識庫暫時無法使用，請稍後再試",
        ) from exc
    return PolicySearchResponse.model_validate(result, from_attributes=True)
