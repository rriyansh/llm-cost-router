import hmac
from typing import Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from src.config import MAX_PROMPT_CHARS, get_api_access_token, is_api_token_ready
from src.service import RouterService

ERROR_STATUS = {"validation": 400, "rate_limit": 429, "llm": 502}

app = FastAPI(title="LLM Cost Router API", version="2.0.0")

service_holder = {}


def get_service():
    if "service" not in service_holder:
        service_holder["service"] = RouterService()
    return service_holder["service"]


class RouteRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    force_route: Optional[Literal["simple", "complex"]] = None
    use_cache: bool = True


class RouteResponse(BaseModel):
    route: str
    label: str
    text: str
    model: str
    similarity: float
    latency: float
    saved: float
    spent: float
    input_tokens: int
    output_tokens: int


def require_token(authorization: str = Header(default="")):
    if not is_api_token_ready():
        raise HTTPException(
            status_code=503,
            detail="Server is not configured. Set a strong API_ACCESS_TOKEN in the .env file.",
        )
    supplied = authorization.strip()
    if supplied.lower().startswith("bearer "):
        supplied = supplied[7:].strip()
    expected = get_api_access_token()
    if not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid or missing token.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post(
    "/v1/route",
    response_model=RouteResponse,
    dependencies=[Depends(require_token)],
)
def route_prompt(request: RouteRequest):
    result = get_service().handle(
        request.prompt,
        force_route=request.force_route,
        use_cache=request.use_cache,
    )
    if result["error"] != "":
        status_code = ERROR_STATUS.get(result["error_type"], 500)
        raise HTTPException(status_code=status_code, detail=result["error"])
    return result


@app.get("/v1/stats", dependencies=[Depends(require_token)])
def read_stats():
    return get_service().stats.summary()
