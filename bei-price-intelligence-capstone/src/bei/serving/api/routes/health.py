from fastapi import APIRouter, HTTPException, Request

router = APIRouter(tags=["health"])


@router.get("/health/live")
def live() -> dict:
    return {"status": "alive"}


@router.get("/health/ready")
def ready(request: Request) -> dict:
    reg = getattr(request.app.state, "registry", None)
    if reg is None:
        raise HTTPException(503, detail="model not loaded")
    return {"status": "ready", "model_name": reg.name, "model_version": reg.version}
