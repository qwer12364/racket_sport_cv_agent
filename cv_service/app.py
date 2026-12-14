import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Protocol
from uuid import uuid4

import cv2
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError

from shared.cv_contract.schemas import CVAnalyzeRequest, CVFourModalPayload, NonEmptyStr

from .config import CVServiceConfig
from .models.court_detector import SPORT_TYPE, CourtNotFoundError
from .pipeline import InvalidVideoError, RealCVPipeline, extract_first_frame, validate_video

logger = logging.getLogger(__name__)


class FirstFrameRequest(BaseModel):
    video_path: NonEmptyStr


class CVPipeline(Protocol):
    device: str

    def model_status(self) -> dict[str, dict[str, bool]]: ...

    def analyze(self, request: CVAnalyzeRequest, on_progress: Callable[[int], None]) -> dict: ...


def _failure(code: str, message: str) -> dict:
    return {"status": "failed", "error_code": code, "error_message": message}


def create_app(config: CVServiceConfig | None = None, *, pipeline: CVPipeline | None = None) -> FastAPI:
    config = config if config is not None else CVServiceConfig.from_env()
    pipeline = pipeline if pipeline is not None else RealCVPipeline(config)
    jobs: dict[str, dict] = {}
    guard = Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="cv-inference") as executor:
            app.state.executor = executor
            yield

    app = FastAPI(title="CV Inference Service", lifespan=lifespan)
    app.state.config = config

    def run_job(job_id: str, request: CVAnalyzeRequest) -> None:
        def update_progress(progress: int) -> None:
            with guard:
                job = jobs[job_id]
                job["progress"] = max(job["progress"], min(100, progress))

        try:
            payload = CVFourModalPayload.model_validate(pipeline.analyze(request, update_progress))
            if payload.status != "completed" or payload.sport_type != request.sport_type:
                result = _failure("invalid_cv_payload", "Unexpected result status or sport type")
            else:
                result = {"status": "completed", "result": payload.model_dump(mode="json")}
        except (InvalidVideoError, CourtNotFoundError) as error:
            result = _failure("invalid_video", str(error))
        except ValidationError:
            logger.exception("Invalid CV payload for job %s", job_id)
            result = _failure("invalid_cv_payload", "CV result did not match the four-modal schema")
        except Exception:
            logger.exception("CV inference failed for job %s", job_id)
            result = _failure("cv_unavailable", "CV inference failed. Check the service log for details.")
        with guard:
            jobs[job_id] = result

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "service": "cv-inference-service",
            "device": pipeline.device,
            "cuda_available": torch.cuda.is_available(),
            "models": pipeline.model_status(),
        }

    @app.post("/v1/first-frame", response_model=None)
    def first_frame(request: FirstFrameRequest) -> dict[str, int | str] | JSONResponse:
        try:
            return extract_first_frame(Path(request.video_path))
        except (InvalidVideoError, OSError, cv2.error) as error:
            return JSONResponse(_failure("invalid_video", str(error)), status_code=422)

    @app.post("/v1/analyze", status_code=202)
    def submit(request: CVAnalyzeRequest):
        if request.sport_type != SPORT_TYPE:
            return JSONResponse(_failure("unsupported_sport", f"Only {SPORT_TYPE} is supported"), status_code=422)
        try:
            validate_video(Path(request.video_path))
        except (InvalidVideoError, OSError, cv2.error) as error:
            return JSONResponse(_failure("invalid_video", str(error)), status_code=422)

        job_id = str(uuid4())
        with guard:
            jobs[job_id] = {"status": "running", "progress": 0}
            app.state.executor.submit(run_job, job_id, request)
        return {"job_id": job_id}

    @app.get("/v1/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        with guard:
            if job_id not in jobs:
                raise HTTPException(status_code=404, detail="CV job not found")
            return jobs[job_id].copy()

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=app.state.config.port)
