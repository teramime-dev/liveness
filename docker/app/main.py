"""
Liveness Detection API
======================

FastAPI 기반 딥페이크/라이브니스 감지 API
"""

import os
import time
import tempfile
import logging
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional

from app.inference import LivenessDetector

# 로깅 설정
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper()),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# FastAPI 앱 생성
app = FastAPI(
    title="Liveness Detection API",
    description="딥페이크/라이브니스 감지 API",
    version="1.0.0"
)

# 전역 모델 인스턴스
detector: Optional[LivenessDetector] = None


class PredictionResponse(BaseModel):
    """예측 응답 모델"""
    prediction: str  # "REAL" or "FAKE"
    energy: float
    confidence: float
    processing_time_ms: int


class HealthResponse(BaseModel):
    """헬스체크 응답 모델"""
    status: str
    model_loaded: bool
    version: str


class ErrorResponse(BaseModel):
    """에러 응답 모델"""
    error: str
    code: str


@app.on_event("startup")
async def startup_event():
    """서버 시작 시 모델 로드"""
    global detector

    model_path = os.getenv("MODEL_PATH", "/app/models/model_stage3.onnx")
    mediapipe_model = os.getenv("MEDIAPIPE_MODEL", "/app/models/face_landmarker.task")
    max_frames = int(os.getenv("MAX_FRAMES", "90"))

    logger.info(f"Loading model from {model_path}")
    logger.info(f"MediaPipe model: {mediapipe_model}")

    try:
        detector = LivenessDetector(
            onnx_model_path=model_path,
            mediapipe_model_path=mediapipe_model,
            max_frames=max_frames
        )
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """서버 상태 확인"""
    return HealthResponse(
        status="healthy",
        model_loaded=detector is not None,
        version="1.0.0"
    )


@app.post("/predict", response_model=PredictionResponse, responses={
    400: {"model": ErrorResponse},
    500: {"model": ErrorResponse}
})
async def predict(video: UploadFile = File(...)):
    """
    비디오 파일을 분석하여 Real/Fake 판정

    - **video**: 비디오 파일 (mp4, avi, mov, webm)

    Returns:
        prediction: "REAL" 또는 "FAKE"
        energy: 에너지 값 (음수=Real, 양수=Fake)
        confidence: 신뢰도 (0~1)
        processing_time_ms: 처리 시간 (밀리초)
    """
    if detector is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # 지원 포맷 확인
    allowed_extensions = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
    file_ext = Path(video.filename).suffix.lower() if video.filename else ""

    if file_ext not in allowed_extensions:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unsupported format: {file_ext}", "code": "INVALID_FORMAT"}
        )

    start_time = time.time()

    # 임시 파일로 저장
    try:
        with tempfile.NamedTemporaryFile(suffix=file_ext, delete=False) as tmp:
            content = await video.read()
            tmp.write(content)
            tmp_path = tmp.name

        # 추론 실행
        result = detector.predict(tmp_path)

        # 임시 파일 삭제
        os.unlink(tmp_path)

        # 에러 처리
        if "error" in result:
            return JSONResponse(
                status_code=400,
                content={"error": result["error"], "code": result.get("code", "UNKNOWN_ERROR")}
            )

        processing_time = int((time.time() - start_time) * 1000)

        return PredictionResponse(
            prediction=result["prediction"],
            energy=result["energy"],
            confidence=result["confidence"],
            processing_time_ms=processing_time
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        # 임시 파일 정리
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "code": "INTERNAL_ERROR"}
        )


@app.get("/")
async def root():
    """API 루트"""
    return {
        "name": "Liveness Detection API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "비디오 분석",
            "GET /health": "서버 상태 확인"
        }
    }
