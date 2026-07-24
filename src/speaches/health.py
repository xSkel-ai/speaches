from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import lru_cache
import logging
from pathlib import Path
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel

from speaches.api_types import ModelTask
from speaches.audio import Audio
from speaches.executors.shared.executor import Executor
from speaches.executors.shared.handler_protocol import (
    SpeakerEmbeddingRequest,
    SpeechRequest,
    TranscriptionRequest,
    VadRequest,
)
from speaches.executors.shared.registry import ExecutorRegistry
from speaches.executors.silero_vad_v5 import SpeechTimestamp, VadOptions

type Probe = Callable[[Executor, str, Audio], str]

logger = logging.getLogger(__name__)

HEALTH_CHECK_AUDIO_PATH = Path(__file__).parent / "assets" / "hello_world.wav"
HEALTH_CHECK_AUDIO_SAMPLE_RATE = 16000
HEALTH_CHECK_TEXT = "hello world"
HEALTH_CHECK_EXPECTED_TRANSCRIPT_WORD = "hello"
HEALTH_CHECK_TTS_FALLBACK_VOICE = "alloy"


class ModelHealthCheckResult(BaseModel):
    model_id: str
    task: ModelTask
    executor: str
    status: Literal["pass", "fail"]
    duration_ms: float
    detail: str | None = None
    error: str | None = None


@lru_cache(maxsize=1)
def _health_check_audio_samples() -> np.typing.NDArray[np.float32]:
    import soundfile as sf

    data, sample_rate = sf.read(HEALTH_CHECK_AUDIO_PATH, dtype="float32")
    assert sample_rate == HEALTH_CHECK_AUDIO_SAMPLE_RATE, (
        f"Expected {HEALTH_CHECK_AUDIO_SAMPLE_RATE}Hz health check audio, got {sample_rate}Hz"
    )
    return data


def _health_check_audio() -> Audio:
    return Audio(
        _health_check_audio_samples(), sample_rate=HEALTH_CHECK_AUDIO_SAMPLE_RATE, name="health_check_hello_world"
    )


def _probe_transcription(executor: Executor, model_id: str, audio: Audio) -> str:
    request = TranscriptionRequest(
        audio=audio,
        model=model_id,
        response_format="json",
        timestamp_granularities=["segment"],
        # NOTE: a single speech segment spanning the whole clip is passed instead of running VAD so that the probe exercises only the model being checked and does not load the VAD model as a side effect.
        speech_segments=[SpeechTimestamp(start=0, end=len(audio.data))],
        vad_options=VadOptions(),
    )
    res = executor.model_manager.handle_non_streaming_transcription_request(request)
    text = getattr(res, "text", None)
    if text is None:
        raise TypeError(f"Expected a transcription object with a 'text' attribute, got {type(res)}")
    if HEALTH_CHECK_EXPECTED_TRANSCRIPT_WORD not in text.lower():
        raise ValueError(
            f"Expected transcript to contain '{HEALTH_CHECK_EXPECTED_TRANSCRIPT_WORD}', got '{text.strip()}'"
        )
    return f"transcribed test audio as '{text.strip()}'"


def _default_voice(executor: Executor, model_id: str) -> str:
    # NOTE: `list_local_models` is used instead of `get_model` since not every registry implements `get_model`.
    try:
        for model in executor.model_registry.list_local_models():
            if model.id == model_id:
                voices = getattr(model, "voices", None)
                if voices:
                    return voices[0].name
                break
    except Exception:  # noqa: BLE001
        logger.warning(f"Failed to look up voices for model {model_id}, falling back to a default voice")
    return HEALTH_CHECK_TTS_FALLBACK_VOICE


def _probe_text_to_speech(executor: Executor, model_id: str, _audio: Audio) -> str:
    voice = _default_voice(executor, model_id)
    request = SpeechRequest(model=model_id, voice=voice, text=HEALTH_CHECK_TEXT, speed=1.0)
    total_samples = 0
    sample_rate: int | None = None
    for chunk in executor.model_manager.handle_speech_request(request):
        total_samples += len(chunk.data)
        sample_rate = chunk.sample_rate
    if total_samples == 0 or sample_rate is None:
        raise ValueError(f"Model produced no audio for input '{HEALTH_CHECK_TEXT}' with voice '{voice}'")
    return f"synthesized {total_samples / sample_rate:.2f}s of audio with voice '{voice}'"


def _probe_vad(executor: Executor, model_id: str, audio: Audio) -> str:
    request = VadRequest(audio=audio, model_id=model_id, vad_options=VadOptions())
    speech_timestamps = executor.model_manager.handle_vad_request(request)
    if not speech_timestamps:
        raise ValueError("No speech detected in the test audio")
    return f"detected {len(speech_timestamps)} speech segment(s) in the test audio"


def _probe_speaker_embedding(executor: Executor, model_id: str, audio: Audio) -> str:
    request = SpeakerEmbeddingRequest(model_id=model_id, audio=audio)
    embedding = executor.model_manager.handle_speaker_embedding_request(request)
    if embedding.size == 0:
        raise ValueError("Model returned an empty embedding for the test audio")
    if not np.all(np.isfinite(embedding)):
        raise ValueError("Model returned a non-finite embedding for the test audio")
    return f"computed a speaker embedding of size {embedding.size}"


def _probe_diarization(executor: Executor, model_id: str, audio: Audio) -> str:
    import torch

    with executor.model_manager.load_model(model_id) as pipeline:
        waveform = torch.from_numpy(audio.data).unsqueeze(0).float()
        diarization = pipeline({"waveform": waveform, "sample_rate": audio.sample_rate})
    segments = list(diarization.speaker_diarization.itertracks(yield_label=True))
    if not segments:
        raise ValueError("No speaker segments detected in the test audio")
    return f"detected {len(segments)} speaker segment(s) in the test audio"


_PROBES: dict[str, Probe] = {
    "automatic-speech-recognition": _probe_transcription,
    "text-to-speech": _probe_text_to_speech,
    "voice-activity-detection": _probe_vad,
    "speaker-embedding": _probe_speaker_embedding,
    "speaker-diarization": _probe_diarization,
}

# NOTE: the handler method each probe calls. Not every executor registered under a task implements it (e.g. `pyannote-speaker-segmentation` is registered as `voice-activity-detection` but has no request handler), and those are reported as loaded but unprobed rather than as failures.
_PROBE_HANDLERS: dict[str, str] = {
    "automatic-speech-recognition": "handle_non_streaming_transcription_request",
    "text-to-speech": "handle_speech_request",
    "voice-activity-detection": "handle_vad_request",
    "speaker-embedding": "handle_speaker_embedding_request",
}


@contextmanager
def _preserved_offload_deadline(executor: Executor, model_id: str) -> Generator[None]:
    # NOTE: probing a model acquires it, which cancels its pending offload timer and, on release, schedules a new one for a full ttl. Without putting the original deadline back, a periodic health check (such as the container healthcheck) would keep every model resident forever and silently defeat the configured model ttls.
    model = executor.model_manager.loaded_models.get(model_id)
    expire_at = getattr(model, "expire_at", None)
    try:
        yield
    finally:
        if expire_at is not None:
            model.restore_expiry(expire_at)


def _unprobed_result(executor: Executor, model_id: str, reason: str) -> ModelHealthCheckResult:
    return ModelHealthCheckResult(
        model_id=model_id,
        task=executor.task,
        executor=executor.name,
        status="pass",
        duration_ms=0.0,
        detail=f"{reason}, only checked that the model is loaded",
    )


def _check_model(executor: Executor, model_id: str) -> ModelHealthCheckResult:
    probe = _PROBES.get(executor.task)
    if probe is None:
        return _unprobed_result(executor, model_id, f"No health probe available for task '{executor.task}'")
    handler_name = _PROBE_HANDLERS.get(executor.task)
    if handler_name is not None and not hasattr(executor.model_manager, handler_name):
        return _unprobed_result(executor, model_id, f"Executor '{executor.name}' doesn't implement '{handler_name}'")
    start = time.perf_counter()
    try:
        with _preserved_offload_deadline(executor, model_id):
            detail = probe(executor, model_id, _health_check_audio())
        duration_ms = (time.perf_counter() - start) * 1000
        logger.debug(f"Health probe for model {model_id} passed in {duration_ms:.0f}ms: {detail}")
        return ModelHealthCheckResult(
            model_id=model_id,
            task=executor.task,
            executor=executor.name,
            status="pass",
            duration_ms=duration_ms,
            detail=detail,
        )
    except Exception as e:
        duration_ms = (time.perf_counter() - start) * 1000
        logger.exception(f"Health probe for model {model_id} failed")
        return ModelHealthCheckResult(
            model_id=model_id,
            task=executor.task,
            executor=executor.name,
            status="fail",
            duration_ms=duration_ms,
            error=f"{type(e).__name__}: {e}",
        )


def check_loaded_models(executor_registry: ExecutorRegistry) -> list[ModelHealthCheckResult]:
    results: list[ModelHealthCheckResult] = []
    for executor in executor_registry.all_executors():
        # NOTE: the keys are snapshotted since probing may mutate `loaded_models` (e.g. a model with `ttl=0` disposing itself after the probe releases it).
        model_ids = list(executor.model_manager.loaded_models.keys())
        results.extend(_check_model(executor, model_id) for model_id in model_ids)
    return results
