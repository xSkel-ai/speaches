from collections.abc import Generator
from typing import TYPE_CHECKING, cast

from fastapi.testclient import TestClient
import numpy as np
import openai.types.audio
import pytest
from pytest_mock import MockerFixture

from speaches.audio import Audio
from speaches.executors.silero_vad_v5 import SpeechTimestamp
from speaches.health import check_loaded_models
from speaches.main import create_app
from tests.conftest import DEFAULT_CONFIG

if TYPE_CHECKING:
    from speaches.executors.shared.registry import ExecutorRegistry

SAMPLE_RATE = 16000


class FakeModelManager:
    def __init__(self, model_ids: list[str]) -> None:
        self.loaded_models = dict.fromkeys(model_ids)


class FakeTranscriptionModelManager(FakeModelManager):
    def __init__(self, model_ids: list[str], text: str) -> None:
        super().__init__(model_ids)
        self.text = text

    def handle_non_streaming_transcription_request(self, _request, **_kwargs) -> openai.types.audio.Transcription:  # noqa: ANN001
        return openai.types.audio.Transcription(text=self.text)


class FakeSpeechModelManager(FakeModelManager):
    def __init__(self, model_ids: list[str], n_samples: int) -> None:
        super().__init__(model_ids)
        self.n_samples = n_samples

    def handle_speech_request(self, _request, **_kwargs) -> Generator[Audio]:  # noqa: ANN001
        if self.n_samples > 0:
            yield Audio(np.zeros(self.n_samples, dtype=np.float32), sample_rate=SAMPLE_RATE)


class FakeVadModelManager(FakeModelManager):
    def __init__(self, model_ids: list[str], speech_timestamps: list[SpeechTimestamp]) -> None:
        super().__init__(model_ids)
        self.speech_timestamps = speech_timestamps

    def handle_vad_request(self, _request, **_kwargs) -> list[SpeechTimestamp]:  # noqa: ANN001
        return self.speech_timestamps


class HandlerlessModelManager(FakeModelManager):
    pass


class RaisingModelManager(FakeModelManager):
    def handle_non_streaming_transcription_request(self, _request, **_kwargs) -> None:  # noqa: ANN001
        raise RuntimeError("model blew up")


class FakeModelRegistry:
    def list_local_models(self) -> Generator:
        yield from ()


class FakeExecutor:
    def __init__(self, name: str, task: str, model_manager) -> None:  # noqa: ANN001
        self.name = name
        self.task = task
        self.model_manager = model_manager
        self.model_registry = FakeModelRegistry()


class FakeExecutorRegistry:
    def __init__(self, executors: list[FakeExecutor]) -> None:
        self.executors = executors

    def all_executors(self) -> list[FakeExecutor]:
        return self.executors


def fake_registry(executors: list[FakeExecutor]) -> "ExecutorRegistry":
    return cast("ExecutorRegistry", FakeExecutorRegistry(executors))


def test_health_check_no_loaded_models() -> None:
    registry = fake_registry(
        [FakeExecutor("whisper", "automatic-speech-recognition", FakeTranscriptionModelManager([], "hello world"))]
    )
    assert check_loaded_models(registry) == []


def test_health_check_transcription_pass() -> None:
    manager = FakeTranscriptionModelManager(["some/stt-model"], "Hello world.")
    registry = fake_registry([FakeExecutor("whisper", "automatic-speech-recognition", manager)])
    results = check_loaded_models(registry)
    assert len(results) == 1
    assert results[0].status == "pass"
    assert results[0].model_id == "some/stt-model"
    assert "Hello world." in (results[0].detail or "")


def test_health_check_transcription_wrong_transcript() -> None:
    manager = FakeTranscriptionModelManager(["some/stt-model"], "goodbye")
    registry = fake_registry([FakeExecutor("whisper", "automatic-speech-recognition", manager)])
    results = check_loaded_models(registry)
    assert len(results) == 1
    assert results[0].status == "fail"
    assert "goodbye" in (results[0].error or "")


def test_health_check_speech_pass() -> None:
    manager = FakeSpeechModelManager(["some/tts-model"], n_samples=SAMPLE_RATE)
    registry = fake_registry([FakeExecutor("piper", "text-to-speech", manager)])
    results = check_loaded_models(registry)
    assert len(results) == 1
    assert results[0].status == "pass"


def test_health_check_speech_no_audio() -> None:
    manager = FakeSpeechModelManager(["some/tts-model"], n_samples=0)
    registry = fake_registry([FakeExecutor("piper", "text-to-speech", manager)])
    results = check_loaded_models(registry)
    assert len(results) == 1
    assert results[0].status == "fail"


def test_health_check_vad_pass() -> None:
    manager = FakeVadModelManager(["silero_vad_v5"], [SpeechTimestamp(start=64, end=786)])
    registry = fake_registry([FakeExecutor("vad", "voice-activity-detection", manager)])
    results = check_loaded_models(registry)
    assert len(results) == 1
    assert results[0].status == "pass"


def test_health_check_vad_no_speech_detected() -> None:
    manager = FakeVadModelManager(["silero_vad_v5"], [])
    registry = fake_registry([FakeExecutor("vad", "voice-activity-detection", manager)])
    results = check_loaded_models(registry)
    assert len(results) == 1
    assert results[0].status == "fail"


def test_health_check_executor_without_handler_is_unprobed() -> None:
    manager = HandlerlessModelManager(["fedirz/segmentation_community_1"])
    registry = fake_registry([FakeExecutor("pyannote-speaker-segmentation", "voice-activity-detection", manager)])
    results = check_loaded_models(registry)
    assert len(results) == 1
    assert results[0].status == "pass"
    assert "doesn't implement" in (results[0].detail or "")


def test_health_check_probe_exception() -> None:
    manager = RaisingModelManager(["some/stt-model"])
    registry = fake_registry([FakeExecutor("whisper", "automatic-speech-recognition", manager)])
    results = check_loaded_models(registry)
    assert len(results) == 1
    assert results[0].status == "fail"
    assert "model blew up" in (results[0].error or "")


@pytest.mark.parametrize(
    ("manager", "task", "expected_status_code", "expected_message"),
    [
        (FakeTranscriptionModelManager(["some/stt-model"], "hello world"), "automatic-speech-recognition", 200, "OK"),
        (FakeVadModelManager(["silero_vad_v5"], []), "voice-activity-detection", 503, "UNHEALTHY"),
    ],
)
def test_health_route_status_codes(
    mocker: MockerFixture,
    manager: FakeModelManager,
    task: str,
    expected_status_code: int,
    expected_message: str,
) -> None:
    registry = fake_registry([FakeExecutor("fake", task, manager)])
    mocker.patch("speaches.dependencies.get_config", return_value=DEFAULT_CONFIG)
    mocker.patch("speaches.main.get_config", return_value=DEFAULT_CONFIG)
    mocker.patch("speaches.dependencies.get_executor_registry", return_value=registry)
    with TestClient(create_app()) as client:
        response = client.get("/health")
        assert response.status_code == expected_status_code
        body = response.json()
        assert body["message"] == expected_message
        assert len(body["models"]) == 1
