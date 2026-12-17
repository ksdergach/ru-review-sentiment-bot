"""#58: HTTP-сервис с очередью и бот, который работает через него.

Модели заменены быстрыми заглушками; сервер и клиент — настоящие aiohttp.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

from aiohttp.test_utils import TestClient, TestServer
import pytest

import src.bot as bot
import app.bot_service as bot_service
import src.classifier as classifier
import app.service as service


def prediction(label: str = "positive") -> dict[str, Any]:
    ids = {"negative": 0, "neutral": 1, "positive": 2}
    probabilities = {name: (0.8 if name == label else 0.1) for name in ids}
    return {"label": label, "label_id": ids[label], "confidence": 0.8,
            "probabilities": probabilities, "truncated": False}


def text_ok(text: str) -> dict[str, Any]:
    # The label depends on the text, so answers of different users are distinguishable.
    return {"code": service.OK, "prediction": prediction(text)}


class Recorder:
    """Voice processor that records the audio it saw and can be held."""

    def __init__(self, release: threading.Event | None = None) -> None:
        self.release = release
        self.seen: list[tuple[Path, bytes]] = []
        self.started = threading.Event()

    def __call__(self, path: Path) -> dict[str, Any]:
        self.seen.append((path, path.read_bytes()))
        self.started.set()
        if self.release is not None:
            self.release.wait(5)
        return {"code": service.OK, "prediction": prediction("neutral"), "transcript": "так себе фильм"}


def run(coro):
    return asyncio.run(coro)


async def started_client(queue: service.ReviewQueue) -> TestClient:
    client = TestClient(TestServer(service.create_app(queue)))
    await client.start_server()
    return client


async def wait_until(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


async def collect(client: TestClient, job_id: str, wait: float = 5) -> dict[str, Any]:
    response = await client.get(f"/v1/jobs/{job_id}", params={"wait": str(wait)})
    assert response.status == 200
    return await response.json()


# ---------- service ----------

def test_voice_job_is_processed_and_audio_removed() -> None:
    async def scenario() -> None:
        recorder = Recorder()
        client = await started_client(service.ReviewQueue(recorder, text_ok))
        try:
            response = await client.post("/v1/jobs/voice", data=b"OggS-audio", headers={"X-User-Id": "1"})
            assert response.status == 202
            accepted = await response.json()
            assert accepted["ahead"] == 0
            body = await collect(client, accepted["job_id"])
            assert body["state"] == "done"
            assert body["result"]["transcript"] == "так себе фильм"
            assert body["result"]["prediction"]["label"] == "neutral"
            path, data = recorder.seen[0]
            assert data == b"OggS-audio"
            assert not path.parent.exists()
            # A delivered result is removed from the service.
            assert (await client.get(f"/v1/jobs/{accepted['job_id']}")).status == 404
        finally:
            await client.close()

    run(scenario())


def test_text_job_returns_class() -> None:
    async def scenario() -> None:
        client = await started_client(service.ReviewQueue(Recorder(), text_ok))
        try:
            response = await client.post("/v1/jobs/text", json={"text": "negative"}, headers={"X-User-Id": "7"})
            body = await collect(client, (await response.json())["job_id"])
            assert body["result"]["prediction"]["label"] == "negative"
        finally:
            await client.close()

    run(scenario())


def test_queue_limit_rejects_extra_job_and_keeps_accepted_ones() -> None:
    async def scenario() -> None:
        release = threading.Event()
        recorder = Recorder(release)
        queue = service.ReviewQueue(recorder, text_ok, limit=2)
        client = await started_client(queue)
        try:
            first = await (await client.post("/v1/jobs/voice", data=b"a", headers={"X-User-Id": "1"})).json()
            await wait_until(recorder.started.is_set)
            second = await client.post("/v1/jobs/voice", data=b"b", headers={"X-User-Id": "2"})
            assert second.status == 202 and (await second.json())["ahead"] == 1
            third = await client.post("/v1/jobs/voice", data=b"c", headers={"X-User-Id": "3"})
            assert third.status == 429 and (await third.json())["error"] == "queue_full"
            assert (await (await client.get("/health")).json())["active"] == 2
            release.set()
            assert (await collect(client, first["job_id"]))["state"] == "done"
            assert (await collect(client, (await second.json())["job_id"]))["state"] == "done"
            assert [data for _, data in recorder.seen] == [b"a", b"b"]
        finally:
            release.set()
            await client.close()

    run(scenario())


def test_one_active_job_per_user() -> None:
    async def scenario() -> None:
        release = threading.Event()
        recorder = Recorder(release)
        client = await started_client(service.ReviewQueue(recorder, text_ok))
        try:
            first = await (await client.post("/v1/jobs/voice", data=b"a", headers={"X-User-Id": "1"})).json()
            again = await client.post("/v1/jobs/text", json={"text": "positive"}, headers={"X-User-Id": "1"})
            assert again.status == 409
            release.set()
            await collect(client, first["job_id"])
            after = await client.post("/v1/jobs/text", json={"text": "positive"}, headers={"X-User-Id": "1"})
            assert after.status == 202
        finally:
            release.set()
            await client.close()

    run(scenario())


def test_queued_job_expires_cleans_audio_and_frees_user() -> None:
    async def scenario() -> None:
        release = threading.Event()
        recorder = Recorder(release)
        queue = service.ReviewQueue(recorder, text_ok, deadline_seconds=0.3)
        client = await started_client(queue)
        try:
            await client.post("/v1/jobs/voice", data=b"a", headers={"X-User-Id": "1"})
            await wait_until(recorder.started.is_set)
            waiting = await (await client.post("/v1/jobs/voice", data=b"b", headers={"X-User-Id": "2"})).json()
            workdir = queue._jobs[waiting["job_id"]].workdir
            assert workdir.exists()
            body = await collect(client, waiting["job_id"], wait=3)
            assert body["state"] == "expired" and "result" not in body
            assert not workdir.exists()
            assert queue.check_admission("2") is None
        finally:
            release.set()
            await client.close()

    run(scenario())


def test_running_job_expires_and_its_late_result_is_discarded() -> None:
    async def scenario() -> None:
        release = threading.Event()
        recorder = Recorder(release)
        queue = service.ReviewQueue(recorder, text_ok, deadline_seconds=0.3)
        client = await started_client(queue)
        try:
            job = await (await client.post("/v1/jobs/voice", data=b"a", headers={"X-User-Id": "1"})).json()
            body = await collect(client, job["job_id"], wait=3)
            assert body["state"] == "expired"
            path = recorder.seen[0][0]
            # The worker thread is still running: its audio must stay until it ends.
            assert path.exists()
            release.set()
            await wait_until(lambda: queue.active == 0)
            assert not path.parent.exists()
        finally:
            release.set()
            await client.close()

    run(scenario())


def test_answer_later_than_old_60_second_threshold_is_delivered() -> None:
    """Scaled down: processing takes longer than a single poll, the bot keeps waiting."""
    async def scenario() -> None:
        def slow_text(text: str) -> dict[str, Any]:
            time.sleep(0.5)
            return text_ok(text)

        client = await started_client(service.ReviewQueue(Recorder(), slow_text, deadline_seconds=5))
        try:
            job = await (await client.post("/v1/jobs/text", json={"text": "positive"},
                                           headers={"X-User-Id": "1"})).json()
            first_poll = await collect(client, job["job_id"], wait=0.1)
            assert first_poll["state"] == "running"
            assert (await collect(client, job["job_id"], wait=3))["state"] == "done"
        finally:
            await client.close()

    run(scenario())


def test_processor_crash_is_reported_and_next_job_runs() -> None:
    async def scenario() -> None:
        calls = []

        def flaky(text: str) -> dict[str, Any]:
            calls.append(text)
            if text == "boom":
                raise RuntimeError("secret path /Users/x")
            return text_ok(text)

        client = await started_client(service.ReviewQueue(Recorder(), flaky))
        try:
            bad = await (await client.post("/v1/jobs/text", json={"text": "boom"}, headers={"X-User-Id": "1"})).json()
            assert (await collect(client, bad["job_id"]))["result"] == {"code": service.MODEL_ERROR}
            good = await (await client.post("/v1/jobs/text", json={"text": "positive"},
                                            headers={"X-User-Id": "2"})).json()
            assert (await collect(client, good["job_id"]))["result"]["code"] == service.OK
        finally:
            await client.close()

    run(scenario())


@pytest.mark.parametrize("kwargs, status", [
    ({"data": b"x" * (service.MAX_AUDIO_BYTES + 2048), "headers": {"X-User-Id": "1"}}, 413),
    ({"data": b"", "headers": {"X-User-Id": "1"}}, 400),
    ({"data": b"audio"}, 400),
])
def test_invalid_voice_requests_are_rejected(kwargs, status) -> None:
    async def scenario() -> None:
        queue = service.ReviewQueue(Recorder(), text_ok)
        client = await started_client(queue)
        try:
            assert (await client.post("/v1/jobs/voice", **kwargs)).status == status
            assert queue.active == 0 and not queue._jobs
        finally:
            await client.close()

    run(scenario())


def test_shutdown_removes_audio_of_unfinished_jobs() -> None:
    async def scenario() -> None:
        release = threading.Event()
        recorder = Recorder(release)
        queue = service.ReviewQueue(recorder, text_ok)
        client = await started_client(queue)
        await client.post("/v1/jobs/voice", data=b"a", headers={"X-User-Id": "1"})
        await wait_until(recorder.started.is_set)
        await client.post("/v1/jobs/voice", data=b"b", headers={"X-User-Id": "2"})
        workdirs = [job.workdir for job in queue._jobs.values()]
        assert all(d.exists() for d in workdirs)
        threading.Timer(0.2, release.set).start()
        await client.close()
        assert not any(d.exists() for d in workdirs)

    run(scenario())


@pytest.mark.parametrize("error, voice, code", [
    (classifier.TextTooLongError("long"), True, service.TRANSCRIPT_TOO_LONG),
    (classifier.TextTooLongError("long"), False, service.TEXT_TOO_LONG),
    (classifier.EmptyTextError("empty"), True, service.EMPTY_SPEECH),
    (classifier.EmptyTextError("empty"), False, service.EMPTY_TEXT),
    (classifier.ModelUnavailableError("missing"), False, service.MODEL_ERROR),
])
def test_classify_maps_errors_to_codes(monkeypatch, error, voice, code) -> None:
    def failing(text: str):
        raise error

    monkeypatch.setattr(service, "predict", failing)
    assert service.classify("текст", voice=voice) == {"code": code}


@pytest.mark.parametrize("status, code", [("empty", service.EMPTY_SPEECH), ("error", service.SPEECH_ERROR)])
def test_voice_processor_does_not_classify_failed_speech(monkeypatch, status, code) -> None:
    speech = SimpleNamespace(transcribe=lambda path: SimpleNamespace(status=status, text="", error_code="x"))
    monkeypatch.setattr(service, "predict", lambda text: pytest.fail("must not classify"))
    assert service.make_voice_processor(speech)(Path("voice.ogg")) == {"code": code}


# ---------- bot through the service ----------

class FakeMessage:
    def __init__(self, user: int, text: str | None = None) -> None:
        self.text = text
        self.from_user = SimpleNamespace(id=user)
        self.chat = SimpleNamespace(id=user)
        self.answers: list[str] = []

    async def answer(self, text: str) -> None:
        self.answers.append(text)


async def bot_client(server: TestClient, **kwargs: Any) -> bot_service.ServiceClient:
    return bot_service.ServiceClient(str(server.make_url("")), poll_seconds=0.5, retry_delay=0.01, **kwargs)


def test_bot_voice_goes_through_service_and_shows_transcript_and_class() -> None:
    async def scenario() -> None:
        server = await started_client(service.ReviewQueue(Recorder(), text_ok))
        client = await bot_client(server)
        try:
            message = FakeMessage(1)
            await bot_service.process_via_service(message, client, voice=True, audio=b"ogg")
            assert message.answers[0] == bot_service.ACCEPTED_MESSAGE
            assert "Распознанный текст:\nтак себе фильм" in message.answers[1]
            assert "нейтральная (neutral)" in message.answers[1]
        finally:
            await client.close()
            await server.close()

    run(scenario())


def test_simultaneous_users_each_get_their_own_answer() -> None:
    async def scenario() -> None:
        def slow_text(text: str) -> dict[str, Any]:
            time.sleep(0.05)
            return text_ok(text)

        server = await started_client(service.ReviewQueue(Recorder(), slow_text))
        client = await bot_client(server)
        try:
            labels = ["negative", "neutral", "positive", "negative"]
            messages = [FakeMessage(i, text=label) for i, label in enumerate(labels)]
            await asyncio.gather(*(bot_service.process_via_service(m, client, voice=False) for m in messages))
            for message, label in zip(messages, labels):
                assert f"({label})" in message.answers[-1]
                assert sum("Тональность" in a for a in message.answers) == 1
            # Later users were told their place in the queue.
            assert any(a.startswith("Принято, обрабатываю. Перед вами") for m in messages for a in m.answers)
        finally:
            await client.close()
            await server.close()

    run(scenario())


def test_bot_reports_queue_full_and_duplicate() -> None:
    async def scenario() -> None:
        release = threading.Event()
        recorder = Recorder(release)
        server = await started_client(service.ReviewQueue(recorder, text_ok, limit=1))
        client = await bot_client(server)
        try:
            first = FakeMessage(1)
            task = asyncio.create_task(bot_service.process_via_service(first, client, voice=True, audio=b"a"))
            await wait_until(recorder.started.is_set)
            same_user, other_user = FakeMessage(1, text="positive"), FakeMessage(2, text="positive")
            await bot_service.process_via_service(same_user, client, voice=False)
            await bot_service.process_via_service(other_user, client, voice=False)
            assert same_user.answers == [bot_service.DUPLICATE_MESSAGE]
            assert other_user.answers == [bot_service.QUEUE_FULL_MESSAGE]
            release.set()
            await task
            assert "нейтральная" in first.answers[-1]
        finally:
            release.set()
            await client.close()
            await server.close()

    run(scenario())


def test_bot_reports_unavailable_service_and_keeps_working() -> None:
    async def scenario() -> None:
        server = await started_client(service.ReviewQueue(Recorder(), text_ok))
        url = str(server.make_url(""))
        await server.close()
        down = bot_service.ServiceClient(url, poll_seconds=0.5, retry_delay=0.01)
        message = FakeMessage(1, text="positive")
        await bot_service.process_via_service(message, down, voice=False)
        assert message.answers == [bot_service.SERVICE_UNAVAILABLE_MESSAGE]
        await down.close()

        server = await started_client(service.ReviewQueue(Recorder(), text_ok))
        client = await bot_client(server)
        try:
            again = FakeMessage(1, text="positive")
            await bot_service.process_via_service(again, client, voice=False)
            assert "(positive)" in again.answers[-1]
        finally:
            await client.close()
            await server.close()

    run(scenario())


def test_bot_reports_expired_request_with_the_service_deadline() -> None:
    async def scenario() -> None:
        release = threading.Event()
        server = await started_client(service.ReviewQueue(Recorder(release), text_ok, deadline_seconds=0.3))
        client = await bot_client(server)
        try:
            message = FakeMessage(1)
            await bot_service.process_via_service(message, client, voice=True, audio=b"a")
            assert message.answers == [bot_service.ACCEPTED_MESSAGE, bot_service.timeout_message(0.3)]
            assert message.answers[1] != bot_service.SERVICE_TIMEOUT_MESSAGE
        finally:
            release.set()
            await client.close()
            await server.close()

    run(scenario())


def test_accepted_job_carries_the_service_deadline() -> None:
    async def scenario() -> None:
        server = await started_client(service.ReviewQueue(Recorder(), text_ok, deadline_seconds=60))
        client = await bot_client(server)
        try:
            submission = await client.submit_text("1", "positive")
            assert submission.deadline_seconds == 60
            assert (await client.health())["deadline_seconds"] == 60
        finally:
            await client.close()
            await server.close()

    run(scenario())


def test_bot_that_stops_waiting_cancels_job_so_user_is_not_stuck() -> None:
    """Review of #63: a bot waiting less than the service must not leave the user 'duplicate'."""
    async def scenario() -> None:
        release = threading.Event()
        recorder = Recorder(release)
        queue = service.ReviewQueue(recorder, text_ok, deadline_seconds=30)
        server = await started_client(queue)
        # Gives up 0.3 s after acceptance, long before the service deadline.
        impatient = await bot_client(server, wait_margin=-29.7)
        try:
            message = FakeMessage(1)
            await bot_service.process_via_service(message, impatient, voice=True, audio=b"a")
            assert message.answers[-1] == bot_service.timeout_message(30)
            assert queue.check_admission("1") is None
            release.set()
            await wait_until(lambda: queue.active == 0)
            assert not recorder.seen[0][0].parent.exists()
            again = FakeMessage(1, text="positive")
            await bot_service.process_via_service(again, impatient, voice=False)
            assert "(positive)" in again.answers[-1]
        finally:
            release.set()
            await impatient.close()
            await server.close()

    run(scenario())


def test_cancel_endpoint_removes_queued_job_and_its_audio() -> None:
    async def scenario() -> None:
        release = threading.Event()
        recorder = Recorder(release)
        queue = service.ReviewQueue(recorder, text_ok)
        client = await started_client(queue)
        try:
            await client.post("/v1/jobs/voice", data=b"a", headers={"X-User-Id": "1"})
            await wait_until(recorder.started.is_set)
            waiting = await (await client.post("/v1/jobs/voice", data=b"b", headers={"X-User-Id": "2"})).json()
            workdir = queue._jobs[waiting["job_id"]].workdir
            response = await client.delete(f"/v1/jobs/{waiting['job_id']}")
            assert (await response.json()) == {"cancelled": True}
            assert not workdir.exists() and queue.active == 1
            assert queue.check_admission("2") is None
            again = await client.delete(f"/v1/jobs/{waiting['job_id']}")
            assert (await again.json()) == {"cancelled": False}
        finally:
            release.set()
            await client.close()

    run(scenario())


@pytest.mark.parametrize("seconds, text", [
    (300, "5 минут"), (60, "1 минуты"), (120, "2 минут"), (3600, "60 минут"),
    (90, "90 секунд"), (1, "1 секунды"), (21, "21 секунды"), (11, "11 секунд"), (0.3, "1 секунды"),
])
def test_timeout_message_uses_the_actual_deadline(seconds, text) -> None:
    assert bot_service.format_duration(seconds) == text
    assert f"больше {text}," in bot_service.timeout_message(seconds)


@pytest.mark.parametrize("code, expected", [
    (service.EMPTY_SPEECH, bot.EMPTY_SPEECH_MESSAGE),
    (service.SPEECH_ERROR, bot.SPEECH_ERROR_MESSAGE),
    (service.TRANSCRIPT_TOO_LONG, bot.TRANSCRIPT_TOO_LONG_MESSAGE),
    (service.EMPTY_TEXT, bot.EMPTY_TEXT_MESSAGE),
    (service.TEXT_TOO_LONG, bot.TOO_LONG_MESSAGE),
    (service.MODEL_ERROR, bot.MODEL_ERROR_MESSAGE),
    ("unknown", bot.MODEL_ERROR_MESSAGE),
])
def test_result_codes_reuse_single_process_messages(code, expected) -> None:
    assert bot_service.format_result({"state": "done", "result": {"code": code}}, voice=True) == expected


def test_service_mode_help_describes_queue_instead_of_busy_slot() -> None:
    assert "по очереди" in bot_service.HELP_TEXT and "запрос снимается" in bot_service.HELP_TEXT
    assert "одновременно обрабатывается один отзыв" not in bot_service.HELP_TEXT
    # The deadline is set on the service, so the help text does not promise a number.
    assert "минут" not in bot_service.HELP_TEXT
