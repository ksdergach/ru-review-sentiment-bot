"""HTTP-сервис обработки отзывов (#58): Whisper и классификатор в отдельном процессе.

Бот (``app/bot_service.py``) передаёт сюда голосовое или текст, сразу получает номер
задачи и позицию в очереди, а затем забирает результат. Модели загружаются один раз
при старте. Задачи выполняются по одной в порядке поступления.

Запуск: ``python -m app.service`` (по умолчанию 127.0.0.1:8080).
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable
import uuid
import wave

from aiohttp import web

from src.classifier import ClassifierError, InvalidTextError, TextTooLongError, predict
from src.speech import SpeechRecognizer, run_in_thread


logger = logging.getLogger(__name__)

QUEUE_LIMIT = 10
DEADLINE_SECONDS = 300
MAX_AUDIO_BYTES = 5 * 1024 * 1024
MAX_POLL_SECONDS = 25
RESULT_TTL_SECONDS = 120
JANITOR_INTERVAL_SECONDS = 1.0

# Коды результата, которые бот переводит в сообщения пользователю.
OK = "ok"
EMPTY_SPEECH = "empty_speech"
SPEECH_ERROR = "speech_error"
TRANSCRIPT_TOO_LONG = "transcript_too_long"
EMPTY_TEXT = "empty_text"
TEXT_TOO_LONG = "text_too_long"
MODEL_ERROR = "model_error"

Processor = Callable[[Any], dict[str, Any]]


class QueueFullError(Exception):
    """Активных задач уже QUEUE_LIMIT."""


class DuplicateRequestError(Exception):
    """У пользователя уже есть задача в очереди или в работе."""


def classify(text: str, *, voice: bool) -> dict[str, Any]:
    """Классифицировать текст и вернуть код результата вместо исключения."""
    try:
        prediction = predict(text)
    except TextTooLongError:
        return {"code": TRANSCRIPT_TOO_LONG if voice else TEXT_TOO_LONG}
    except InvalidTextError:
        return {"code": EMPTY_SPEECH if voice else EMPTY_TEXT}
    except ClassifierError as exc:
        logger.error("Classification failed: %s", type(exc).__name__)
        return {"code": MODEL_ERROR}
    return {"code": OK, "prediction": prediction}


def make_voice_processor(speech: SpeechRecognizer, debug_delay: float = 0.0) -> Processor:
    def process(audio_path: Path) -> dict[str, Any]:
        if debug_delay:
            time.sleep(debug_delay)
        result = speech.transcribe(audio_path)
        if result.status == "empty":
            return {"code": EMPTY_SPEECH}
        if result.status != "ok":
            logger.warning("Speech recognition failed: %s", result.error_code)
            return {"code": SPEECH_ERROR}
        answer = classify(result.text, voice=True)
        answer["transcript"] = result.text
        return answer

    return process


def make_text_processor(debug_delay: float = 0.0) -> Processor:
    def process(text: str) -> dict[str, Any]:
        if debug_delay:
            time.sleep(debug_delay)
        return classify(text, voice=False)

    return process


def _remove_directory(directory: Path | None) -> None:
    if directory is None:
        return
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        pass
    except OSError:
        logger.warning("Could not remove temporary audio directory")


def _save_audio(data: bytes) -> Path:
    directory = Path(tempfile.mkdtemp(prefix="ru-review-service-"))
    try:
        (directory / "voice.ogg").write_bytes(data)
    except BaseException:
        _remove_directory(directory)
        raise
    return directory


@dataclass(eq=False)
class Job:
    id: str
    user: str
    kind: str
    payload: Any
    deadline: float
    workdir: Path | None = None
    state: str = "queued"
    result: dict[str, Any] | None = None
    finished_at: float | None = None
    finished: asyncio.Event = field(default_factory=asyncio.Event)


class ReviewQueue:
    """Ограниченная очередь задач с одним исполнителем.

    Все изменения состояния происходят в event loop без await между проверкой и записью,
    поэтому приём задач атомарен. Тяжёлая работа идёт в отдельном потоке.
    """

    def __init__(self, process_voice: Processor, process_text: Processor, *,
                 limit: int = QUEUE_LIMIT, deadline_seconds: float = DEADLINE_SECONDS,
                 result_ttl: float = RESULT_TTL_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._process = {"voice": process_voice, "text": process_text}
        self.limit = limit
        self.deadline_seconds = deadline_seconds
        self.result_ttl = result_ttl
        self._clock = clock
        self._jobs: dict[str, Job] = {}
        self._active_by_user: dict[str, Job] = {}
        self._waiting: deque[Job] = deque()
        self._has_work = asyncio.Event()
        self._running: Job | None = None
        self._tasks: list[asyncio.Task[None]] = []

    @property
    def active(self) -> int:
        """Задачи в очереди и в работе — то, что ограничено limit."""
        return len(self._waiting) + (self._running is not None)

    def check_admission(self, user: str) -> None:
        if user in self._active_by_user:
            raise DuplicateRequestError
        if self.active >= self.limit:
            raise QueueFullError

    def submit(self, user: str, kind: str, payload: Any, workdir: Path | None = None) -> tuple[Job, int]:
        """Поставить задачу; вернуть её и число задач перед ней."""
        self.check_admission(user)
        job = Job(uuid.uuid4().hex, user, kind, payload, self._clock() + self.deadline_seconds, workdir)
        ahead = self.active
        self._jobs[job.id] = job
        self._active_by_user[user] = job
        self._waiting.append(job)
        self._has_work.set()
        logger.info("Job accepted: kind=%s, active=%d/%d", kind, self.active, self.limit)
        return job, ahead

    def position(self, job: Job) -> int:
        if job.state != "queued":
            return 0
        return self._waiting.index(job) + (self._running is not None)

    def _finish(self, job: Job, state: str, result: dict[str, Any] | None = None) -> None:
        job.state, job.result, job.finished_at = state, result, self._clock()
        if self._active_by_user.get(job.user) is job:
            del self._active_by_user[job.user]
        job.finished.set()

    def _expire(self, job: Job) -> None:
        logger.warning("Job expired in state %s (deadline %g s)", job.state, self.deadline_seconds)
        if job.state == "queued":
            self._waiting.remove(job)
            _remove_directory(job.workdir)
        # A running job keeps its files until its worker thread ends (see _run_job).
        self._finish(job, "expired")

    def cancel(self, job_id: str) -> bool:
        """Снять задачу, которую бот перестал ждать; вернуть, была ли она активна."""
        job = self._jobs.pop(job_id, None)
        if job is None or job.state not in ("queued", "running"):
            return False
        logger.warning("Job cancelled by the bot in state %s", job.state)
        self._expire(job)
        return True

    def expire_overdue(self) -> None:
        now = self._clock()
        for job in list(self._jobs.values()):
            if job.state in ("queued", "running") and now >= job.deadline:
                self._expire(job)
            elif job.finished_at is not None and now - job.finished_at >= self.result_ttl:
                # Bot never collected it (e.g. it was restarted).
                del self._jobs[job.id]

    async def _run_job(self, job: Job) -> None:
        job.state = "running"
        try:
            result = await run_in_thread(self._process[job.kind], job.payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("Job failed: %s", type(exc).__name__)
            result = {"code": MODEL_ERROR}
        finally:
            await run_in_thread(_remove_directory, job.workdir)
        if job.state == "running":
            self._finish(job, "done", result)
        else:
            logger.warning("Result discarded: the job expired while it was running")

    async def worker(self) -> None:
        while True:
            while not self._waiting:
                self._has_work.clear()
                await self._has_work.wait()
            job = self._waiting.popleft()
            self._running = job
            try:
                await self._run_job(job)
            finally:
                self._running = None
            logger.info("Job finished: state=%s, active=%d/%d", job.state, self.active, self.limit)

    async def janitor(self, interval: float = JANITOR_INTERVAL_SECONDS) -> None:
        while True:
            await asyncio.sleep(interval)
            self.expire_overdue()

    async def wait(self, job_id: str, timeout: float) -> Job | None:
        """Дождаться завершения не дольше timeout; выданный результат удаляется."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        if not job.finished.is_set():
            try:
                await asyncio.wait_for(job.finished.wait(), timeout)
            except TimeoutError:
                return job
        self._jobs.pop(job_id, None)
        return job

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self.worker()), asyncio.create_task(self.janitor())]

    async def stop(self) -> None:
        """Остановить исполнителя (дождавшись потока) и удалить файлы всех задач."""
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        for job in list(self._jobs.values()):
            if job.state in ("queued", "running"):
                _remove_directory(job.workdir)
                self._finish(job, "expired")
        self._waiting.clear()


QUEUE_KEY = web.AppKey("queue", ReviewQueue)


def _user(request: web.Request) -> str:
    user = request.headers.get("X-User-Id", "").strip()
    if not user:
        raise web.HTTPBadRequest(text="X-User-Id header is required")
    return user


def _rejected(exc: Exception) -> web.Response:
    if isinstance(exc, DuplicateRequestError):
        return web.json_response({"error": "duplicate"}, status=409)
    return web.json_response({"error": "queue_full"}, status=429)


def _accepted(queue: ReviewQueue, job: Job, ahead: int) -> web.Response:
    # The bot takes the deadline from here, so it is configured in one place only.
    return web.json_response({"job_id": job.id, "ahead": ahead,
                              "deadline_seconds": queue.deadline_seconds}, status=202)


async def submit_voice(request: web.Request) -> web.Response:
    queue = request.app[QUEUE_KEY]
    user = _user(request)
    try:
        queue.check_admission(user)
    except (DuplicateRequestError, QueueFullError) as exc:
        return _rejected(exc)
    data = await request.read()
    if not data:
        raise web.HTTPBadRequest(text="Empty audio")
    workdir = await run_in_thread(_save_audio, data)
    try:
        job, ahead = queue.submit(user, "voice", workdir / "voice.ogg", workdir)
    except (DuplicateRequestError, QueueFullError) as exc:
        await run_in_thread(_remove_directory, workdir)
        return _rejected(exc)
    return _accepted(queue, job, ahead)


async def submit_text(request: web.Request) -> web.Response:
    queue = request.app[QUEUE_KEY]
    user = _user(request)
    try:
        body = await request.json()
        text = body["text"]
    except Exception:
        raise web.HTTPBadRequest(text="JSON body with text is required") from None
    if not isinstance(text, str):
        raise web.HTTPBadRequest(text="text must be a string")
    try:
        job, ahead = queue.submit(user, "text", text)
    except (DuplicateRequestError, QueueFullError) as exc:
        return _rejected(exc)
    return _accepted(queue, job, ahead)


async def get_job(request: web.Request) -> web.Response:
    queue = request.app[QUEUE_KEY]
    try:
        timeout = min(float(request.query.get("wait", 0)), MAX_POLL_SECONDS)
    except ValueError:
        raise web.HTTPBadRequest(text="wait must be a number") from None
    job = await queue.wait(request.match_info["job_id"], max(timeout, 0))
    if job is None:
        return web.json_response({"error": "not_found"}, status=404)
    body: dict[str, Any] = {"state": job.state}
    if job.state == "queued":
        body["ahead"] = queue.position(job)
    if job.result is not None:
        body["result"] = job.result
    return web.json_response(body)


async def cancel_job(request: web.Request) -> web.Response:
    cancelled = request.app[QUEUE_KEY].cancel(request.match_info["job_id"])
    return web.json_response({"cancelled": cancelled})


async def health(request: web.Request) -> web.Response:
    queue = request.app[QUEUE_KEY]
    return web.json_response({"status": "ok", "active": queue.active, "limit": queue.limit,
                              "deadline_seconds": queue.deadline_seconds})


def create_app(queue: ReviewQueue) -> web.Application:
    # Slightly above the audio limit: aiohttp answers 413 itself for larger bodies.
    app = web.Application(client_max_size=MAX_AUDIO_BYTES + 1024)
    app[QUEUE_KEY] = queue
    app.router.add_post("/v1/jobs/voice", submit_voice)
    app.router.add_post("/v1/jobs/text", submit_text)
    app.router.add_get("/v1/jobs/{job_id}", get_job)
    app.router.add_delete("/v1/jobs/{job_id}", cancel_job)
    app.router.add_get("/health", health)

    async def lifecycle(app: web.Application):
        queue.start()
        yield
        await queue.stop()

    app.cleanup_ctx.append(lifecycle)
    return app


def _silent_wav() -> Path:
    directory = Path(tempfile.mkdtemp(prefix="ru-review-warmup-"))
    path = directory / "silence.wav"
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(b"\x00\x00" * 16000)
    return path


def warm_up(speech: SpeechRecognizer) -> None:
    """Первый запрос не должен ждать загрузки и первого вызова моделей."""
    started = time.perf_counter()
    predict("Хороший фильм")
    path = _silent_wav()
    try:
        speech.transcribe(path)
    finally:
        _remove_directory(path.parent)
    logger.info("Models warmed up in %.1f s", time.perf_counter() - started)


def main() -> None:
    from src.bot import StartupError, load_models

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    host = os.getenv("SERVICE_HOST", "127.0.0.1")
    port = int(os.getenv("SERVICE_PORT", "8080"))
    limit = int(os.getenv("SERVICE_QUEUE_LIMIT", str(QUEUE_LIMIT)))
    deadline = float(os.getenv("SERVICE_DEADLINE_SECONDS", str(DEADLINE_SECONDS)))
    # Only for manual checks of late answers and expiry; must be 0 on the defense.
    debug_delay = float(os.getenv("SERVICE_DEBUG_DELAY_SECONDS", "0"))
    try:
        logger.info("Loading classifier and Whisper models")
        speech = load_models()
        warm_up(speech)
    except StartupError as exc:
        logger.error("Startup failed: %s", exc)
        raise SystemExit(1) from None
    except Exception as exc:
        logger.error("Warm-up failed: %s", type(exc).__name__)
        raise SystemExit(1) from None
    if debug_delay:
        logger.warning("SERVICE_DEBUG_DELAY_SECONDS=%s: every job is delayed artificially", debug_delay)
    queue = ReviewQueue(make_voice_processor(speech, debug_delay), make_text_processor(debug_delay),
                        limit=limit, deadline_seconds=deadline)
    logger.info("Service on http://%s:%d, queue limit %d, deadline %.0f s", host, port, limit, deadline)
    web.run_app(create_app(queue), host=host, port=port, print=None)


if __name__ == "__main__":
    main()
