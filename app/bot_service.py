"""Telegram-бот в режиме с отдельным сервисом (#58).

Бот не загружает модели: он скачивает голосовое из Telegram, передаёт его или текст
HTTP-сервису (``app/service.py``), сразу сообщает, что запрос принят, и присылает
расшифровку и класс, когда сервис закончит. Запасной режим в одном процессе — ``src/bot.py``.

Запуск: сначала ``python -m app.service``, затем ``python -m app.bot_service``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
from typing import Any

import aiohttp
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from app import service
from src.bot import (
    EMPTY_SPEECH_MESSAGE,
    EMPTY_TEXT_MESSAGE,
    MAX_TEXT_LENGTH,
    MAX_VOICE_SECONDS,
    MODEL_ERROR_MESSAGE,
    SPEECH_ERROR_MESSAGE,
    TOO_LONG_MESSAGE,
    TRANSCRIPT_TOO_LONG_MESSAGE,
    UNKNOWN_COMMAND_MESSAGE,
    UNSUPPORTED_MESSAGE,
    VOICE_DOWNLOAD_ERROR_MESSAGE,
    VOICE_TOO_LARGE_MESSAGE,
    StartupError,
    _VoiceBuffer,
    _VoiceTooLarge,
    check_voice_limits,
    format_prediction,
    get_bot_token,
    is_bot_command,
    protect_token_in_logs,
)


router = Router()
logger = logging.getLogger(__name__)

DEFAULT_SERVICE_URL = "http://127.0.0.1:8080"
# The deadline comes from the service with each accepted job. The bot waits a little
# longer to hear "expired" from the service; if it still gives up, it cancels the job.
WAIT_MARGIN_SECONDS = 15
POLL_SECONDS = 20
REQUEST_TIMEOUT_SECONDS = 30
MAX_POLL_ERRORS = 3


def _plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def format_duration(seconds: float) -> str:
    """Срок в родительном падеже после «больше»: «5 минут», «1 минуты», «90 секунд»."""
    total = max(1, round(seconds))
    if total >= 60 and total % 60 == 0:
        minutes = total // 60
        return f"{minutes} {_plural(minutes, 'минуты', 'минут', 'минут')}"
    return f"{total} {_plural(total, 'секунды', 'секунд', 'секунд')}"


def timeout_message(deadline_seconds: float) -> str:
    return (f"Обработка заняла больше {format_duration(deadline_seconds)}, запрос снят. "
            "Попробуйте отправить отзыв ещё раз.")


ACCEPTED_MESSAGE = "Принято, обрабатываю."
ACCEPTED_IN_QUEUE_MESSAGE = "Принято, обрабатываю. Перед вами в очереди: {ahead}."
QUEUE_FULL_MESSAGE = "Очередь заполнена. Попробуйте через минуту."
DUPLICATE_MESSAGE = (
    "Ваш предыдущий отзыв ещё обрабатывается. Дождитесь ответа и отправьте следующий."
)
SERVICE_UNAVAILABLE_MESSAGE = (
    "Сервис обработки сейчас недоступен. Попробуйте повторить запрос позже."
)
SERVICE_TIMEOUT_MESSAGE = timeout_message(service.DEADLINE_SECONDS)

START_TEXT = (
    "Привет! Я определяю тональность русскоязычных киноотзывов.\n\n"
    "Отправьте отзыв голосовым или обычным текстовым сообщением. "
    "Результат: отрицательная, нейтральная или положительная тональность.\n\n"
    f"Голосовое сообщение — до {MAX_VOICE_SECONDS} секунд и 5 МиБ, "
    f"текст — до {MAX_TEXT_LENGTH} символов.\n"
    "Подробнее: /help"
)

HELP_TEXT = (
    "Бот предназначен для анализа тональности русскоязычных отзывов о фильмах.\n"
    "Для других текстов результат классификации не имеет "
    "содержательного смысла.\n\n"
    "Как отправить отзыв:\n"
    "• голосовым сообщением — бот распознает речь и покажет распознанный текст;\n"
    "• обычным текстовым сообщением.\n\n"
    "Доступные классы:\n"
    "• отрицательная (negative);\n"
    "• нейтральная (neutral);\n"
    "• положительная (positive).\n\n"
    "Ограничения:\n"
    f"• голосовое сообщение — до {MAX_VOICE_SECONDS} секунд и до 5 МиБ;\n"
    f"• текст или распознанная речь — до {MAX_TEXT_LENGTH} символов;\n"
    "• отзывы обрабатываются по очереди, от одного пользователя — по одному;\n"
    "• если обработка слишком затянется, запрос снимается, и бот сообщит об этом.\n\n"
    "Распознавание речи может содержать ошибки. "
    "Показанная уверенность модели не является гарантией "
    "правильности классификации."
)

_CODE_MESSAGES = {
    service.EMPTY_SPEECH: EMPTY_SPEECH_MESSAGE,
    service.SPEECH_ERROR: SPEECH_ERROR_MESSAGE,
    service.TRANSCRIPT_TOO_LONG: TRANSCRIPT_TOO_LONG_MESSAGE,
    service.EMPTY_TEXT: EMPTY_TEXT_MESSAGE,
    service.TEXT_TOO_LONG: TOO_LONG_MESSAGE,
}


class ServiceUnavailableError(Exception):
    """Сервис не ответил или ответил не по протоколу."""


@dataclass(frozen=True)
class Submission:
    status: str  # accepted | queue_full | duplicate
    job_id: str | None = None
    ahead: int = 0
    deadline_seconds: float = service.DEADLINE_SECONDS


def _deadline(body: dict[str, Any]) -> float:
    value = body.get("deadline_seconds")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return float(service.DEADLINE_SECONDS)


class ServiceClient:
    """HTTP-клиент сервиса; одна сессия на всё время работы бота."""

    def __init__(self, base_url: str, *, poll_seconds: float = POLL_SECONDS,
                 retry_delay: float = 2.0, wait_margin: float = WAIT_MARGIN_SECONDS) -> None:
        self.base_url = base_url.rstrip("/")
        self.wait_margin = wait_margin
        self.poll_seconds = poll_seconds
        self.retry_delay = retry_delay
        self._session: aiohttp.ClientSession | None = None

    @property
    def session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS + self.poll_seconds))
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()

    async def _request(self, method: str, path: str, **kwargs: Any) -> tuple[int, dict[str, Any]]:
        try:
            async with self.session.request(method, self.base_url + path, **kwargs) as response:
                body = await response.json(content_type=None)
                return response.status, body if isinstance(body, dict) else {}
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            raise ServiceUnavailableError(type(exc).__name__) from None

    async def health(self) -> dict[str, Any]:
        status, body = await self._request("GET", "/health")
        if status != 200:
            raise ServiceUnavailableError(f"HTTP {status}")
        return body

    async def _submit(self, path: str, user: str, **kwargs: Any) -> Submission:
        status, body = await self._request("POST", path, headers={"X-User-Id": user}, **kwargs)
        if status == 202 and isinstance(body.get("job_id"), str):
            return Submission("accepted", body["job_id"], int(body.get("ahead", 0)), _deadline(body))
        if status == 429:
            return Submission("queue_full")
        if status == 409:
            return Submission("duplicate")
        raise ServiceUnavailableError(f"HTTP {status}")

    async def submit_voice(self, user: str, audio: bytes) -> Submission:
        return await self._submit("/v1/jobs/voice", user, data=audio)

    async def submit_text(self, user: str, text: str) -> Submission:
        return await self._submit("/v1/jobs/text", user, json={"text": text})

    async def cancel(self, job_id: str) -> None:
        """Снять задачу, чтобы пользователь мог отправить следующий отзыв; ошибки не критичны."""
        try:
            await self._request("DELETE", f"/v1/jobs/{job_id}")
        except ServiceUnavailableError as exc:
            logger.warning("Could not cancel the job: %s", exc)

    async def wait_result(self, job_id: str, deadline_seconds: float) -> dict[str, Any]:
        """Ждать результата; вернуть {"state": done|expired, ...} или бросить ServiceUnavailableError."""
        give_up_at = time.monotonic() + deadline_seconds + self.wait_margin
        errors = 0
        while time.monotonic() < give_up_at:
            try:
                status, body = await self._request("GET", f"/v1/jobs/{job_id}",
                                                   params={"wait": str(self.poll_seconds)})
            except ServiceUnavailableError:
                errors += 1
                if errors >= MAX_POLL_ERRORS:
                    raise
                await asyncio.sleep(self.retry_delay)
                continue
            errors = 0
            if status == 404:
                # The service was restarted and lost the job.
                raise ServiceUnavailableError("job not found")
            if status != 200:
                raise ServiceUnavailableError(f"HTTP {status}")
            if body.get("state") in ("done", "expired"):
                return body
        logger.warning("No answer from the service in time; cancelling the job")
        await self.cancel(job_id)
        return {"state": "expired"}


def format_result(body: dict[str, Any], *, voice: bool,
                  deadline_seconds: float = service.DEADLINE_SECONDS) -> str:
    if body.get("state") != "done":
        return timeout_message(deadline_seconds)
    result = body.get("result") or {}
    code = result.get("code")
    if code == service.OK:
        try:
            answer = format_prediction(result["prediction"])
        except (KeyError, TypeError, ValueError):
            logger.error("Service returned an invalid prediction")
            return MODEL_ERROR_MESSAGE
        if voice:
            return f"Распознанный текст:\n{result.get('transcript', '')}\n\n{answer}"
        return answer
    return _CODE_MESSAGES.get(code, MODEL_ERROR_MESSAGE)


def _user_id(message: Message) -> str:
    user = getattr(message, "from_user", None)
    return str(user.id if user is not None else message.chat.id)


async def process_via_service(message: Message, client: ServiceClient, *,
                              voice: bool, audio: bytes | None = None) -> None:
    """Отправить запрос в сервис, подтвердить приём и доставить результат."""
    user = _user_id(message)
    try:
        if voice:
            submission = await client.submit_voice(user, audio or b"")
        else:
            submission = await client.submit_text(user, message.text or "")
    except ServiceUnavailableError as exc:
        logger.warning("Service unavailable on submit: %s", exc)
        await message.answer(SERVICE_UNAVAILABLE_MESSAGE)
        return
    if submission.status == "queue_full":
        await message.answer(QUEUE_FULL_MESSAGE)
        return
    if submission.status == "duplicate":
        await message.answer(DUPLICATE_MESSAGE)
        return
    if submission.ahead:
        await message.answer(ACCEPTED_IN_QUEUE_MESSAGE.format(ahead=submission.ahead))
    elif voice:
        await message.answer(ACCEPTED_MESSAGE)
    try:
        body = await client.wait_result(submission.job_id, submission.deadline_seconds)
    except ServiceUnavailableError as exc:
        logger.warning("Service unavailable while waiting: %s", exc)
        await message.answer(SERVICE_UNAVAILABLE_MESSAGE)
        return
    await message.answer(format_result(body, voice=voice, deadline_seconds=submission.deadline_seconds))


@router.message(CommandStart())
async def start_handler(message: Message) -> None:
    await message.answer(START_TEXT)


@router.message(Command("help"))
async def help_handler(message: Message) -> None:
    await message.answer(HELP_TEXT)


@router.message(is_bot_command)
async def unknown_command_handler(message: Message) -> None:
    await message.answer(UNKNOWN_COMMAND_MESSAGE)


@router.message(F.text)
async def text_handler(message: Message, service_client: ServiceClient) -> None:
    await process_via_service(message, service_client, voice=False)


async def download_voice(bot: Bot, message: Message) -> bytes | str:
    """Скачать голосовое в память с проверкой размера; вернуть байты или текст отказа."""
    buffer = _VoiceBuffer(Path("voice.ogg"))
    try:
        await bot.download(message.voice.file_id, destination=buffer)
        return buffer.getvalue()
    except _VoiceTooLarge:
        logger.warning("Voice rejected: downloaded file exceeds the size limit")
        return VOICE_TOO_LARGE_MESSAGE
    except Exception as exc:
        logger.warning("Voice download failed: %s", type(exc).__name__)
        return VOICE_DOWNLOAD_ERROR_MESSAGE
    finally:
        buffer.close()


@router.message(F.voice)
async def voice_handler(message: Message, bot: Bot, service_client: ServiceClient) -> None:
    limit_message = check_voice_limits(message.voice)
    if limit_message is not None:
        await message.answer(limit_message)
        return
    audio = await download_voice(bot, message)
    if isinstance(audio, str):
        await message.answer(audio)
        return
    await process_via_service(message, service_client, voice=True, audio=audio)


@router.message()
async def unsupported_handler(message: Message) -> None:
    await message.answer(UNSUPPORTED_MESSAGE)


async def run_bot(token: str, client: ServiceClient) -> None:
    protect_token_in_logs(token)
    try:
        info = await client.health()
        logger.info("Service is up: %s", info)
    except ServiceUnavailableError as exc:
        # The bot still starts and tells users the service is unavailable.
        logger.warning("Service at %s is not reachable yet: %s", client.base_url, exc)
    bot = Bot(token=token)
    dispatcher = Dispatcher(service_client=client)
    dispatcher.include_router(router)
    try:
        await dispatcher.start_polling(bot)
    finally:
        await client.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        token = get_bot_token()
    except StartupError as exc:
        logger.error("Startup failed: %s", exc)
        raise SystemExit(1) from None
    protect_token_in_logs(token)
    # The deadline is not configured here: the service sends it with every accepted job.
    client = ServiceClient(os.getenv("SENTIMENT_SERVICE_URL", DEFAULT_SERVICE_URL))
    try:
        asyncio.run(run_bot(token, client))
    except Exception:
        logger.exception("Bot stopped because of an error")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
