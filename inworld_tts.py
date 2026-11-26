"""Inworld streaming text-to-speech: the agent's voice.

One WebSocket per call carries every reply as its own context, so a reply never waits for a
connection. The socket is opened before the call starts (a ready spare is kept in a small pool).
Each reply's text goes out as the model writes it; Inworld finds the sentence boundaries itself
(`autoModeStrategy: SENTENCE_BOUNDARY`) and returns mu-law 8 kHz audio, which Vobiz plays as is.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json
import logging
import time
from contextlib import suppress
from typing import AsyncIterator

from websockets.asyncio.client import connect
from websockets.protocol import State

log = logging.getLogger("tts")

_context_ids = itertools.count(1)


class TTSError(RuntimeError):
    pass


def strip_wav_header(chunk: bytes) -> bytes:
    """MULAW chunks are raw samples. Should one arrive as a WAV file, keep only its sample data:
    Vobiz plays raw audio, and a header would be heard as a click."""
    if chunk[:4] != b"RIFF":
        return chunk
    at = chunk.find(b"data", 12)
    return chunk[at + 8:] if at >= 0 else b""


def create_message(context_id: str, model: str, voice: str, speaking_rate: float = 1.0,
                   language: str = "") -> dict:
    audio = {"audioEncoding": "MULAW", "sampleRateHertz": 8000}  # what a phone call carries
    if speaking_rate != 1.0:
        audio["speakingRate"] = speaking_rate
    create = {"voiceId": voice, "modelId": model, "audioConfig": audio,
              # Text arrives as the model writes it: Inworld buffers it and speaks whole sentences.
              "autoMode": True, "autoModeStrategy": "SENTENCE_BOUNDARY"}
    if language:
        create["language"] = language  # also how numbers, dates and amounts are read
    return {"contextId": context_id, "create": create}


class TTSStream:
    """One reply: an Inworld context on the call's connection. Text in, mu-law 8 kHz audio out."""

    def __init__(self, conn: "TTSConnection", context_id: str) -> None:
        self.conn, self.id = conn, context_id
        self.queue: asyncio.Queue = asyncio.Queue()
        self._pending = ""

    async def feed(self, text: str) -> None:
        """Send streamed text in whole words, so a word split across two model chunks
        ("assis" + "tant") always reaches Inworld whole."""
        self._pending += text
        cut = max(self._pending.rfind(" "), self._pending.rfind("\n"))
        if cut < 0:
            return
        words, self._pending = self._pending[:cut + 1], self._pending[cut + 1:]
        if words.strip():
            await self.conn.send({"contextId": self.id, "sendText": {"text": words}})

    async def finish(self) -> None:
        """No more text: Inworld speaks the rest and ends the context with `contextClosed`."""
        rest, self._pending = self._pending, ""
        if rest.strip():
            await self.conn.send({"contextId": self.id, "sendText": {"text": rest}})
        await self.conn.send({"contextId": self.id, "closeContext": {}})

    async def audio(self) -> AsyncIterator[bytes]:
        while True:
            item = await self.queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    async def close(self) -> None:
        """Cancel the context if Inworld may still be producing it (barge-in, hang-up). A context
        that was only closed would be spoken, and billed, to the end."""
        if self.conn.streams.pop(self.id, None) is not None:
            with suppress(Exception):
                await self.conn.send({"contextId": self.id, "cancelContext": {}})
        self.queue.put_nowait(None)


class TTSConnection:
    def __init__(self, url: str, api_key: str, model: str, voice: str, speaking_rate: float = 1.0,
                 language: str = "") -> None:
        self.url, self.api_key = url, api_key
        self.model, self.voice, self.speaking_rate, self.language = model, voice, speaking_rate, language
        self.streams: dict[str, TTSStream] = {}
        self.ws = None
        self._reader: asyncio.Task | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> "TTSConnection":
        self.ws = await connect(self.url, open_timeout=10, max_size=None,
                                additional_headers={"Authorization": f"Basic {self.api_key}"})
        self._reader = asyncio.create_task(self._read())
        return self

    @property
    def usable(self) -> bool:
        return self.ws is not None and self.ws.state is State.OPEN

    async def send(self, message: dict) -> None:
        async with self._lock:
            await self.ws.send(json.dumps(message))

    async def stream(self, call_id: str | None = None) -> TTSStream:
        """A new context for one reply. `call_id` keeps the interface of the bridge; Inworld's
        context IDs only need to be unique on this connection."""
        stream = TTSStream(self, f"r{next(_context_ids)}")
        self.streams[stream.id] = stream
        await self.send(create_message(stream.id, self.model, self.voice, self.speaking_rate,
                                       self.language))
        return stream

    def _route(self, message: dict) -> None:
        result = message.get("result") or {}
        context_id = result.get("contextId") or message.get("contextId") or ""
        stream = self.streams.get(context_id)
        status = result.get("status") or message.get("error") or {}
        if isinstance(status, dict) and status.get("code"):
            error = TTSError(f"Inworld TTS error {status.get('code')}: {status.get('message')}")
            if stream is not None:
                self.streams.pop(context_id, None)
                stream.queue.put_nowait(error)
            elif not context_id and self.streams:
                # An error that names no context, such as the plan's concurrency limit (code 8),
                # answers the newest request: fail the open replies rather than wait for audio
                # that will never come.
                log.warning("%s", error)
                for open_stream in list(self.streams.values()):
                    open_stream.queue.put_nowait(error)
                self.streams.clear()
            else:
                log.warning("%s", error)
            return
        if stream is None:
            return  # a context we already cancelled: drop its late audio
        chunk = result.get("audioChunk") or {}
        content = chunk.get("audioContent") or result.get("audioContent")
        if content:
            audio = strip_wav_header(base64.b64decode(content))
            if audio:
                stream.queue.put_nowait(audio)
        if "contextClosed" in result:
            self.streams.pop(context_id, None)
            stream.queue.put_nowait(None)

    async def _read(self) -> None:
        try:
            async for raw in self.ws:
                if isinstance(raw, bytes):
                    continue
                self._route(json.loads(raw))
        except Exception as e:
            log.warning("Inworld TTS connection closed: %s", e)
        finally:
            for stream in list(self.streams.values()):
                stream.queue.put_nowait(TTSError("Inworld TTS connection closed"))
            self.streams.clear()

    async def close(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
        if self.ws is not None:
            with suppress(Exception):
                await self.ws.close()


class WarmTTS:
    """Hands each call a connected TTS socket and opens the next one in the background, so no
    greeting or reply ever waits for TCP, TLS and authentication."""

    # Inworld closes a socket after 10 minutes without activity: replace an unused spare sooner.
    SPARE_MAX_AGE_S = 480.0
    CHECK_EVERY_S = 30.0

    def __init__(self, url: str, api_key: str, model: str, voice: str, speaking_rate: float = 1.0,
                 language: str = "") -> None:
        self.args = (url, api_key, model, voice, speaking_rate, language)
        self._next: asyncio.Task | None = None
        self._born = 0.0

    def prime(self) -> None:
        if self._next is None or (self._next.done() and (self._next.cancelled()
                                                         or self._next.exception() is not None)):
            self._next = asyncio.create_task(TTSConnection(*self.args).connect())
            self._born = time.monotonic()

    async def keep_warm(self) -> None:
        """Run for the app's lifetime: keep a live spare socket ready for the next call."""
        while True:
            await asyncio.sleep(self.CHECK_EVERY_S)
            task = self._next
            if task is not None and task.done() and not task.cancelled() and task.exception() is None:
                conn = task.result()
                if not conn.usable or time.monotonic() - self._born > self.SPARE_MAX_AGE_S:
                    self._next = None  # no await before this: take() cannot get the old spare
                    await conn.close()
            self.prime()

    async def take(self) -> TTSConnection:
        self.prime()
        task, self._next = self._next, None
        try:
            conn = await task
        except Exception as e:
            log.warning("spare TTS socket failed (%s), opening a fresh one", e)
            conn = await TTSConnection(*self.args).connect()
        if not conn.usable:
            await conn.close()
            conn = await TTSConnection(*self.args).connect()
        self.prime()
        return conn

    async def close(self) -> None:
        task, self._next = self._next, None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            conn = await task
        except BaseException:
            return
        await conn.close()
