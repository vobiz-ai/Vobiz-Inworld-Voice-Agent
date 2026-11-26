"""Inworld streaming speech-to-text: the agent's ears.

The caller's mu-law 8 kHz audio is decoded to 16-bit PCM (LINEAR16 at 8 kHz) and streamed to Inworld
STT as binary frames. Inworld streams the words back as it hears them and, with its end-of-turn
model, sends a final transcript when the caller has finished their thought: that is when the agent
starts its reply. One session per call.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress
from dataclasses import dataclass
from typing import AsyncIterator

from websockets.asyncio.client import connect

from audio import ulaw_to_pcm16
from config import Config

log = logging.getLogger("stt")

CLOSE_WAIT_S = 1.0  # after closeStream, how long the server may take to drain before we close


class STTError(RuntimeError):
    pass


@dataclass
class Event:
    kind: str  # "final" (the turn's words) | "partial" (the current guess) | "end"
    text: str = ""


def transcribe_config(cfg: Config) -> dict:
    """The session's first message. Audio goes as raw binary frames, not base64 JSON."""
    config = {
        "modelId": cfg.stt_model,
        "audioEncoding": "LINEAR16",  # 16-bit signed little-endian PCM
        "sampleRateHertz": 8000,  # the rate of the samples we send: a phone call is 8 kHz
        "numberOfChannels": 1,
        "language": cfg.language,
        "endOfTurnConfidenceThreshold": cfg.end_of_turn_threshold,
    }
    if cfg.stt_model.startswith("inworld/"):
        # Inworld's own model: the end-of-turn silences (measured by Inworld in 96 ms steps).
        tuning = {"maxTurnSilence": cfg.max_turn_silence_ms}
        if cfg.min_end_of_turn_silence_ms:
            tuning["minEndOfTurnSilenceWhenConfident"] = cfg.min_end_of_turn_silence_ms
        config["inworldSttV1Config"] = tuning
    return {"transcribeConfig": config, "audioProtocol": "BINARY"}


def parse(message: dict) -> list[Event]:
    """One Inworld message -> events. A partial transcript is the current guess for the whole
    turn so far; a final one (`isFinal`) is the turn's words, sent when the turn has ended."""
    if "error" in message:
        error = message["error"]
        if isinstance(error, dict):
            raise STTError(f"Inworld STT error {error.get('code')}: {error.get('message')}")
        raise STTError(f"Inworld STT error: {error}")
    transcription = (message.get("result") or {}).get("transcription")
    if not transcription:
        return []  # speechStarted, speechStopped and usage are not needed by the bridge
    text = transcription.get("transcript", "")
    if transcription.get("isFinal"):
        return ([Event("final", text)] if text.strip() else []) + [Event("end")]
    return [Event("partial", text)] if text.strip() else []


class STTSession:
    def __init__(self, cfg: Config, call_id: str | None = None) -> None:
        self.cfg, self.call_id = cfg, call_id
        self.ws = None

    async def connect(self) -> None:
        self.ws = await connect(self.cfg.stt_url, open_timeout=10, max_size=None,
                                additional_headers={"Authorization": f"Basic {self.cfg.inworld_api_key}"})
        await self.ws.send(json.dumps(transcribe_config(self.cfg)))

    async def send_audio(self, ulaw: bytes) -> None:
        await self.ws.send(ulaw_to_pcm16(ulaw))

    async def events(self) -> AsyncIterator[Event]:
        async for raw in self.ws:
            if isinstance(raw, bytes):
                continue
            for event in parse(json.loads(raw)):
                yield event

    async def close(self) -> None:
        """Send closeStream, so Inworld finalizes and ends the session, then close the socket."""
        ws, self.ws = self.ws, None
        if ws is None:
            return
        with suppress(Exception):
            await ws.send(json.dumps({"closeStream": {}}))
        with suppress(Exception):
            await asyncio.wait_for(ws.close(), CLOSE_WAIT_S)
