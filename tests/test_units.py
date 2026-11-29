import asyncio
import base64
import hashlib
import hmac
import json

import pytest

import config as config_module
from app import valid_signature
from audio import ULAW_TO_PCM, Reslicer, SpeechDetector, loudness, ulaw_to_pcm16
from bridge import is_farewell
from config import PHRASES, Config, normalise_host
from inworld_stt import Event, STTError, parse, transcribe_config
from inworld_tts import TTSConnection, TTSError, TTSStream, create_message, strip_wav_header


def test_ulaw_table_matches_g711_reference_points():
    assert ULAW_TO_PCM[0xFF] == 0 and ULAW_TO_PCM[0x7F] == 0  # both mu-law zeros
    assert ULAW_TO_PCM[0x00] == -32124 and ULAW_TO_PCM[0x80] == 32124  # the extremes


def test_ulaw_to_pcm16_is_little_endian_linear16_at_the_same_rate():
    pcm = ulaw_to_pcm16(bytes([0xFF, 0x00, 0x80, 0x7F]))
    assert len(pcm) == 8  # 2 bytes per sample, no resampling
    assert pcm[0:2] == b"\x00\x00"  # silence
    assert int.from_bytes(pcm[2:4], "little", signed=True) == -32124
    assert int.from_bytes(pcm[4:6], "little", signed=True) == 32124
    assert ulaw_to_pcm16(b"") == b""


def test_loudness_separates_silence_from_speech():
    assert loudness(b"\xff" * 160) == 0
    assert loudness(b"\x80" * 160) > 30000


def test_reslicer_emits_exact_20ms_frames_and_pads_the_tail():
    r = Reslicer()
    assert [len(f) for f in r.feed(b"\x01" * 330)] == [160, 160]
    tail = r.flush()
    assert len(tail) == 160 and tail.endswith(b"\xff")
    assert r.flush() is None


def test_speech_detector_needs_sustained_speech_above_the_noise_floor():
    d = SpeechDetector(needed=15, window=20)
    for _ in range(100):
        d.feed(120)  # a noisy line
    assert d.floor == 120 and d.threshold == 480
    for _ in range(6):
        d.feed(3000)  # a cough
    assert not d.talking
    for _ in range(14):
        d.feed(120)
    for _ in range(15):
        d.feed(2500)  # 300 ms of speech
    assert d.talking


def test_normalise_host():
    assert normalise_host("https://abc.trycloudflare.com/") == "abc.trycloudflare.com"
    with pytest.raises(ValueError):
        normalise_host("https://abc.example.com/docs")


@pytest.mark.parametrize("text, goodbye", [
    ("Bye.", True), ("Okay, goodbye.", True), ("Thank you, bye bye.", True),
    ("Bye, have a good day.", True), ("Good bye then.", True), ("Okay thanks a lot, bye!", True),
    ("Goodbye for now.", True), ("Bye, see you.", True),
    ("Can you say goodbye in Hindi?", False), ("I said bye to my friend.", False),
    ("What is today's date?", False), ("Hello, hello. Continue, continue.", False),
    ("Byelaws are rules.", False),
    ("ठीक है, धन्यवाद, बाय।", True), ("ओके बाय", True), ("अलविदा", True),
    ("बाय, फिर मिलते हैं।", True), ("Okay thank you, bye-bye.", True),
    ("बाय का मतलब क्या है?", False), ("मैंने दोस्त को बाय बोला।", False),
])
def test_is_farewell(text, goodbye):
    assert is_farewell(text) is goodbye


def test_vobiz_signature_v3():
    url, nonce, token = "https://agent.example.com/answer", "12345678901234567890", "secret-token"
    good = base64.b64encode(hmac.new(token.encode(), f"{url}.{nonce}".encode(),
                                     hashlib.sha256).digest()).decode()
    assert valid_signature(url, nonce, good, token)
    assert valid_signature(url + "?CallUUID=abc", nonce, good, token)  # the query is not signed
    assert not valid_signature(url, "98765432109876543210", good, token)
    assert not valid_signature(url, nonce, good, "another-token")
    assert not valid_signature(url, "", good, token)


def test_stt_parse_turns_inworld_results_into_words_and_turn_ends():
    def result(text, final):
        return {"result": {"transcription": {"transcript": text, "isFinal": final}}}
    assert parse(result("What time", False)) == [Event("partial", "What time")]
    # A final transcript is the whole turn, sent when Inworld decides the caller has finished.
    assert parse(result("What time is it?", True)) == [Event("final", "What time is it?"), Event("end")]
    assert parse(result("", True)) == [Event("end")]  # a turn with no words
    assert parse(result("  ", False)) == []
    assert parse({"result": {"speechStarted": {"startTimeMs": 0}}}) == []
    assert parse({"result": {"usage": {"modelId": "inworld/inworld-stt-1"}}}) == []
    with pytest.raises(STTError, match="16"):
        parse({"error": {"code": 16, "message": "Unauthenticated"}})


def test_stt_transcribe_config_streams_binary_pcm16_at_8khz_with_turn_detection():
    cfg = Config("secret-key", "g", language="hi", end_of_turn_threshold=0.6,
                 max_turn_silence_ms=900, min_end_of_turn_silence_ms=300)
    msg = transcribe_config(cfg)
    assert msg["audioProtocol"] == "BINARY"
    c = msg["transcribeConfig"]
    assert c["modelId"] == "inworld/inworld-stt-1" and c["audioEncoding"] == "LINEAR16"
    assert c["sampleRateHertz"] == 8000 and c["numberOfChannels"] == 1 and c["language"] == "hi"
    assert c["endOfTurnConfidenceThreshold"] == 0.6
    assert c["inworldSttV1Config"] == {"maxTurnSilence": 900, "minEndOfTurnSilenceWhenConfident": 300}
    default = transcribe_config(Config("k", "g"))["transcribeConfig"]
    assert default["inworldSttV1Config"] == {"maxTurnSilence": 768}  # no minimum: Inworld's own
    other = transcribe_config(Config("k", "g", stt_model="assemblyai/universal-streaming"))
    assert "inworldSttV1Config" not in other["transcribeConfig"]  # tuning is Inworld-model only
    assert "secret-key" not in json.dumps(msg)  # the key goes in the Authorization header


def test_tts_create_message_asks_for_mulaw_8k_and_sentence_boundaries():
    msg = create_message("r1", "inworld-tts-2", "Ashley")
    create = msg["create"]
    assert msg["contextId"] == "r1" and create["voiceId"] == "Ashley"
    assert create["modelId"] == "inworld-tts-2"
    assert create["audioConfig"] == {"audioEncoding": "MULAW", "sampleRateHertz": 8000}
    assert create["autoMode"] is True and create["autoModeStrategy"] == "SENTENCE_BOUNDARY"
    assert "language" not in create
    tuned = create_message("r2", "inworld-tts-2-flash", "Ashley", 1.2, "en-IN")["create"]
    assert tuned["audioConfig"]["speakingRate"] == 1.2 and tuned["language"] == "en-IN"


def test_strip_wav_header_keeps_only_samples():
    samples = b"\x7f\x80" * 10
    header = b"RIFF" + b"\x00" * 4 + b"WAVE" + b"fmt " + (16).to_bytes(4, "little") + b"\x00" * 16
    assert strip_wav_header(header + b"data" + len(samples).to_bytes(4, "little") + samples) == samples
    assert strip_wav_header(samples) == samples


class _Conn:
    def __init__(self):
        self.sent, self.streams = [], {}

    async def send(self, message):
        self.sent.append(json.loads(json.dumps(message)))


async def test_tts_feed_sends_whole_words_then_closes_the_context():
    conn = _Conn()
    s = TTSStream(conn, "r1")
    conn.streams["r1"] = s
    for piece in [" Hel", "lo the", "re, I am your assis", "tant."]:
        await s.feed(piece)
    await s.finish()
    texts = [m["sendText"]["text"] for m in conn.sent if "sendText" in m]
    assert texts == ["Hello ", "there, I am your ", "assistant."]
    assert conn.sent[-1] == {"contextId": "r1", "closeContext": {}}  # speak the rest, then close
    assert {m["contextId"] for m in conn.sent} == {"r1"}


async def test_tts_close_cancels_a_context_still_producing_audio():
    conn = _Conn()
    s = TTSStream(conn, "r1")
    conn.streams["r1"] = s
    await s.close()  # barge-in: Inworld must stop, and stop billing
    assert conn.sent == [{"contextId": "r1", "cancelContext": {}}]
    await s.close()  # already cancelled: nothing more is sent
    assert len(conn.sent) == 1


async def test_tts_route_delivers_audio_then_ends_and_drops_late_audio():
    conn = TTSConnection("wss://x", "k", "inworld-tts-2", "Ashley")
    s = TTSStream(conn, "r1")
    conn.streams["r1"] = s
    audio = base64.b64encode(b"\x7f" * 320).decode()
    conn._route({"result": {"contextId": "r1", "contextCreated": {}}})
    conn._route({"result": {"contextId": "r1", "audioChunk": {"audioContent": audio}}})
    conn._route({"result": {"contextId": "r1", "contextClosed": {}}})
    assert [chunk async for chunk in s.audio()] == [b"\x7f" * 320]
    assert "r1" not in conn.streams
    conn._route({"result": {"contextId": "r1", "audioChunk": {"audioContent": audio}}})  # dropped
    bad = TTSStream(conn, "r2")
    conn.streams["r2"] = bad
    conn._route({"result": {"contextId": "r2", "status": {"code": 5, "message": "voice not found"}}})
    with pytest.raises(TTSError, match="voice not found"):
        async for _ in bad.audio():
            pass


async def test_tts_error_without_a_context_fails_the_open_reply():
    conn = TTSConnection("wss://x", "k", "inworld-tts-2", "Ashley")
    s = TTSStream(conn, "r1")
    conn.streams["r1"] = s
    # The plan's concurrency limit is reported as a bare error, naming no context.
    conn._route({"error": {"code": 8, "message": "maximum allowed number of active WebSocket "
                                                 "TTS contexts: 5 is reached", "details": []}})
    with pytest.raises(TTSError, match="error 8"):
        async for _ in s.audio():
            pass
    assert conn.streams == {}


async def test_warm_tts_replaces_a_spare_before_inworld_closes_it(monkeypatch):
    import inworld_tts
    made = []

    class FakeConn:
        def __init__(self, *args):
            self.usable, self.closed = True, False
            made.append(self)

        async def connect(self):
            return self

        async def close(self):
            self.closed, self.usable = True, False

    monkeypatch.setattr(inworld_tts, "TTSConnection", FakeConn)
    pool = inworld_tts.WarmTTS("wss://x", "k", "inworld-tts-2", "Ashley")
    pool.CHECK_EVERY_S, pool.SPARE_MAX_AGE_S = 0.01, 0.0  # every spare is already too old
    pool.prime()
    warm = asyncio.create_task(pool.keep_warm())
    await asyncio.sleep(0.1)
    warm.cancel()
    assert len(made) >= 2 and made[0].closed  # the old spare was closed and replaced
    conn = await pool.take()
    assert conn.usable and not conn.closed
    await pool.close()


def test_thinking_is_off_for_flash_and_minimal_for_lite():
    from llm import LLM
    llm = LLM(Config("k", "g"))  # thinking "off" by default
    assert llm.thinking_for("gemini-3.5-flash").thinking_budget == 0
    assert llm.thinking_for("gemini-3.5-flash-lite").thinking_level.value.lower() == "minimal"
    assert llm.thinking_for("gemini-3.6-flash").thinking_budget == 0  # the fallback accepts a zero budget
    assert LLM(Config("k", "g", llm_thinking="low")).thinking_for("gemini-3.5-flash").thinking_level.value.lower() == "low"


def test_config_load_validates_the_environment(monkeypatch):
    for name in ("INWORLD_API_KEY", "GEMINI_API_KEY", "PUBLIC_HOSTNAME", "INWORLD_TTS_REGION",
                 "INWORLD_TTS_API_KEY",
                 "END_OF_TURN_THRESHOLD", "MAX_TURN_SILENCE_MS", "MIN_END_OF_TURN_SILENCE_MS",
                 "SPEAKING_RATE", "INWORLD_TTS_LANGUAGE", "INWORLD_VOICE", "INWORLD_TTS_MODEL",
                 "STREAM_SECRET", "PORT", "HTTP_PORT", "AGENT_LANGUAGE", "GREETING",
                 "LLM_THINKING", "TIMEZONE"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="INWORLD_API_KEY"):
        config_module.load()
    monkeypatch.setenv("INWORLD_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.setenv("PUBLIC_HOSTNAME", "https://agent.example.com/")
    cfg = config_module.load()
    assert cfg.public_hostname == "agent.example.com"
    assert cfg.stt_url == "wss://api.inworld.ai/stt/v1/transcribe:streamBidirectional"
    assert cfg.tts_url == "wss://api.inworld.ai/tts/v1/voice:streamBidirectional"
    assert cfg.stt_model == "inworld/inworld-stt-1" and cfg.tts_model == "inworld-tts-2-flash"
    assert cfg.llm_model == "gemini-3.5-flash-lite" and cfg.llm_fallback_model == "gemini-3.6-flash"
    assert "Answer general knowledge questions" in cfg.system_prompt  # flash-lite refuses them otherwise
    assert cfg.voice_language == "en"
    assert cfg.tts_api_key == "k"
    monkeypatch.setenv("INWORLD_TTS_REGION", "in")
    with pytest.raises(SystemExit, match="INWORLD_TTS_API_KEY"):  # keys are region-specific
        config_module.load()
    monkeypatch.setenv("INWORLD_TTS_API_KEY", "k-in")
    india = config_module.load()
    assert india.tts_url == "wss://api.in.inworld.ai/tts/v1/voice:streamBidirectional"
    assert india.tts_api_key == "k-in" and india.inworld_api_key == "k"
    assert india.stt_url == cfg.stt_url  # speech-to-text runs only in the US region
    monkeypatch.setenv("INWORLD_TTS_REGION", "mars")
    with pytest.raises(SystemExit, match="INWORLD_TTS_REGION"):
        config_module.load()
    monkeypatch.setenv("INWORLD_TTS_REGION", "us")
    assert config_module.load().tts_api_key == "k"  # a regional key is not used in the US
    monkeypatch.setenv("AGENT_LANGUAGE", "hi")
    hindi = config_module.load()
    assert hindi.greeting == PHRASES["hi"]["greeting"] and hindi.fallback == PHRASES["hi"]["fallback"]
    assert hindi.voice_language == "hi"
    monkeypatch.setenv("INWORLD_TTS_LANGUAGE", "en-IN")
    assert config_module.load().voice_language == "en-IN"
    monkeypatch.setenv("INWORLD_TTS_LANGUAGE", "en IN")
    with pytest.raises(SystemExit, match="INWORLD_TTS_LANGUAGE"):
        config_module.load()
    monkeypatch.delenv("INWORLD_TTS_LANGUAGE")
    monkeypatch.setenv("GREETING", "Hello there.")
    assert config_module.load().greeting == "Hello there."  # GREETING always wins
    for bad in ("en_US:en", "ta"):  # a gettext value; a language Inworld STT does not hear
        monkeypatch.setenv("AGENT_LANGUAGE", bad)
        with pytest.raises(SystemExit, match="AGENT_LANGUAGE"):
            config_module.load()
    monkeypatch.setenv("AGENT_LANGUAGE", "en")
    assert config_module.load().llm_thinking == "off"
    monkeypatch.setenv("LLM_THINKING", "none")
    with pytest.raises(SystemExit, match="LLM_THINKING"):
        config_module.load()
    monkeypatch.delenv("LLM_THINKING")
    monkeypatch.setenv("TIMEZONE", "Asia/Kolkata")
    assert config_module.load().timezone == "Asia/Kolkata"
    monkeypatch.setenv("TIMEZONE", "India/Somewhere")
    with pytest.raises(SystemExit, match="TIMEZONE"):
        config_module.load()
    monkeypatch.delenv("TIMEZONE")
    for name, bad in (("END_OF_TURN_THRESHOLD", "1.5"), ("MAX_TURN_SILENCE_MS", "10"),
                      ("SPEAKING_RATE", "3")):
        monkeypatch.setenv(name, bad)
        with pytest.raises(SystemExit, match=name):
            config_module.load()
        monkeypatch.delenv(name)
    monkeypatch.setenv("MAX_TURN_SILENCE_MS", "800")
    monkeypatch.setenv("MIN_END_OF_TURN_SILENCE_MS", "900")  # the minimum above the maximum
    with pytest.raises(SystemExit, match="MIN_END_OF_TURN_SILENCE_MS"):
        config_module.load()
