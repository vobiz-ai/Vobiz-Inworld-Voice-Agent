"""Everything read from the environment lives here, so tests can build a Config directly."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_SYSTEM_PROMPT = (
    "You are the voice assistant on a Vobiz phone line, talking to a caller on a live call. "
    "Vobiz carries the call, Inworld hears the caller and speaks your words, and you write the "
    "replies. Be warm, brief and natural: one or two short spoken sentences per reply, one "
    "question at a time. Never use markdown, lists, emojis or stage directions. Say numbers, "
    "dates, times and amounts the way a person says them. Repeat back names, numbers and dates "
    "to confirm them. Answer general knowledge questions from what you know, for example about "
    "well-known people, places, history, science, sport or how things work. This is a demo line "
    "that is not connected to any company systems, so you cannot see a specific business's "
    "hours, prices, policies, orders or accounts: if the caller asks for those, say you do not "
    "have that information on this line and offer to help with something else. If you are not "
    "sure of a fact, say so rather than guess."
)

# The 30 languages Inworld STT (`inworld/inworld-stt-1`) hears, by the ISO 639 code it takes.
# The name goes into the prompt, so Gemini replies in that language.
LANGUAGE_NAMES = {
    "ar": "Arabic", "yue": "Cantonese", "zh": "Chinese", "cs": "Czech", "da": "Danish",
    "nl": "Dutch", "en": "English", "fil": "Filipino", "fi": "Finnish", "fr": "French",
    "de": "German", "el": "Greek", "hi": "Hindi", "hu": "Hungarian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "mk": "Macedonian", "ms": "Malay",
    "fa": "Persian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "es": "Spanish", "sv": "Swedish", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese",
}

# Inworld's API hosts. Speech-to-text runs only in the US region. Text-to-speech also runs in
# the EU and India regions: those are Enterprise-plan deployments, provisioned per organization,
# with API keys created in that region's Portal (a US key does not work there, and vice versa).
INWORLD_HOSTS = {"us": "api.inworld.ai", "eu": "api.eu.inworld.ai", "in": "api.in.inworld.ai"}
STT_HOST = INWORLD_HOSTS["us"]

# What the agent says without the model, per language. Other languages: set GREETING, GOODBYE
# and REPROMPT (the fallback and time-limit lines then stay in English).
PHRASES = {
    "en": {
        "greeting": "Hi! You're through to the Vobiz voice agent, powered by Inworld. How can I help?",
        "goodbye": "Thanks for calling. Goodbye!",
        "reprompt": "Are you still there?",
        "fallback": "Sorry, I didn't quite get that. Could you say it again?",
        "time_limit": "We've reached the time limit for this call. Thanks for calling, goodbye!",
    },
    "hi": {
        "greeting": "नमस्ते! आप Vobiz के वॉइस एजेंट से बात कर रहे हैं, जो Inworld पर चलता है। "
                    "मैं आपकी क्या मदद कर सकती हूँ?",
        "goodbye": "कॉल करने के लिए धन्यवाद। अलविदा!",
        "reprompt": "क्या आप अभी भी लाइन पर हैं?",
        "fallback": "माफ़ कीजिए, मैं ठीक से समझ नहीं पाई। क्या आप दोबारा कह सकते हैं?",
        "time_limit": "इस कॉल का समय पूरा हो गया है। कॉल करने के लिए धन्यवाद, अलविदा!",
    },
}


def normalise_host(raw: str) -> str:
    """Accept `https://host/` but reject a path: it would be doubled into every URL we build."""
    host = raw.strip().removeprefix("https://").removeprefix("http://").rstrip("/")
    if not host or "/" in host or " " in host:
        raise ValueError(f"PUBLIC_HOSTNAME must be a bare hostname, got {raw!r}")
    return host


@dataclass(frozen=True)
class Config:
    inworld_api_key: str
    gemini_api_key: str
    public_hostname: str = "localhost"
    # The agent
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    greeting: str = PHRASES["en"]["greeting"]
    goodbye: str = PHRASES["en"]["goodbye"]
    reprompt: str = PHRASES["en"]["reprompt"]
    fallback: str = PHRASES["en"]["fallback"]  # said when a reply fails before the caller hears it
    time_limit: str = PHRASES["en"]["time_limit"]  # said when MAX_CALL_S is reached
    language: str = "en"  # ISO 639 code: the hearing hint and the reply language
    # Inworld hears the caller and decides when they have finished (US region: STT runs only there).
    stt_model: str = "inworld/inworld-stt-1"
    end_of_turn_threshold: float = 0.4  # confidence that the caller has finished (Inworld's default)
    max_turn_silence_ms: int = 768  # silence that ends the turn even when Inworld is unsure
    min_end_of_turn_silence_ms: int = 0  # silence before Inworld checks for the end; 0 = its default
    # Gemini writes the reply.
    llm_model: str = "gemini-3.5-flash-lite"  # the fastest to start replying (~0.5 s on calls)
    llm_fallback_model: str = "gemini-3.6-flash"  # asked when the main model fails or stalls
    llm_thinking: str = "off"  # off (fastest for voice) | minimal | low | medium | high
    max_reply_tokens: int = 200
    # Inworld speaks the reply.
    tts_model: str = "inworld-tts-2-flash"  # lowest latency; inworld-tts-2 is the most natural
    voice: str = "Ashley"
    speaking_rate: float = 1.0  # 0.5-1.5
    tts_language: str = ""  # BCP-47, e.g. en-IN or hi-IN; empty = the agent language's default locale
    tts_region: str = "us"  # us | eu | in; eu and in are Enterprise regions with their own keys
    inworld_tts_api_key: str = ""  # the key for a non-US TTS region; empty = inworld_api_key
    # Call behaviour
    barge_in_ms: int = 300  # caller speech that stops the agent mid-reply; a cough is shorter
    no_input_s: float = 8.0  # silence after the agent speaks before it checks in, then closes
    max_call_s: int = 900  # a call this long is closed politely
    timezone: str = ""  # IANA name, e.g. Asia/Kolkata, for today's date and time; empty = the host's
    # Transport and security
    stream_secret: str = ""
    vobiz_auth_token: str = ""  # when set, Vobiz webhook signatures are verified
    clear_ack_timeout_s: float = 0.5
    max_calls: int = 20
    log_transcripts: bool = True  # caller and agent words in the log; turn off in production
    bind_host: str = "127.0.0.1"
    http_port: int = 5050

    @property
    def language_name(self) -> str:
        return LANGUAGE_NAMES.get(self.language, self.language)

    @property
    def voice_language(self) -> str:
        """The language Inworld TTS speaks in: it also reads numbers, dates and amounts that way.
        A short code (`en`, `hi`) is Inworld's default locale for it (en-US, hi-IN)."""
        return self.tts_language or self.language

    @property
    def stt_url(self) -> str:
        return f"wss://{STT_HOST}/stt/v1/transcribe:streamBidirectional"

    @property
    def tts_url(self) -> str:
        return f"wss://{INWORLD_HOSTS[self.tts_region]}/tts/v1/voice:streamBidirectional"

    @property
    def tts_api_key(self) -> str:
        return self.inworld_tts_api_key or self.inworld_api_key


def load() -> Config:
    def get(name: str, default: str = "") -> str:
        return (os.getenv(name) or default).strip()

    def num(name: str, default, kind=int):
        raw = get(name, str(default))
        try:
            return kind(raw)
        except ValueError:
            raise SystemExit(f"{name} must be a number, got {raw!r}.") from None

    missing = [n for n in ("INWORLD_API_KEY", "GEMINI_API_KEY", "PUBLIC_HOSTNAME") if not get(n)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in .env (see .env.example).")
    try:
        host = normalise_host(get("PUBLIC_HOSTNAME"))
    except ValueError as e:
        raise SystemExit(str(e))
    secret = get("STREAM_SECRET")
    if secret and not (secret.isascii() and secret.isalnum()):
        raise SystemExit("STREAM_SECRET must be ASCII letters and digits (it is a URL path segment).")
    d = Config("", "")
    # AGENT_LANGUAGE, not LANGUAGE: Linux desktops set LANGUAGE (e.g. en_US:en) for gettext.
    language = get("AGENT_LANGUAGE", d.language).lower()
    if language not in LANGUAGE_NAMES:
        raise SystemExit(f"AGENT_LANGUAGE must be a language Inworld STT hears ({', '.join(sorted(LANGUAGE_NAMES))}), "
                         f"got {language!r}.")
    tts_language = get("INWORLD_TTS_LANGUAGE")
    if tts_language and not re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*", tts_language):
        raise SystemExit(f"INWORLD_TTS_LANGUAGE must be a BCP-47 tag such as en-IN or hi-IN, got {tts_language!r}.")
    region = get("INWORLD_TTS_REGION", d.tts_region).lower()
    if region not in INWORLD_HOSTS:
        raise SystemExit(f"INWORLD_TTS_REGION must be one of {', '.join(INWORLD_HOSTS)}, got {region!r}.")
    tts_key = get("INWORLD_TTS_API_KEY")
    if region != "us" and not tts_key:
        raise SystemExit(f"INWORLD_TTS_REGION={region} needs INWORLD_TTS_API_KEY: a key created in that "
                         f"region's Inworld Portal (keys are region-specific). INWORLD_API_KEY stays a "
                         f"US key, for speech-to-text.")
    phrases = PHRASES.get(language, PHRASES["en"])
    timezone = get("TIMEZONE")
    if timezone:
        try:
            ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError):
            raise SystemExit(f"TIMEZONE must be an IANA time zone such as Asia/Kolkata, got {timezone!r}.") from None
    thinking = get("LLM_THINKING", d.llm_thinking).lower()
    if thinking not in ("off", "minimal", "low", "medium", "high"):
        raise SystemExit(f"LLM_THINKING must be off, minimal, low, medium or high, got {thinking!r}.")
    threshold = num("END_OF_TURN_THRESHOLD", d.end_of_turn_threshold, float)
    if not 0.0 <= threshold <= 1.0:
        raise SystemExit("END_OF_TURN_THRESHOLD must be between 0 and 1.")
    max_silence = num("MAX_TURN_SILENCE_MS", d.max_turn_silence_ms)
    min_silence = num("MIN_END_OF_TURN_SILENCE_MS", d.min_end_of_turn_silence_ms)
    if not 20 <= max_silence <= 5000:
        raise SystemExit("MAX_TURN_SILENCE_MS must be between 20 and 5000.")
    if min_silence and not 20 <= min_silence <= max_silence:
        raise SystemExit("MIN_END_OF_TURN_SILENCE_MS must be between 20 and MAX_TURN_SILENCE_MS.")
    rate = num("SPEAKING_RATE", d.speaking_rate, float)
    if not 0.5 <= rate <= 1.5:
        raise SystemExit("SPEAKING_RATE must be between 0.5 and 1.5.")
    return Config(
        inworld_api_key=get("INWORLD_API_KEY"),
        gemini_api_key=get("GEMINI_API_KEY"),
        public_hostname=host,
        system_prompt=get("SYSTEM_PROMPT", d.system_prompt),
        greeting=get("GREETING", phrases["greeting"]),
        goodbye=get("GOODBYE", phrases["goodbye"]),
        reprompt=get("REPROMPT", phrases["reprompt"]),
        fallback=phrases["fallback"],
        time_limit=phrases["time_limit"],
        language=language,
        stt_model=get("INWORLD_STT_MODEL", d.stt_model),
        end_of_turn_threshold=threshold,
        max_turn_silence_ms=max_silence,
        min_end_of_turn_silence_ms=min_silence,
        llm_model=get("LLM_MODEL", d.llm_model),
        llm_fallback_model=get("LLM_FALLBACK_MODEL", d.llm_fallback_model),
        llm_thinking=thinking,
        max_reply_tokens=num("MAX_REPLY_TOKENS", d.max_reply_tokens),
        tts_model=get("INWORLD_TTS_MODEL", d.tts_model),
        voice=get("INWORLD_VOICE", d.voice),
        speaking_rate=rate,
        tts_language=tts_language,
        tts_region=region,
        inworld_tts_api_key=tts_key if region != "us" else "",
        barge_in_ms=num("BARGE_IN_MS", d.barge_in_ms),
        no_input_s=num("NO_INPUT_S", d.no_input_s, float),
        max_call_s=num("MAX_CALL_S", d.max_call_s),
        stream_secret=secret,
        vobiz_auth_token=get("VOBIZ_AUTH_TOKEN"),
        clear_ack_timeout_s=num("CLEAR_ACK_TIMEOUT_S", d.clear_ack_timeout_s, float),
        max_calls=num("MAX_CALLS", d.max_calls),
        log_transcripts=get("LOG_TRANSCRIPTS", "true").lower() not in ("false", "0", "no", "off"),
        timezone=timezone,
        bind_host=get("BIND_HOST", d.bind_host),
        http_port=num("PORT" if get("PORT") else "HTTP_PORT", d.http_port),
    )
