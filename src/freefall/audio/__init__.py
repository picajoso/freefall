"""Audio: sources (WAV, mic), energy VAD, snap detector, pluggable STT, voice pipeline."""
from .sources import mic_chunks, read_wav, wav_chunks, write_wav
from .stt import FakeSTT, make_stt
from .transient import TransientEvent, TransientSnapDetector
from .vad import EnergyVAD, rms_dbfs
from .voice import VoiceEvent, VoicePipeline

__all__ = [
    "EnergyVAD", "FakeSTT", "TransientEvent", "TransientSnapDetector", "VoiceEvent",
    "VoicePipeline", "make_stt", "mic_chunks", "read_wav", "rms_dbfs", "wav_chunks",
    "write_wav",
]
