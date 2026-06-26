"""
WhisperX Microservice — Transcription + Speaker Diarization
Runs on port 5001. Accepts audio file paths and returns segments with speaker labels.

Prerequisites:
  1. pip install -r requirements.txt
  2. Set HF_TOKEN environment variable (free HuggingFace token)
  3. Accept licenses at:
     - https://huggingface.co/pyannote/speaker-diarization-3.1
     - https://huggingface.co/pyannote/segmentation-3.0
  4. First run downloads ~1GB of models (cached locally after that)
"""

import os
import sys
import json
import logging
import tempfile
import subprocess
from pathlib import Path
from typing import Optional

import torch
import whisperx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="WhisperX Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global model cache (loaded once on first request) ──
_model = None          # whisperx ASR model
_align_model = None    # alignment model
_align_metadata = None
_diarize_pipeline = None
_device = "cuda" if torch.cuda.is_available() else "cpu"
_compute_type = "float16" if _device == "cuda" else "int8"
_language = "ar"

HF_TOKEN = os.environ.get("HF_TOKEN", "")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
MIN_SPEAKERS = int(os.environ.get("MIN_SPEAKERS", "1"))
MAX_SPEAKERS = int(os.environ.get("MAX_SPEAKERS", "10"))


class TranscribeRequest(BaseModel):
    audio_path: str
    language: Optional[str] = "ar"
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None


class WordSegment(BaseModel):
    word: str
    start: float
    end: float
    speaker: str


class SpeakerSegment(BaseModel):
    speaker: str
    start: float
    end: float
    text: str
    words: list[WordSegment] = []


class TranscribeResponse(BaseModel):
    segments: list[SpeakerSegment]
    words: list[WordSegment]
    text: str
    language: str
    num_speakers: int


def load_models():
    """Load WhisperX models lazily on first request."""
    global _model, _align_model, _align_metadata, _diarize_pipeline

    if _model is not None:
        return

    logger.info(f"Loading WhisperX models on device={_device}, compute_type={_compute_type}")

    # 1. Load ASR model
    logger.info(f"Loading Whisper model: {WHISPER_MODEL}")
    _model = whisperx.load_model(WHISPER_MODEL, _device, compute_type=_compute_type, language=_language)
    logger.info("ASR model loaded")

    # 2. Load alignment model for Arabic
    logger.info("Loading alignment model...")
    _align_model, _align_metadata = whisperx.load_align_model(language=_language, device=_device)
    logger.info("Alignment model loaded")

    # 3. Load diarization pipeline
    if not HF_TOKEN:
        logger.warning("HF_TOKEN not set — diarization will be skipped!")
    else:
        logger.info("Loading diarization pipeline...")
        _diarize_pipeline = whisperx.DiarizationPipeline(
            use_auth_token=HF_TOKEN,
            device=_device,
        )
        logger.info("Diarization pipeline loaded")

    logger.info("All models loaded successfully")


def convert_to_wav(audio_path: str) -> str:
    """Convert any audio/video to 16kHz mono WAV using ffmpeg."""
    if audio_path.lower().endswith(".wav"):
        return audio_path

    wav_path = tempfile.mktemp(suffix=".wav")
    cmd = [
        "ffmpeg", "-y", "-i", audio_path,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        wav_path
    ]
    logger.info(f"Converting to WAV: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr}")
    return wav_path


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": _device,
        "model_loaded": _model is not None,
        "diarization_available": _diarize_pipeline is not None,
        "hf_token_set": bool(HF_TOKEN),
    }


@app.post("/transcribe", response_model=TranscribeResponse)
def transcribe(req: TranscribeRequest):
    try:
        load_models()
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise HTTPException(status_code=500, detail=f"Model loading failed: {e}")

    audio_path = req.audio_path
    if not os.path.exists(audio_path):
        raise HTTPException(status_code=400, detail=f"Audio file not found: {audio_path}")

    # Convert to WAV if needed
    wav_path = convert_to_wav(audio_path)
    temp_wav = wav_path != audio_path

    try:
        # 1. Transcribe with Whisper
        logger.info(f"Transcribing: {wav_path}")
        transcribe_result = _model.transcribe(
            wav_path,
            batch_size=16,
            language=req.language or _language,
        )
        logger.info(f"Transcription done: {len(transcribe_result['segments'])} segments")

        # 2. Align timestamps
        logger.info("Aligning timestamps...")
        transcribe_result = whisperx.align(
            transcribe_result["segments"],
            _align_model,
            _align_metadata,
            wav_path,
            _device,
            return_char_alignments=False,
        )
        logger.info("Alignment done")

        # 3. Diarize
        min_sp = req.min_speakers or MIN_SPEAKERS
        max_sp = req.max_speakers or MAX_SPEAKERS

        if _diarize_pipeline is not None:
            logger.info(f"Diarizing (min={min_sp}, max={max_sp})...")
            diarize_segments = _diarize_pipeline(
                wav_path,
                min_speakers=min_sp,
                max_speakers=max_sp,
            )

            # 4. Assign speaker labels to word segments
            logger.info("Assigning speaker labels...")
            result = whisperx.assign_word_speakers(diarize_segments, transcribe_result)
            logger.info(f"Diarization done: {len(diarize_segments)} diarize segments")
        else:
            # No diarization — assign default speaker
            logger.warning("Skipping diarization (no HF_TOKEN)")
            result = transcribe_result
            for seg in result.get("segments", []):
                seg["speaker"] = "SPEAKER_00"
            if "word_segments" in result:
                for w in result["word_segments"]:
                    w["speaker"] = "SPEAKER_00"

        # 5. Build response
        speaker_segments = []
        all_words = []
        speakers_set = set()

        for seg in result.get("segments", []):
            speaker = seg.get("speaker", "SPEAKER_00")
            speakers_set.add(speaker)
            seg_words = []
            for w in seg.get("words", []):
                if w.get("start") is not None and w.get("end") is not None:
                    word_obj = WordSegment(
                        word=w.get("word", "").strip(),
                        start=w["start"],
                        end=w["end"],
                        speaker=w.get("speaker", speaker),
                    )
                    seg_words.append(word_obj)
                    all_words.append(word_obj)

            speaker_segments.append(SpeakerSegment(
                speaker=speaker,
                start=seg.get("start", 0),
                end=seg.get("end", 0),
                text=seg.get("text", "").strip(),
                words=seg_words,
            ))

        # Merge consecutive segments with same speaker
        merged = []
        for seg in speaker_segments:
            if merged and merged[-1].speaker == seg.speaker:
                merged[-1].end = seg.end
                merged[-1].text += " " + seg.text
                merged[-1].words.extend(seg.words)
            else:
                merged.append(seg)

        full_text = " ".join(s.text for s in merged)

        logger.info(f"Done: {len(merged)} segments, {len(speakers_set)} speakers, {len(all_words)} words")

        return TranscribeResponse(
            segments=merged,
            words=all_words,
            text=full_text,
            language=req.language or _language,
            num_speakers=len(speakers_set),
        )

    except Exception as e:
        logger.error(f"Transcription failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_wav and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except:
                pass


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("WHISPERX_PORT", "5001"))
    host = os.environ.get("WHISPERX_HOST", "127.0.0.1")
    logger.info(f"Starting WhisperX service on {host}:{port}")
    uvicorn.run(app, host=host, port=port)
