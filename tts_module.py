

import uuid
from pathlib import Path
from gtts import gTTS

from .config import OUTPUT_AUDIO_DIR


class TTSEngine:
   

    def __init__(self, default_lang: str = "hi") -> None:
        self.default_lang = default_lang
        OUTPUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, lang: str) -> str:
       

       
        lang_map = {
            "hi": "hi",
            "bn": "bn",
            "en": "en"
        }

        tts_lang = lang_map.get(lang, "en")

        tts = gTTS(text=text, lang=tts_lang)

        out_path = OUTPUT_AUDIO_DIR / f"tts_{lang}_{uuid.uuid4().hex}.wav"
        tts.save(str(out_path))

        print(f"[REAL TTS] Audio saved at: {out_path}")
        return str(out_path)
