

import sounddevice as sd
from scipy.io.wavfile import write
import whisper
import tempfile


class STTEngine:
    

    def __init__(self, lang: str = "hi"):
        self.lang = lang

        print("Loading Whisper STT model (small, CPU)...")
        self.model = whisper.load_model("small")

    def record_audio(self, duration: int = 6, samplerate: int = 16000):
        
        print("\n🎤 Listening... Speak now (", duration, "seconds )")
        audio = sd.rec(
            int(duration * samplerate),
            samplerate=samplerate,
            channels=1,
        )
        sd.wait()
        return audio, samplerate

    def transcribe(self, audio_file_path=None) -> str:
       

        
        audio, sr = self.record_audio()

        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        write(tmp_file.name, sr, audio)

        result = self.model.transcribe(tmp_file.name, language="hi")

        text = result["text"].strip()

        print("\n[Live Transcript]\n", text)

        return text
