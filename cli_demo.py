

from .stt_module import STTEngine
from .rag_pipeline import RAGPipeline
from .tts_module import TTSEngine


def main():

    print("\n========= MULTILINGUAL VOICE BOT =========")


    stt = STTEngine(lang="hi")
    rag = RAGPipeline()
    tts = TTSEngine()

    
    user_text = stt.transcribe()

    print("\n=============================")
    print("Running RAG pipeline...\n")

    response = rag.run(user_text)

    print("\n[Detected language]:", response.language)
    print("\n[Translated query (EN)]:", response.translated_query)

    print("\n[Answer (English)]:")
    print(response.answer_en)

    print("\n[Answer (user language)]:")
    print(response.answer_vernacular)

    print("\n[Retrieval confidence]:", response.retrieval_score)
    print("[Generation confidence]:", response.generation_score)
    print("[Low confidence fallback?]:", response.low_confidence)

    print("\nSynthesizing answer...\n")
    audio_path = tts.synthesize(response.answer_vernacular, response.language)
    print("[Audio reply saved at]:", audio_path)


if __name__ == "__main__":
    main()
