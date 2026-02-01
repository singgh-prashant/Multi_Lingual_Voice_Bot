

from dataclasses import dataclass
from typing import Any, Dict, List

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from .config import (
    DB_DIR,
    EMBEDDING_MODEL_NAME,
    RETRIEVAL_CONFIDENCE_THRESHOLD,
    GENERATION_CONFIDENCE_THRESHOLD,
)
from .translation_module import IndicTrans2Translator
from .conversation_manager import ConversationManager
from .llm_generator import LLMGenerator


@dataclass
class RAGResponse:
    query_text: str
    language: str
    translated_query: str
    retrieved_docs: List[Dict[str, Any]]
    answer_en: str
    answer_vernacular: str
    retrieval_score: float
    generation_score: float
    low_confidence: bool


class RAGPipeline:
   

    def __init__(self) -> None:
        # Translation module (OPUS-based Indic translator)
        self.translator = IndicTrans2Translator()

        # Conversation memory
        self.conv_manager = ConversationManager()

        # Embeddings + vector store
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        self.vectordb = Chroma(
            persist_directory=str(DB_DIR),
            embedding_function=self.embeddings,
        )

        # Local open-source LLM generator
        self.generator = LLMGenerator()

    

    def _retrieve(self, query_en: str, k: int = 3):
       
        docs = self.vectordb.similarity_search(query_en, k=k)
        confidence = 0.8 if docs else 0.0
        return docs, confidence

    def _score_answer(self, answer_en: str) -> float:
       
        if len(answer_en.strip()) < 30:
            return 0.3
        return 0.8

    

    def run(self, user_query_text: str) -> RAGResponse:
       
        lang = self.translator.detect_language_simple(user_query_text)

        
        query_en = self.translator.translate_to_english(user_query_text, lang)

        
        docs, retrieval_conf = self._retrieve(query_en)

        
        contexts = [d.page_content[:800] for d in docs] if docs else []

        
        if contexts:
            answer_en = self.generator.generate(query_en, contexts)
        else:
            answer_en = (
                "I don't have information about that in the database."
            )

       
        gen_conf = self._score_answer(answer_en)
        low_conf = (
            retrieval_conf < RETRIEVAL_CONFIDENCE_THRESHOLD
            or gen_conf < GENERATION_CONFIDENCE_THRESHOLD
        )

        
        if low_conf:
            
            fallback_en = "I don't have information about that in the database."
            answer_vernacular = self.translator.translate_from_english(
                fallback_en,
                lang,
            )
        else:
            answer_vernacular = self.translator.translate_from_english(
                answer_en,
                lang,
            )

        
        self.conv_manager.add_turn(user_query_text, answer_vernacular)

        
        return RAGResponse(
            query_text=user_query_text,
            language=lang,
            translated_query=query_en,
            retrieved_docs=[
                {"content": d.page_content, "metadata": d.metadata}
                for d in docs
            ],
            answer_en=answer_en,
            answer_vernacular=answer_vernacular,
            retrieval_score=retrieval_conf,
            generation_score=gen_conf,
            low_confidence=low_conf,
        )
