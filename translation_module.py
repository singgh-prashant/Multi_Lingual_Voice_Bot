

from typing import Literal

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from langdetect import detect

LangCode = Literal["en", "hi", "bn"]


class IndicTrans2Translator:
    

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    
        self.hi_en_tokenizer = AutoTokenizer.from_pretrained(
            "Helsinki-NLP/opus-mt-hi-en"
        )
        self.hi_en_model = AutoModelForSeq2SeqLM.from_pretrained(
            "Helsinki-NLP/opus-mt-hi-en"
        ).to(self.device)

        self.en_hi_tokenizer = AutoTokenizer.from_pretrained(
            "Helsinki-NLP/opus-mt-en-hi"
        )
        self.en_hi_model = AutoModelForSeq2SeqLM.from_pretrained(
            "Helsinki-NLP/opus-mt-en-hi"
        ).to(self.device)

        # Bengali -> English
        self.bn_en_tokenizer = AutoTokenizer.from_pretrained(
            "Helsinki-NLP/opus-mt-bn-en"
        )
        self.bn_en_model = AutoModelForSeq2SeqLM.from_pretrained(
            "Helsinki-NLP/opus-mt-bn-en"
        ).to(self.device)

       

    def detect_language_simple(self, text: str) -> LangCode:
        try:
            lang = detect(text)
        except Exception:
            return "en"

        if lang.startswith("hi"):
            return "hi"
        if lang.startswith("bn"):
            return "bn"
        return "en"

   

    def _translate_with_model(self, text: str, tokenizer, model) -> str:
        inputs = tokenizer(
            [text],
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                num_beams=4,
                max_new_tokens=128,
            )

        decoded = tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        return decoded[0]

   

    def translate_to_english(self, text: str, source_lang: LangCode) -> str:
        
        if source_lang == "en":
            return text

        if source_lang == "hi":
            return self._translate_with_model(
                text, self.hi_en_tokenizer, self.hi_en_model
            )

        if source_lang == "bn":
            return self._translate_with_model(
                text, self.bn_en_tokenizer, self.bn_en_model
            )

        
        return text

    def translate_from_english(self, text: str, target_lang: LangCode) -> str:
        
        if target_lang == "en":
            return text

        if target_lang == "hi":
            return self._translate_with_model(
                text, self.en_hi_tokenizer, self.en_hi_model
            )

        if target_lang == "bn":
            
            return text

       
        return text
