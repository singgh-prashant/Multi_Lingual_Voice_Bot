

import torch
from typing import List
from transformers import AutoTokenizer, AutoModelForCausalLM


class LLMGenerator:
 

    def __init__(self) -> None:
        self.model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading LLM: {self.model_name} on {self.device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).to(self.device)

    def _build_prompt(self, user_query_en: str, contexts: List[str]) -> str:
   
        
        joined_context = "\n\n---\n\n".join(contexts) if contexts else "No context available."

        prompt = f"""
You are a helpful assistant that answers questions about Indian government schemes,
banking products, and support programmes for farmers and citizens.

You MUST follow these rules:
- Use ONLY the information given in the CONTEXT section.
- If the answer is not present in the context, say exactly:
  "I don't have information about that in the database."
- Be concise and clear. Use bullet points only if needed.
- Answer in simple English.

CONTEXT:
{joined_context}

QUESTION:
{user_query_en}

ANSWER:
"""
        return prompt.strip()

    def generate(self, user_query_en: str, contexts: List[str]) -> str:
        """
        Generate an English answer grounded in the given contexts.
        """
        prompt = self._build_prompt(user_query_en, contexts)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.2,
                do_sample=False,     
                pad_token_id=self.tokenizer.eos_token_id,
            )

        full_text = self.tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        
        if "ANSWER:" in full_text:
            answer = full_text.split("ANSWER:")[-1].strip()
        else:
            answer = full_text.strip()

        return answer
