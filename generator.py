import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Configure Gemini with your API key
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

class AnswerGenerator:
    def __init__(self, model_name="gemini-1.5-flash"):
        """
        Initialize the AnswerGenerator with the Gemini flash model.
        flash = faster, higher free quota, lower cost.
        """
        self.model = genai.GenerativeModel(model_name)

    def generate_answer(self, query, docs):
        """
        Generates an answer to the query using the given context docs.
        """
        # Combine docs into context
        context = "\n\n".join([d["content"] for d in docs])
        sources = ", ".join([d["filename"] for d in docs])

        # Prompt for Gemini
        prompt = (
            "You are an assistant that answers ONLY using the provided context.\n"
            "If the answer is not in the context, say: 'I cannot find this in the provided document.'\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\nAnswer:"
        )

        # Generate answer
        response = self.model.generate_content(prompt)
        return response.text.strip(), sources
