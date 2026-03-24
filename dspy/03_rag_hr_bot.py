"""
RAG over a tiny restaurant knowledge base using free Hugging Face embeddings.

Run:
    python 01_rag_restaurant.py
"""

import dspy
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)

lm = dspy.LM("openai/gpt-4.1-mini", temperature=0.2, max_tokens=4000)
dspy.settings.configure(lm=lm)

corpus: list[str] = [
    "Menu: Kottu (Chicken/Large) LKR 1650, Kottu (Veg/Large) LKR 1250, Fried Rice (Chicken) LKR 1450, Fried Rice (Veg) LKR 1100, Coke 400ml LKR 250, Water 500ml LKR 150.",
    "Delivery: Delivery hours 11:00–22:00 daily. Last order accepted at 21:30. Delivery zones: Colombo 1–15, Dehiwala, Mount Lavinia. Outside zones: pickup only.",
    "Promotions: Free delivery for orders over LKR 5000. Otherwise delivery fee LKR 250. Promo codes: SAVE10 gives 10% off food items only (not drinks).",
    "Refunds: If an item is missing or wrong, report within 2 hours of delivery with order ID. Refunds are processed in 3–5 business days to the original payment method.",
    "Dietary: Veg = no meat. Contains allergens: egg, soy, gluten possible in sauces. Request 'no chilli' or 'less spicy' in notes.",
]

# ---- Embeddings with SentenceTransformers --------------------
embedder = dspy.Embedder("openai/text-embedding-3-small")

search = dspy.retrievers.Embeddings(
    corpus=corpus,
    embedder=embedder,
    k=3,
)

class RagSignature(dspy.Signature):
    question: str = dspy.InputField()
    context: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Answer strictly using context; if not found, say you don't know.")

class RAG(dspy.Module):
    def __init__(self):
        self.respond = dspy.ChainOfThought(RagSignature)

    def forward(self, question: str):
        ctx_passages = search(question).passages
        context = "\n\n".join(f"- {p}" for p in ctx_passages)
        return self.respond(context=context, question=question)

rag = RAG()

def main():
    questions = [
        "What time is the last order accepted?",
        "Do you have free delivery and when?",
        "How long do refunds take?",
        "Is SAVE10 applied to drinks too?",
    ]
    for q in questions:
        pred = rag(question=q)
        print("\nQ:", q)
        print(pred)

if __name__ == "__main__":
    main()