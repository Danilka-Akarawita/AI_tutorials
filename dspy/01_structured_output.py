"""
Structured Output Extraction (Chat Orders)

Turn messy customer chat messages into structured JSON order tickets.

Run:
    python 01_structured_output_chat_orders.py
"""

from typing import Literal, Optional
import dspy
from dotenv import load_dotenv

load_dotenv(override=True)

lm = dspy.LM("openai/gpt-4.1-mini", temperature=0.2, max_tokens=4000)
dspy.settings.configure(lm=lm)


class OrderChat(dspy.Signature):
    message: str = dspy.InputField(desc="Raw chat message(s) from customer")

    customer_name: str = dspy.OutputField(desc="Customer name if present, else empty string")
    phone: str = dspy.OutputField(desc="Phone number if present, else empty string")
    intent: Literal["new_order", "delivery_issue", "refund_request", "general_question"] = dspy.OutputField()
    priority: Literal["low", "medium", "high"] = dspy.OutputField(desc="Urgency based on language/time sensitivity")
    order_id: str = dspy.OutputField(desc="Order ID if present, else empty string")
    items: str = dspy.OutputField(desc="What they want to buy / change. Empty if unknown.")
    address: str = dspy.OutputField(desc="Delivery address if present, else empty string")
    preferred_time: str = dspy.OutputField(desc="Requested delivery time if present, else empty string")
    sentiment_negative: bool = dspy.OutputField(desc="True if angry/frustrated tone")
    summary: str = dspy.OutputField(desc="One-sentence summary")


extract_order = dspy.Predict(OrderChat)

sample_messages = [
    """
    hey, this is Nimal. can u send 2x chicken kottu + 1x coke
    to 32/1 temple rd, dehiwala. need before 8pm pls.
    """,
    """
    Order #CV-88421 still not delivered!! i paid already. where is the rider??
    I'm really upset. call me 0771234567
    """,
    """
    Hi, I want to cancel my order 99210. wrong item selected. how to refund?
    """,
]


def main() -> None:
    for raw in sample_messages:
        pred = extract_order(message=raw.strip())
        print("\n--- Structured Order Ticket ---")
        print(pred)

    print("\n--- DSPy History ---")
    print(dspy.inspect_history())


if __name__ == "__main__":
    main()