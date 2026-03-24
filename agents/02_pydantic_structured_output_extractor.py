"""
Pydantic Structured Output Extractor

- Takes messy input text
- Uses gpt-4.1-mini
- Forces JSON output
- Validates using Pydantic

Run:
    python 02_pydantic_structured_output_extractor.py
"""

import json
import os
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

load_dotenv(override=True)

client = OpenAI()


# -------------------- 1) Define Schema --------------------

class Ticket(BaseModel):
    customer_name: str = Field("", description="Customer name if present else empty string")
    phone: str = Field("", description="Phone number if present else empty string")
    intent: Literal["new_order", "delivery_issue", "refund_request", "general_question"]
    priority: Literal["low", "medium", "high"]
    order_id: str = Field("", description="Order ID if present else empty string")
    items: str = Field("", description="Requested items or change else empty string")
    address: str = Field("", description="Delivery address if present else empty string")
    preferred_time: str = Field("", description="Requested time if present else empty string")
    sentiment_negative: bool = Field(False, description="True if tone is angry/frustrated")
    summary: str = Field(..., description="One sentence summary")


SYSTEM_INSTRUCTIONS = """
You are a strict information extraction engine.
Return ONLY valid JSON matching the provided schema.
Do not add extra fields.
If unknown, use empty string "" for strings and false for booleans.
"""


# -------------------- 2) Extraction Function --------------------

def extract_ticket(message: str) -> Ticket:
    schema = Ticket.model_json_schema()

    prompt = f"""
Extract structured information from the message below.

MESSAGE:
{message}

Follow this JSON schema exactly:
{json.dumps(schema, indent=2)}

Return ONLY valid JSON.
"""

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": prompt},
        ],
    )

    raw_output = response.output_text.strip()

    data = json.loads(raw_output)

    return Ticket.model_validate(data)


# -------------------- 3) Demo --------------------

def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Set it in .env file.")

    samples = [
        "hey, this is Nimal. can u send 2x chicken kottu + 1x coke to 32/1 temple rd, dehiwala. need before 8pm pls.",
        "Order #CV-88421 still not delivered!! i paid already. where is the rider?? I'm really upset. call me 0771234567",
        "Hi, I want to cancel my order 99210. wrong item selected. how to refund?",
    ]

    for i, text in enumerate(samples, start=1):
        print(f"\n--- Sample {i} ---")
        try:
            ticket = extract_ticket(text)
            print(ticket.model_dump_json(indent=2))
        except ValidationError as ve:
            print("Validation error:")
            print(ve)
        except json.JSONDecodeError:
            print("Model did not return valid JSON.")
        except Exception as e:
            print("Unexpected error:", e)


if __name__ == "__main__":
    main()