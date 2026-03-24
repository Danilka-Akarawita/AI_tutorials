"""
Chain-of-Thought Reasoning

A hiring risk checker that explains why a candidate is accepted or rejected.
"""

from typing import Literal
import dspy
from dotenv import load_dotenv

load_dotenv(override=True)

lm = dspy.LM("openai/gpt-4.1-mini", temperature=0.3, max_tokens=4000)
dspy.settings.configure(lm=lm)


class JobScreening(dspy.Signature):
    candidate_profile: str = dspy.InputField()

    fit_level: Literal["poor", "average", "strong"] = dspy.OutputField()
    hire: bool = dspy.OutputField(desc="Should we hire this candidate?")
    salary_band: Literal["junior", "mid", "senior"] = dspy.OutputField()


screen_candidate = dspy.ChainOfThought(JobScreening)

sample_profile = """
Name: Arjun Perera
Experience: 5 years backend development
Tech stack: Python, Django, PostgreSQL
Previous role: Senior Software Engineer
Expected salary: $4,000/month
Notice period: 1 month
"""


def main():
    pred = screen_candidate(candidate_profile=sample_profile)

    print("\n--- DSPy History ---")
    print(dspy.inspect_history())

    print("\n--- Prediction ---")
    print(pred)


if __name__ == "__main__":
    main()