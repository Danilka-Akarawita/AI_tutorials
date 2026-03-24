"""
Tool-Using Agent (ReAct)

A delivery assistant that can calculate distance-based fees and ETA.
"""

import re
import dspy
from dotenv import load_dotenv

load_dotenv(override=True)

lm = dspy.LM("openai/gpt-4.1-mini", temperature=0.4, max_tokens=4000)
dspy.settings.configure(lm=lm)

# ---- Tools ---------------------------------------------------------------

def get_zone_km(zone: str) -> float:
    """Return approximate delivery distance (km) for a zone."""
    zones = {
        "colombo": 6.0,
        "dehiwala": 10.0,
        "mount lavinia": 14.0,
        "maharagama": 18.0,
    }
    return zones.get(zone.strip().lower(), 0.0)

def delivery_fee(km: float) -> float:
    """Simple fee rule: base 250 + 40 per km after 5km."""
    if km <= 0:
        return 0.0
    base = 250.0
    extra = max(0.0, km - 5.0) * 40.0
    return base + extra

def estimate_eta_minutes(km: float, is_rush_hour: bool = False) -> int:
    """ETA estimator using average speed."""
    if km <= 0:
        return 0
    speed_kmh = 18.0 if is_rush_hour else 25.0
    minutes = int((km / speed_kmh) * 60)
    return max(10, minutes)

def safe_calc(expression: str) -> float:
    """Safe eval for basic math."""
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expression):
        raise ValueError(f"Unable to evaluate expression '{expression}'")
    return eval(expression)

# ---- End Tools -----------------------------------------------------------

zone_tool = dspy.Tool(get_zone_km, name="ZoneKM")
fee_tool = dspy.Tool(delivery_fee, name="Fee")
eta_tool = dspy.Tool(estimate_eta_minutes, name="ETA")
calc_tool = dspy.Tool(safe_calc, name="Calc")

delivery_agent = dspy.ReAct(
    "prompt -> answer",
    tools=[zone_tool, fee_tool, eta_tool, calc_tool],
)

def main():
    q = "Customer is in Dehiwala. What delivery fee and ETA during rush hour? Also compute total if order is 3250 + fee."
    pred = delivery_agent(prompt=q)

    print("\n--- DSPy History ---")
    print(dspy.inspect_history())

    print("\n--- Prediction ---")
    print(pred)

if __name__ == "__main__":
    main()