"""Generate a synthetic support-bot request log with typical budget problems.

- The system prompt opens with a per-request line (date, customer tier) before
  ~1.5k tokens of fixed policy, so nothing after it can be prefix-cached.
- A fixed <examples> block of six worked tickets sits in the system prompt.
- The final user turn repeats the "answer format" paragraph that is already in
  the system prompt.
- Tool schemas are sent with every request.
Everything is made up; no real customer data.
"""

import json
import random
import sys
from pathlib import Path

rng = random.Random(11)

TOPICS = ["Returns", "Refunds", "Damaged items", "Missing items", "Late deliveries", "Double charges",
          "Address changes", "Cancellations", "Warranty claims", "Gift orders", "Store credit", "Escalation"]
POLICY = "\n\n".join(
    f"{t} policy. Customers can raise {t.lower()} issues within thirty days of delivery. Always confirm the order number "
    f"and check the order history with the lookup tool before answering. Do not quote amounts, dates or outcomes that the "
    f"tool output does not show. If the customer is upset, acknowledge the problem in one sentence, then move to the next "
    f"step. If the case needs an exception to this policy, or the order value is above the self-service limit for the "
    f"customer's tier, use the escalate tool and tell the customer a human agent will reply within one business day. "
    f"Keep a neutral tone, avoid blaming the courier or the warehouse, and never ask for card numbers or passwords."
    for t in TOPICS)
FORMAT = ("Answer format: reply in at most four short sentences, quote the order number back to the customer, never promise a "
          "refund amount before inspection, and end with one clear next step for the customer to take.")
EXAMPLES = "<examples>\n" + "\n\n".join(
    f"Ticket: My order {1000 + i} arrived damaged, what now?\nAgent: Sorry about order {1000 + i}. Please reply with a photo of the "
    "damage and keep the packaging. Once we inspect it we will refund or replace it within seven business days. Next step: send the photo here."
    for i in range(6)) + "\n</examples>"
TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {
    "order_id": {"type": "string", "description": "Order number, digits only"}, "reason": {"type": "string"}}, "required": ["order_id"]}}}
    for n, d in [("lookup_order", "Fetch order status, items and shipping events"), ("start_return", "Open a return for an order"),
                 ("issue_refund", "Refund an inspected return"), ("escalate", "Hand the conversation to a human agent")]]
QUESTIONS = ["Where is my order {o}?", "Order {o} is missing an item.", "Can I return order {o}? It does not fit.",
             "I was charged twice for order {o}.", "Order {o} arrived broken, I want my money back today."]


def main(out: str, n: int = 200) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for i in range(n):
            o = rng.randrange(10000, 99999)
            header = f"Today is 2026-12-{rng.randrange(1, 29):02d}. Customer tier: {rng.choice(['free', 'plus', 'pro'])}. Locale: {rng.choice(['en-IN', 'en-US', 'en-GB'])}."
            system = f"{header}\n\nYou are the support assistant for an online store.\n\n{POLICY}\n\n{FORMAT}\n\n{EXAMPLES}"
            user = f"{rng.choice(QUESTIONS).format(o=o)}\n\n{FORMAT}"
            req = {"model": "chat-model", "tools": TOOLS,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            fh.write(json.dumps({"request": req}) + "\n")
    print(f"wrote {n} requests to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "out" / "requests.jsonl"))
