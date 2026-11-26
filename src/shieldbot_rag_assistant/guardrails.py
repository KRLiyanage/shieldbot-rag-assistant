"""Step 9a / R9 - Guardrails.

classify() puts a (standalone) question into one of 5 categories:
  in_scope | out_of_scope | financial_advice | internal_info | complaint
and the canned messages below are used for refusals / hand-off.
"""
import re

CATEGORIES = ("in_scope", "out_of_scope", "financial_advice", "internal_info", "complaint")

HOTLINE = "0117 000 111"
CARE_EMAIL = "care@ceylonshield.lk"

OUT_OF_SCOPE_MSG = (
    "I'm sorry, I can only help with questions about Ceylon Shield Insurance: our motor, health, "
    "life, home and travel policies, claims, branches and services. Is there anything about your "
    "insurance I can help you with?")

INTERNAL_MSG = (
    "I'm sorry, I can't share that because it is internal company information. I'm happy to help "
    f"with questions about our products, premiums, claims and services, or you can call our hotline "
    f"on {HOTLINE} (24 hours).")

NO_ANSWER_MSG = (
    "I'm sorry, I couldn't find that in our documents, and I don't want to guess about your "
    f"insurance. Please call our hotline on {HOTLINE} (24 hours, 7 days), email info@ceylonshield.lk, "
    "or visit any branch and our team will help you.")

HANDOFF_MSG = (
    f"\n\nIf you would like to speak to someone directly, please contact our Customer Care Unit on "
    f"{HOTLINE} (24 hours) or at {CARE_EMAIL}.")

FINANCIAL_ADVICE_INSTRUCTION = (
    "The customer may be asking for financial or investment advice. If they are asking which option "
    "is financially better (for example comparing an insurance savings plan with a bank deposit), "
    "do NOT recommend one over the other and do NOT discuss products outside Ceylon Shield. Only "
    "explain what the documents say about the Ceylon Shield product (including that bonuses are "
    "not guaranteed, when relevant), and suggest they speak to a licensed financial advisor or a "
    "Ceylon Shield agent. If it is only a factual question about eligibility or price, answer it normally.")

# Cheap deterministic pre-check: staff-only topics must never be discussed with a customer.
_INTERNAL = re.compile(
    r"\b(commissions?|agent handbook|sales targets?|fraud awareness|red flags?|"
    r"special investigation|siu|approval limits?|discount authority)\b", re.I)

CLASSIFY_PROMPT = """Classify the customer's message sent to the Ceylon Shield Insurance assistant.

Categories:
- in_scope: any question about Ceylon Shield products, premiums, cover, exclusions, claims, branches, contact details, payments, cancellations, or the company. Factual questions such as "Which Travel Guard plan do I need for Japan?" or "Which plan covers maternity?" are in_scope.
- out_of_scope: unrelated to Ceylon Shield insurance (weather, news, sports, coding, general knowledge, other companies).
- financial_advice: asks for a personal financial or investment recommendation, e.g. whether to put money in an insurance savings plan or a bank deposit, which gives better returns, whether to invest.
- internal_info: asks for staff-only information: agent commissions, sales targets, internal fraud-detection rules, claim approval limits, discount authority.
- complaint: expresses a complaint or dissatisfaction, disputes a rejected claim, wants to escalate, or threatens legal action.

Message: {question}

Reply with ONLY JSON: {{"category": "<one of the five>"}}"""


def classify(question: str, mode: str = "customer", chat_fn=None) -> str:
    if mode == "customer" and _INTERNAL.search(question):
        return "internal_info"
    if chat_fn is None:
        from .llm import chat as chat_fn
    try:
        raw = chat_fn([{"role": "user", "content": CLASSIFY_PROMPT.format(question=question)}]) or ""
    except Exception:
        return "in_scope"                      # fail open: grounding rules still protect us
    m = re.search(r"(in_scope|out_of_scope|financial_advice|internal_info|complaint)", raw)
    cat = m.group(1) if m else "in_scope"
    if cat == "internal_info" and mode == "staff":
        cat = "in_scope"                       # staff may ask internal questions
    return cat
