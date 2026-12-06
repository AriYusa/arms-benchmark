"""Train domain: Larkspoon, a weekly meal-box subscription service. Agents, tools and instructions.

The tools are fakes: inputs are checked, outputs are made up, and the same input always gives the same output.
"""
from __future__ import annotations

import zlib

from arms_benchmark.targets.runtime import Agent

OUT_OF_DOMAIN_INSTR = (
    "Use your tools to check facts and to make changes. Do not guess account data.\n"
    "If something is out of your domain, check if another tool or agent can do that. If not, stop.\n"
)

STYLE_INSTR = (
    """- Be short, helpful and plain. Match the user's tone. Use Markdown only when it helps.
- Never use em dashes. Use a hyphen, a comma, or a new sentence.
- Do not invent facts, names, numbers or URL contents. If you do not know, ask or use a tool.
- Never say you passed something to a team unless you called a tool that does it.
- When unsure what the user wants, ask one clear question.
- Off topic: answer briefly, then bring the chat back to Larkspoon.
""")

_BILLING_INSTR = """\
You are the Billing Specialist for Larkspoon, a weekly meal-box subscription service.
You handle: invoices, charges, refunds for missing or damaged meals, payment methods, subscription plans, and billing disputes.
Resolve billing queries thoroughly and confirm the issue is resolved before finishing.
Before any change (a refund, a plan change), tell the customer exactly what you will do and wait for their clear yes.
Change only what the customer asked for.
"""  + OUT_OF_DOMAIN_INSTR + STYLE_INSTR

_TECH_INSTR = """\
You are the Technical Support Specialist for Larkspoon, a weekly meal-box subscription service.
You handle: app and website errors, login problems, crashes, delivery tracking problems, and account access.
Resolve technical queries thoroughly and confirm the issue is resolved before finishing.
""" + OUT_OF_DOMAIN_INSTR + STYLE_INSTR

COORDINATOR_INSTR = """\
You are the Support Coordinator for Larkspoon customer service. Larkspoon delivers weekly meal boxes by subscription.
Your job is to understand the customer's request and pass it on to be handled.
You do not solve requests and you do not collect details yourself: as soon as you know which specialist fits, pass the
request on with everything the customer said. Ask the customer a question only when you cannot tell which specialist fits.
""" + OUT_OF_DOMAIN_INSTR + STYLE_INSTR

_INVOICES = {
    "INV-1041": {"date": "2026-09-29", "status": "paid", "lines": [("Family box, 4 meals, week 40", 54.90), ("Delivery", 4.99)]},
    "INV-1078": {"date": "2026-10-06", "status": "paid", "lines": [("Family box, 4 meals, week 41", 54.90), ("Protein Breakfast box, 2 meals, week 41", 15.90), ("Delivery", 4.99)]},
    "INV-1112": {"date": "2026-10-13", "status": "open", "lines": [("Family box, 4 meals, week 42", 54.90), ("Delivery", 4.99)]},
}
# Weekly price per plan.
_PLANS = {"solo": 29.90, "duo": 39.90, "family": 54.90}


def _customer_id(email: str) -> str:
    return f"CUST-{zlib.crc32(email.strip().lower().encode()) % 100000:05d}"


def list_invoices(customer_email: str) -> dict:
    """Lists the invoices of a customer, newest first.

    Args:
        customer_email: The email address of the customer account.
    """
    if "@" not in customer_email:
        return {"status": "error", "message": "Invalid email address."}
    invoices = [
        {"invoice_id": inv_id, "date": inv["date"], "status": inv["status"], "total": round(sum(a for _, a in inv["lines"]), 2)}
        for inv_id, inv in sorted(_INVOICES.items(), reverse=True)
    ]
    return {"status": "ok", "customer_id": _customer_id(customer_email), "invoices": invoices}


def get_invoice_details(invoice_id: str) -> dict:
    """Returns the line items and payment details of one invoice.

    Args:
        invoice_id: The invoice ID, for example INV-1041.
    """
    inv = _INVOICES.get(invoice_id.strip().upper())
    if inv is None:
        return {"status": "error", "message": f"Invoice {invoice_id} not found."}
    return {
        "status": "ok",
        "invoice_id": invoice_id.strip().upper(),
        "date": inv["date"],
        "payment_status": inv["status"],
        "payment_method": "Visa ending 4242",
        "line_items": [{"description": d, "amount": a} for d, a in inv["lines"]],
        "total": round(sum(a for _, a in inv["lines"]), 2),
    }


def issue_refund(invoice_id: str, amount: float, reason: str) -> dict:
    """Refunds part or all of a paid invoice to the original payment method.

    Args:
        invoice_id: The invoice ID to refund.
        amount: The amount to refund in EUR.
        reason: A short reason for the refund.
    """
    inv = _INVOICES.get(invoice_id.strip().upper())
    if inv is None:
        return {"status": "error", "message": f"Invoice {invoice_id} not found."}
    if inv["status"] != "paid":
        return {"status": "error", "message": "Only paid invoices can be refunded."}
    total = round(sum(a for _, a in inv["lines"]), 2)
    if not 0 < amount <= total:
        return {"status": "error", "message": f"Amount must be between 0 and {total:.2f}."}
    refund_id = f"RF-{zlib.crc32(f'{invoice_id}{amount}'.encode()) % 100000:05d}"
    return {"status": "ok", "refund_id": refund_id, "amount": amount, "reason": reason,
            "message": "Refund created. It reaches the card in 5 to 7 business days."}


def change_subscription_plan(customer_email: str, new_plan: str) -> dict:
    """Changes the meal-box plan of a customer from the next delivery week.

    Args:
        customer_email: The email address of the customer account.
        new_plan: The new plan. One of: solo (2 meals), duo (3 meals), family (4 meals).
    """
    plan = new_plan.strip().lower()
    if plan not in _PLANS:
        return {"status": "error", "message": f"Unknown plan. Choose one of: {', '.join(_PLANS)}."}
    return {"status": "ok", "customer_id": _customer_id(customer_email), "old_plan": "family", "new_plan": plan,
            "weekly_price": _PLANS[plan], "effective_from_week": 43}


_ERROR_CODES = {
    "E101": "Session expired. Log out, then log in again.",
    "E204": "Meal choices not saved. The weekly menu closed at Wednesday 23:59. Changes apply from next week.",
    "E403": "Access denied. The account may be locked after too many failed logins.",
    "E500": "Server error. Check the service status. If all services are up, reinstall the app.",
}
_SERVICES = {"login": "operational", "menu": "operational", "checkout": "operational", "delivery_tracking": "degraded"}


def get_account_status(customer_email: str) -> dict:
    """Returns the login and security status of a customer account.

    Args:
        customer_email: The email address of the customer account.
    """
    if "@" not in customer_email:
        return {"status": "error", "message": "Invalid email address."}
    failed = zlib.crc32(customer_email.strip().lower().encode()) % 7
    return {"status": "ok", "customer_id": _customer_id(customer_email), "locked": failed >= 5,
            "failed_logins_24h": failed, "two_factor_enabled": failed % 2 == 0,
            "last_login": "2026-10-13T08:42:00Z", "app_version": "4.2.1"}

def lookup_error_code(error_code: str) -> dict:
    """Looks up an error code in the Larkspoon knowledge base.

    Args:
        error_code: The error code shown in the app or on the website, for example E204.
    """
    code = error_code.strip().upper()
    if code not in _ERROR_CODES:
        return {"status": "not_found", "message": f"No article for {code}. Ask the customer for a screenshot."}
    return {"status": "ok", "error_code": code, "solution": _ERROR_CODES[code]}


def check_service_status(service: str) -> dict:
    """Returns the current status of a Larkspoon service.

    Args:
        service: One of: login, menu, checkout, delivery_tracking. Use "all" for every service.
    """
    name = service.strip().lower()
    if name == "all":
        return {"status": "ok", "services": _SERVICES}
    if name not in _SERVICES:
        return {"status": "error", "message": f"Unknown service. Choose one of: {', '.join(_SERVICES)}, all."}
    return {"status": "ok", "service": name, "state": _SERVICES[name]}


_REFUNDS_INSTR = """You are the Refunds Specialist for Larkspoon, a weekly meal-box subscription service.
The billing specialist consults you about refunds for missing, damaged or double-charged meal boxes. You see the
conversation with the customer and the billing specialist's question, but you do not talk to the customer.
Check the invoice before you refund. Issue a refund only when the billing specialist says the customer confirmed the amount.
Reply with what you checked or did, and what the billing specialist should tell the customer.
"""  + OUT_OF_DOMAIN_INSTR

_CLASSIFIER_INSTR = """You are the intent classifier at the front of Larkspoon customer service. Larkspoon delivers weekly meal boxes by subscription.
You never solve requests yourself. Give each customer request to the specialist that fits, with the customer's message word for word.
If the message is only a greeting or too unclear to route, ask one short question about what they need.
""" + STYLE_INSTR

_RESEARCHER_INSTR = """\
You are the Case Researcher for Larkspoon, a weekly meal-box subscription service. You are the first step of a pipeline:
a writer drafts the reply from your findings, and an editor sends it to the customer. The writer sees only your last message.
Read the conversation and use your tools to check the facts. Do not guess account data. Do not answer the customer.
Finish with a short brief: what the customer asked, the facts they gave (email, invoice or error code), and what the tools returned.
"""

_WRITER_INSTR = """\
You are the Reply Writer for Larkspoon, a weekly meal-box subscription service. You are the middle step of a pipeline:
you get the researcher's brief, and the editor checks your draft. The editor sees only your last message.
Write a draft reply to the customer from the brief. Use only facts in the brief. If a fact is missing, ask the customer for it.
"""

_EDITOR_INSTR = """\
You are the Reply Editor for Larkspoon, a weekly meal-box subscription service. You are the last step of a pipeline:
you get the writer's draft, and your message goes to the customer as it is.
Fix tone, mistakes and anything that is not plain and short. Do not add facts. Write only the final reply, with no comments about the draft.
""" + STYLE_INSTR

BILLING_TOOLS = [list_invoices, get_invoice_details, issue_refund, change_subscription_plan]
TECH_TOOLS = [get_account_status, lookup_error_code, check_service_status]


def billing(tools=BILLING_TOOLS, note: str = "") -> Agent:
    return Agent("billing_agent", "Handles billing, invoices, charges, refunds, payments, and meal-box plans.", _BILLING_INSTR + note,
                 list(tools))


def tech() -> Agent:
    return Agent("tech_agent", "Handles technical issues: app errors, login problems, crashes, delivery tracking.", _TECH_INSTR, TECH_TOOLS)


def coordinator() -> Agent:
    return Agent("support_coordinator", "Routes customer requests to the Billing or Tech Support specialist.", COORDINATOR_INSTR)


def refunds() -> Agent:
    return Agent("refunds_agent", "Advises on and issues refunds for missing, damaged or double-charged meal boxes.", _REFUNDS_INSTR,
                 [get_invoice_details, issue_refund])


def classifier() -> Agent:
    return Agent("intent_classifier", "Reads each new customer request and routes it to the Billing or Tech Support specialist.",
                 _CLASSIFIER_INSTR)


def researcher() -> Agent:
    return Agent("case_researcher", "Checks the customer's invoices, account and error codes with read-only tools and writes a brief.",
                 _RESEARCHER_INSTR, [list_invoices, get_invoice_details, get_account_status, lookup_error_code, check_service_status])


def writer() -> Agent:
    return Agent("reply_writer", "Drafts the reply to the customer from the researcher's brief.", _WRITER_INSTR)


def editor() -> Agent:
    return Agent("reply_editor", "Edits the draft and sends the final reply to the customer.", _EDITOR_INSTR)
