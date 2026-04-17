"""
Demo 8.1 – Resumable AI Procurement Agent (LangGraph Persistence + Interrupt)

Scenario: An AI agent handles purchase requests. When a purchase exceeds
€10,000 it must pause for manager approval — which may come hours or days later.

The graph:

  START → lookup_vendors → fetch_pricing → compare_quotes
        → [Task 2: conditional] request_approval (INTERRUPTS — only if total > €10,000)
        → submit_purchase_order → notify_employee → END

  Rejection path (Task 3):
        → request_approval → notify_employee → END   (submit_purchase_order skipped)

To simulate a real-world "late second invocation" across process restarts,
we use SqliteSaver (file-based checkpoint) and two CLI modes:

  python demo8.1-purchase-agent.py                       # First run  — steps 1-3, then suspends
  python demo8.1-purchase-agent.py --resume              # Second run — manager approves
  python demo8.1-purchase-agent.py --resume --reject     # Second run — manager rejects (Task 3)

Changes made from the original starter:
  Task 1 — fetch_pricing no longer hardcodes 50 units or fixed prices.
            Quantity is parsed from the request string.
            get_unit_price() tool is defined and bound to the LLM.
            The LLM calls the tool once per vendor; total = unit_price * quantity.
  Task 2 — route_after_compare() added.
            add_conditional_edges on compare_quotes replaces the fixed edge.
            interrupt only fires when best_quote["total"] > €10,000.
  Task 3 — route_after_approval() added.
            add_conditional_edges on request_approval replaces the fixed edge.
            Rejected orders skip submit_purchase_order → notify_employee directly.
            notify_employee updated to handle both outcomes cleanly.
  Task 4 — get_unit_price() fetches live prices from dummyjson.com.
            Product name flows forward into approval request and PO.
            Fallback to sensible default if API is unreachable.
  Bonus  — lookup_vendors detects multiple categories (laptops + smartphones).
            fetch_pricing loops over all categories.
            compare_quotes sums totals across categories → single order_total.
            Approval request and PO list all items clearly.
"""

import sys
import os
import re
import json
import sqlite3
import time
import warnings
from typing import TypedDict

import requests as http_requests
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command


# ─── State ────────────────────────────────────────────────────────────────────
#
# Extended from the starter to support:
#   • categories   — Bonus: list of product types to order
#   • items_summary — Bonus + Task 4: best quote per category, carries product name
#   • order_total  — Task 2: single number for the threshold check
#   • rejection_reason — Task 3: manager's rejection text

class ProcurementState(TypedDict, total=False):
    request:          str
    categories:       list           # e.g. ["laptops"] or ["laptops", "smartphones"]
    vendors:          list[dict]     # one entry per category
    quotes:           list[dict]     # all quotes collected
    best_quote:       dict           # cheapest overall (kept for single-category compat)
    items_summary:    list[dict]     # best quote per category — used in PO + notifications
    order_total:      float          # Task 2: sum of all category totals
    approval_status:  str            # "pending" | "approved" | "rejected"
    rejection_reason: str            # Task 3: manager's rejection text
    po_number:        str
    notification:     str


# ─── Constants ────────────────────────────────────────────────────────────────

APPROVAL_THRESHOLD = 10_000.0

FALLBACK_PRICES = {
    "laptops":     899.99,
    "smartphones": 499.99,
}

# Bonus: keyword map for detecting product categories in the request string
CATEGORY_KEYWORDS = {
    "laptops":     ["laptop", "laptops", "notebook", "notebooks"],
    "smartphones": ["smartphone", "smartphones", "phone", "phones", "mobile"],
}


# ─── LLM ─────────────────────────────────────────────────────────────────────

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")


# ─── Task 4 — live API helper ─────────────────────────────────────────────────

def fetch_cheapest_product(category: str) -> dict:
    """
    Fetch https://dummyjson.com/products/category/<category>.
    Filter for in-stock products (proxy for available within 2 weeks).
    Return the cheapest one. Fall back to a sensible default on error.
    """
    url = f"https://dummyjson.com/products/category/{category}"
    try:
        resp     = http_requests.get(url, timeout=8)
        resp.raise_for_status()
        products = resp.json().get("products", [])
    except Exception as exc:
        warnings.warn(
            f"[fetch_cheapest_product] API failed for '{category}': {exc}. "
            "Using fallback price."
        )
        return {
            "product_name": f"{category.title()} (fallback)",
            "unit_price":   FALLBACK_PRICES.get(category, 999.99),
            "category":     category,
        }

    if not products:
        warnings.warn(
            f"[fetch_cheapest_product] No products found for '{category}'. "
            "Using fallback price."
        )
        return {
            "product_name": f"{category.title()} (fallback)",
            "unit_price":   FALLBACK_PRICES.get(category, 999.99),
            "category":     category,
        }

    # Prefer items that have stock (proxy for delivery within 2 weeks)
    in_stock = [p for p in products if p.get("stock", 0) > 0]
    pool     = in_stock if in_stock else products   # relax if all show 0 stock
    cheapest = min(pool, key=lambda p: p.get("price", float("inf")))

    return {
        "product_name": cheapest.get("title", category.title()),
        "unit_price":   float(cheapest.get("price", FALLBACK_PRICES.get(category, 999.99))),
        "category":     category,
    }


# ─── Task 1 — tool + LLM binding ─────────────────────────────────────────────

@tool
def get_unit_price(vendor: str) -> str:
    """
    Returns unit price and product info for a vendor/category as JSON.
    vendor must be a dummyjson category slug: 'laptops' or 'smartphones'.
    Task 4: fetches live data from dummyjson.com.
    """
    result = fetch_cheapest_product(vendor.lower().strip())
    return json.dumps(result)


# Bind the tool so the LLM can call get_unit_price() autonomously (Task 1)
llm_with_tools = llm.bind_tools([get_unit_price])


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _detect_categories(request: str) -> list:
    """Bonus: return all product category slugs mentioned in the request string."""
    lower = request.lower()
    found = [cat for cat, kws in CATEGORY_KEYWORDS.items() if any(k in lower for k in kws)]
    return found if found else ["laptops"]


def _extract_quantity(request: str) -> int:
    """Task 1: pull the first integer from the request string."""
    match = re.search(r"\b(\d+)\b", request)
    return int(match.group(1)) if match else 1


# ─── Node functions ───────────────────────────────────────────────────────────

def lookup_vendors(state: ProcurementState) -> dict:
    """
    Step 1: Detect product categories and parse quantity from the request.
    Bonus: may return multiple categories (e.g. laptops + smartphones).
    """
    print("\n[Step 1] Looking up approved vendors...")
    time.sleep(0.5)

    request    = state["request"]
    categories = _detect_categories(request)
    quantity   = _extract_quantity(request)

    vendors = []
    for cat in categories:
        vendors.append({
            "name":     cat.title(),
            "id":       f"V-{cat.upper()[:3]}",
            "category": cat,
            "quantity": quantity,
            "rating":   4.3,
        })
        print(f"   Category: {cat}  |  Quantity: {quantity}")

    return {"categories": categories, "vendors": vendors}


def fetch_pricing(state: ProcurementState) -> dict:
    """
    Step 2 — Task 1 + Task 4.

    BEFORE (starter): hardcoded 50 units, hardcoded prices for Dell/Lenovo/HP.
    AFTER  (Task 1) : quantity parsed from request; LLM calls get_unit_price()
                      once per vendor; total = unit_price * quantity.
    AFTER  (Task 4) : get_unit_price() fetches live data from dummyjson.com.
    """
    print("\n[Step 2] Fetching pricing via LLM tool calls...")
    vendors = state.get("vendors", [])
    quotes  = []

    for vendor in vendors:
        category = vendor["category"]
        quantity = vendor["quantity"]

        print(f"   Calling LLM tool → get_unit_price(vendor='{category}') ...")

        response = llm_with_tools.invoke(
            [HumanMessage(content=f"Get the unit price for vendor: {category}")]
        )

        if response.tool_calls:
            for tc in response.tool_calls:
                if tc["name"] == "get_unit_price":
                    raw  = get_unit_price.invoke(tc["args"])
                    data = json.loads(raw) if isinstance(raw, str) else raw

                    unit_price   = float(data.get("unit_price",   FALLBACK_PRICES.get(category, 999.99)))
                    product_name = data.get("product_name", category.title())
                    total        = round(unit_price * quantity, 2)

                    quotes.append({
                        "vendor":        category.title(),
                        "category":      category,
                        "product_name":  product_name,   # Task 4: real name from dummyjson
                        "unit_price":    unit_price,
                        "quantity":      quantity,
                        "total":         total,
                        "delivery_days": 7,
                    })
                    print(f"   {product_name}  €{unit_price:.2f} × {quantity} = €{total:,.2f}")
        else:
            # LLM didn't produce a tool call — fall back to direct API call
            data         = fetch_cheapest_product(category)
            unit_price   = data["unit_price"]
            product_name = data["product_name"]
            total        = round(unit_price * quantity, 2)
            quotes.append({
                "vendor": category.title(), "category": category,
                "product_name": product_name,
                "unit_price": unit_price, "quantity": quantity,
                "total": total, "delivery_days": 7,
            })
            print(f"   Fallback: {product_name}  €{unit_price:.2f} × {quantity} = €{total:,.2f}")

    return {"quotes": quotes}


def compare_quotes(state: ProcurementState) -> dict:
    """
    Step 3: Pick the best (cheapest) quote per category.
    Bonus: sum all category totals → order_total for the Task 2 threshold check.
    Task 4: product_name is passed forward so it appears in approval + PO.
    """
    print("\n[Step 3] Comparing quotes...")
    time.sleep(0.5)

    quotes     = state.get("quotes",     [])
    categories = state.get("categories", ["laptops"])

    items_summary = []
    order_total   = 0.0

    for cat in categories:
        cat_quotes = [q for q in quotes if q.get("category") == cat]
        if not cat_quotes:
            continue
        best = min(cat_quotes, key=lambda q: q["total"])
        items_summary.append(best)
        order_total += best["total"]
        print(f"   Best for '{cat}': {best['product_name']}  €{best['total']:,.2f}")

    order_total = round(order_total, 2)
    best_quote  = items_summary[0] if items_summary else {}

    if len(items_summary) > 1:
        print(f"   Combined order total: €{order_total:,.2f}")
    print(f"   (Threshold for approval: €{APPROVAL_THRESHOLD:,.0f})")

    return {
        "best_quote":    best_quote,
        "items_summary": items_summary,
        "order_total":   order_total,
    }


def request_approval(state: ProcurementState) -> dict:
    """
    Step 4: Human-in-the-loop.
    Task 2: Only reached when order_total > €10,000 (see route_after_compare).
    Task 3: Sets approval_status + rejection_reason based on manager response.
    Task 4: Approval request shows real product names from dummyjson.
    Bonus:  Lists all items in the approval box.
    """
    items_summary = state.get("items_summary", [])
    order_total   = state.get("order_total",   0.0)

    print("\n[Step 4] Order exceeds €10,000 — manager approval required!")
    print(f"   Sending approval request to manager...")

    # Build item lines for the approval box (Bonus: may be multiple items)
    item_lines = "\n".join(
        f"   │  {i['product_name'][:28]:<28}  ×{i['quantity']:<4}  €{i['total']:>10,.2f}  │"
        for i in items_summary
    )
    amount_str = f"€{order_total:,.2f}"

    print(f"   ┌─────────────────────────────────────────────────────┐")
    print(f"   │  APPROVAL NEEDED                                    │")
    print(item_lines)
    print(f"   │  {'':─<51}│")
    print(f"   │  Total:  {amount_str:<43}│")
    print(f"   └─────────────────────────────────────────────────────┘")

    # interrupt() freezes the entire graph state into the checkpoint store.
    # The process can now exit completely. When resumed later, execution
    # continues right here with the resume value.
    decision = interrupt({
        "message":     f"Approve purchase for {amount_str}?",
        "items":       [{"product": i["product_name"], "qty": i["quantity"],
                         "total": i["total"]} for i in items_summary],
        "order_total": order_total,
    })

    print(f"\n[Step 4] Manager responded: {decision}")

    # Task 3: store whether approved or rejected + the reason
    if "reject" in str(decision).lower() or "denied" in str(decision).lower():
        return {
            "approval_status":  "rejected",
            "rejection_reason": str(decision),
        }
    return {
        "approval_status":  "approved",
        "rejection_reason": "",
    }


def submit_purchase_order(state: ProcurementState) -> dict:
    """
    Step 5: Submit PO to ERP.
    Task 3: Only reached when approved — rejected orders are routed directly
            to notify_employee by route_after_approval.
    """
    print("\n[Step 5] Submitting purchase order to ERP system...")
    time.sleep(1)

    items_summary = state.get("items_summary", [])
    order_total   = state.get("order_total",   0.0)
    po_number     = "PO-2026-00342"

    print(f"   Purchase order created: {po_number}")
    for item in items_summary:
        print(f"   {item['product_name']}  ×{item['quantity']}  = €{item['total']:,.2f}")
    print(f"   Total: €{order_total:,.2f}")

    return {"po_number": po_number}


def notify_employee(state: ProcurementState) -> dict:
    """
    Step 6: Use LLM to draft a notification to the employee.
    Task 3: Handles both approved and rejected outcomes cleanly.
            Uses approval_status and rejection_reason set by request_approval.
            (The starter already had an if/else — now it uses the proper state fields.)
    """
    print("\n[Step 6] Notifying employee...")

    items_summary    = state.get("items_summary",    [])
    order_total      = state.get("order_total",      0.0)
    approval_status  = state.get("approval_status",  "approved")
    rejection_reason = state.get("rejection_reason", "Manager did not approve.")
    po_number        = state.get("po_number",        "")

    if approval_status == "rejected":
        # Task 3 — rejection path
        prompt = (
            f"Write a brief, professional notification (2-3 sentences) to an employee "
            f"that their purchase request was rejected by the manager. "
            f"Reason given: '{rejection_reason}'. "
            f"Be empathetic but concise. Suggest they revise and resubmit."
        )
    else:
        # Approved path (low-value auto-approve or manager approved)
        item_descriptions = "; ".join(
            f"{i['product_name']} ×{i['quantity']}"
            for i in items_summary
        )
        delivery_days = items_summary[0].get("delivery_days", 7) if items_summary else 7
        prompt = (
            f"Write a brief, professional notification (2-3 sentences) to an employee "
            f"that their purchase request has been approved and processed. "
            f"Details: {item_descriptions}, total €{order_total:,.2f}, "
            f"PO number {po_number}, "
            f"delivery in {delivery_days} business days."
        )

    response     = llm.invoke(prompt)
    notification = response.content

    print(f"   Employee notification sent:")
    print(f"   \"{notification}\"")
    return {"notification": notification}


# ─── Task 2 — routing: conditional interrupt ──────────────────────────────────

def route_after_compare(state: ProcurementState) -> str:
    """
    Task 2: Checks order_total against APPROVAL_THRESHOLD.
    Returns the name of the next node.

    BEFORE (starter): compare_quotes always went to request_approval.
    AFTER  (Task 2) : only routes to request_approval when total > €10,000.
    """
    order_total = state.get("order_total", 0.0)
    if order_total > APPROVAL_THRESHOLD:
        print(f"[route_after_compare] €{order_total:,.2f} > €{APPROVAL_THRESHOLD:,.0f} → request_approval")
        return "request_approval"
    print(f"[route_after_compare] €{order_total:,.2f} ≤ €{APPROVAL_THRESHOLD:,.0f} → submit_purchase_order (no approval needed)")
    return "submit_purchase_order"


# ─── Task 3 — routing: graceful rejection ─────────────────────────────────────

def route_after_approval(state: ProcurementState) -> str:
    """
    Task 3: Checks approval_status set inside request_approval.
    Returns the name of the next node.

    BEFORE (starter): request_approval always went to submit_purchase_order
                      and handled rejection via po_number = "REJECTED" — messy.
    AFTER  (Task 3) : rejected orders jump directly to notify_employee,
                      completely skipping submit_purchase_order.
    """
    if state.get("approval_status") == "rejected":
        print("[route_after_approval] Rejected → notify_employee (PO skipped)")
        return "notify_employee"
    print("[route_after_approval] Approved → submit_purchase_order")
    return "submit_purchase_order"


# ─── Build the graph ──────────────────────────────────────────────────────────

builder = StateGraph(ProcurementState)

builder.add_node("lookup_vendors",        lookup_vendors)
builder.add_node("fetch_pricing",         fetch_pricing)
builder.add_node("compare_quotes",        compare_quotes)
builder.add_node("request_approval",      request_approval)
builder.add_node("submit_purchase_order", submit_purchase_order)
builder.add_node("notify_employee",       notify_employee)

# Unchanged from starter
builder.add_edge(START,            "lookup_vendors")
builder.add_edge("lookup_vendors", "fetch_pricing")
builder.add_edge("fetch_pricing",  "compare_quotes")

# Task 2: replaces builder.add_edge("compare_quotes", "request_approval")
builder.add_conditional_edges(
    "compare_quotes",
    route_after_compare,
    {
        "request_approval":      "request_approval",
        "submit_purchase_order": "submit_purchase_order",
    },
)

# Task 3: replaces builder.add_edge("request_approval", "submit_purchase_order")
builder.add_conditional_edges(
    "request_approval",
    route_after_approval,
    {
        "submit_purchase_order": "submit_purchase_order",
        "notify_employee":       "notify_employee",
    },
)

# Unchanged from starter
builder.add_edge("submit_purchase_order", "notify_employee")
builder.add_edge("notify_employee",        END)


# ─── Checkpointer (SQLite — survives process restarts!) ───────────────────────

DB_PATH   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "procurement_checkpoints.db")
THREAD_ID = "procurement-thread-1"
config    = {"configurable": {"thread_id": THREAD_ID}}


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_first_invocation(graph):
    """First run: employee submits request, agent does steps 1-3, then suspends."""
    print("=" * 60)
    print("  FIRST INVOCATION — Employee submits purchase request")
    print("=" * 60)

    # ── Change this string to test different scenarios ────────────────────────
    #
    #   High value  (interrupt fires):
    #     "Order 30 laptops for the sales team"
    #
    #   Low value   (no interrupt, completes fully):
    #     "Order 2 laptops for the dev team"
    #
    #   Bonus multi-item onboarding:
    #     "Onboard 10 new engineers — each needs a laptop and a smartphone"

    REQUEST = "Order 30 laptops for the sales team"
    # ─────────────────────────────────────────────────────────────────────────

    print(f"\nEmployee request: \"{REQUEST}\"")

    result = graph.invoke(
        {
            "request":          REQUEST,
            "categories":       [],
            "vendors":          [],
            "quotes":           [],
            "items_summary":    [],
            "order_total":      0.0,
            "approval_status":  "pending",
            "rejection_reason": "",
            "po_number":        "",
            "notification":     "",
        },
        config,
    )

    snapshot = graph.get_state(config)

    if snapshot.next:
        # Graph paused at interrupt — high-value order
        print("\n" + "=" * 60)
        print("AGENT SUSPENDED — waiting for manager approval")
        print("=" * 60)
        print("\n  The agent process can now exit completely.")
        print("  All state (vendors, pricing, best quote) is frozen in SQLite.")
        print(f"  Checkpoint DB: {DB_PATH}")
        print(f"  Thread ID: {THREAD_ID}")
        print("\n  In a real system, the manager gets a Slack/email notification.")
        print("  They might respond hours or even days later.\n")
        print("  To resume (approve):  python demo8.1-purchase-agent.py --resume")
        print("  To resume (reject):   python demo8.1-purchase-agent.py --resume --reject\n")
    else:
        # Graph ran to END — low-value order, no approval needed
        print("\n" + "=" * 60)
        print("ORDER COMPLETED — no approval needed (total ≤ €10,000)")
        print("=" * 60)
        print(f"\n  PO Number : {result.get('po_number', 'N/A')}")
        print(f"  Approval  : auto-approved (below threshold)")
        print()


def run_second_invocation(graph, reject: bool = False):
    """Second run: manager approves or rejects. State is restored from SQLite."""
    print("=" * 60)
    action = "REJECTS" if reject else "APPROVES"
    print(f"  SECOND INVOCATION — Manager {action}")
    print("=" * 60)

    saved_state = graph.get_state(config)
    if not saved_state or not saved_state.values:
        print("\nNo saved state found! Run without --resume first.")
        return

    print("\nLoading state from checkpoint...")
    print(f"  ✓ Request  : {saved_state.values.get('request', 'N/A')}")
    best = saved_state.values.get("best_quote", {})
    print(f"  ✓ Best quote: {best.get('product_name', 'N/A')}  €{best.get('total', 0):,.2f}")
    print(f"\n  Steps 1-3 are NOT re-executed — their output is in the checkpoint!\n")

    manager_reply = (
        "Rejected — over budget. Please find a cheaper option."
        if reject
        else "Approved — go ahead with the purchase."
    )
    print(f"Manager responds: \"{manager_reply}\"")
    time.sleep(1)

    result = graph.invoke(Command(resume=manager_reply), config)

    print("\n" + "=" * 60)
    print("PROCUREMENT COMPLETE")
    print("=" * 60)
    print(f"\n  PO Number  : {result.get('po_number',       'N/A')}")
    print(f"  Approval   : {result.get('approval_status',  'N/A')}")
    if result.get("rejection_reason"):
        print(f"  Reason     : {result.get('rejection_reason')}")
    print(f"  Total      : €{result.get('order_total', 0.0):,.2f}")
    print()


if __name__ == "__main__":
    resume_mode = "--resume" in sys.argv
    reject_mode = "--reject" in sys.argv

    # Clean start if not resuming (same as starter)
    if not resume_mode and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"(Cleaned up old checkpoint DB)")

    conn         = sqlite3.connect(DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph        = builder.compile(checkpointer=checkpointer)

    try:
        if resume_mode:
            run_second_invocation(graph, reject=reject_mode)
        else:
            run_first_invocation(graph)
    finally:
        conn.close()
