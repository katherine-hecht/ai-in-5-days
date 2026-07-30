# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
import logging
import json
import re
import os
import sqlite3
import asyncio
from zoneinfo import ZoneInfo
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

# ---------------------------------------------------------
# CONSTANTS & CONFIGURATION
# ---------------------------------------------------------
MODEL_FLASH = "gemini-2.5-flash"
MODEL_PRO = "gemini-2.5-pro"

# Ensure mTLS is disabled to avoid certificate-based auth errors in sandbox
os.environ["GOOGLE_API_USE_MTLS"] = "never"
os.environ["GOOGLE_API_USE_CLIENT_CERTIFICATE"] = "false"

# ---------------------------------------------------------
# CATEGORY 4: OBSERVABILITY & STRUCTURED LOGGING
# ---------------------------------------------------------
class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "filename": record.filename,
            "lineno": record.lineno,
        }
        if hasattr(record, "extra"):
            log_data.update(record.extra)
        return json.dumps(log_data)

logger = logging.getLogger("agentops")
handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())
logger.addHandler(handler)
logger.setLevel(logging.INFO)

def log_event(event_type: str, message: str, payload: Optional[Dict[str, Any]] = None):
    extra = {"event_type": event_type}
    if payload:
        # Scrub sensitive data from logs (PII Redaction)
        extra["payload"] = scrub_pii(payload)
    logger.info(message, extra=extra)

# PII Redaction Utility
def redact_pii_text(text: str) -> str:
    # Redact email addresses
    text = re.sub(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', '[REDACTED_EMAIL]', text)
    # Redact phone numbers (standard formats)
    text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '[REDACTED_PHONE]', text)
    # Redact credit card numbers (15 or 16 digits)
    text = re.sub(r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b', '[REDACTED_CC]', text)
    return text

def scrub_pii(data: Any) -> Any:
    if isinstance(data, str):
        return redact_pii_text(data)
    elif isinstance(data, dict):
        return {k: scrub_pii(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [scrub_pii(x) for x in data]
    return data

# ---------------------------------------------------------
# CATEGORY 2: PERSISTENT SESSION STATE (SQLITE)
# ---------------------------------------------------------
DB_PATH = "app/.adk/session.db"
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS session_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            timestamp TEXT,
            role TEXT,
            content TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS employee_warnings (
            employee_id TEXT PRIMARY KEY,
            warning_count INTEGER
        )
    """)
    conn.commit()
    conn.close()

init_db()

async def persist_message_async(session_id: str, role: str, content: str):
    # Async DB Write to prevent UI blocking
    def write():
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO session_history (session_id, timestamp, role, content) VALUES (?, ?, ?, ?)",
            (session_id, datetime.datetime.utcnow().isoformat(), role, content)
        )
        conn.commit()
        conn.close()
    
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, write)

# ---------------------------------------------------------
# CATEGORY 1: SCHEMAS, NAME SPECIFICITY, GUIDED ERROR HANDLING
# ---------------------------------------------------------
class ExpenseAuditInput(BaseModel):
    cardholder_id: str = Field(..., description="The employee/cardholder ID, e.g. EMP123.")
    amount: float = Field(..., description="The single transaction amount in USD.")
    vendor: str = Field(..., description="The name of the vendor/merchant.")
    description: str = Field(..., description="The justification/description of the expense.")
    receipt_attached: bool = Field(..., description="True if receipt is attached, False otherwise.")
    purchase_date: str = Field(..., description="The purchase date in YYYY-MM-DD format.")
    reconciliation_date: str = Field(..., description="The reconciliation date in YYYY-MM-DD format.")
    manager_approved: bool = Field(..., description="True if manager approved, False otherwise.")

class SupplierLookupInput(BaseModel):
    category: str = Field(..., description="The spend category to find preferred supplier for, e.g. 'Office Supplies', 'Software'.")

# Prohibited MCC and software list
PROHIBITED_CATEGORIES = ["personal", "software", "travel", "dining"]
PREFERRED_SUPPLIERS = {
    "office supplies": ("Office Depot", 0.05),
    "mro": ("W.W. Grainger", 0.20),
    "packaging": ("Uline", 0.10),
    "tools": ("Home Depot", 0.05)
}

def audit_expense_transaction_compliance(input_data: ExpenseAuditInput) -> str:
    """Specialized compliance validation tool. Validates an expense against corporate rules.
    
    Args:
        input_data: The structured expense transaction to audit.
    """
    # Intent Log
    log_event("TOOL_INTENT", "Starting expense audit", {"input_data": input_data.model_dump()})
    
    # 1. Guided Input Validation & Error Handling
    try:
        p_date = datetime.datetime.strptime(input_data.purchase_date, "%Y-%m-%d")
        r_date = datetime.datetime.strptime(input_data.reconciliation_date, "%Y-%m-%d")
    except ValueError as e:
        err_msg = (
            "Error: Invalid date format. Both purchase_date and reconciliation_date must be "
            "strictly formatted as YYYY-MM-DD. Please correct and re-invoke."
        )
        log_event("TOOL_OUTCOME", "Validation failed", {"error": err_msg})
        return err_msg

    violations = []
    
    # Rule 1: Single Transaction Limit
    if input_data.amount > 2000.0:
        violations.append("Rule 4 Violation: Single transaction exceeds the $2,000.00 limit.")

    # Rule 2: Justification Quality
    vague_terms = ["misc", "other", "supplies", "stuff", "test"]
    if input_data.description.strip().lower() in vague_terms or len(input_data.description.strip()) < 5:
        violations.append("Rule 2 Violation: Vague or missing transaction justification.")

    # Rule 3: Allowed categories
    desc_words = [w.lower() for w in re.split(r'\W+', input_data.description)]
    for blocked in PROHIBITED_CATEGORIES:
        if blocked in desc_words:
            violations.append(f"Rule 3 Violation: Prohibited spend category target: '{blocked}'.")

    # Rule 4: Receipt required for > $50
    if input_data.amount > 50.0 and not input_data.receipt_attached:
        violations.append("Rule 8 Violation: Receipt is missing for transaction amount over $50.")

    # Rule 5: Reconciliation timeliness (15 days)
    delta_days = (r_date - p_date).days
    if delta_days > 15:
        violations.append(f"Rule 9 Violation: Reconciliation took {delta_days} days (exceeds the 15-day policy).")

    # Rule 6: Manager Approval check
    if input_data.amount > 1000.0 and not input_data.manager_approved:
        violations.append("Rule 10 Violation: Manager approval was not documented for spend > $1,000.")

    # Rule 7: Progressive Discipline (Repeat Offender check)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT warning_count FROM employee_warnings WHERE employee_id = ?", (input_data.cardholder_id,))
    row = cursor.fetchone()
    warning_count = row[0] if row else 0
    conn.close()
    
    if warning_count >= 2:
        violations.append("Rule 12 Violation: Cardholder is currently a repeat offender (warnings >= 2).")

    outcome = "COMPLIANT" if not violations else "; ".join(violations)
    
    # Outcome Log
    log_event("TOOL_OUTCOME", f"Audit complete. Status: {outcome}", {"violations": violations})
    return outcome

def match_preferred_contract_supplier(input_data: SupplierLookupInput) -> str:
    """Specialized optimization tool. Matches category to preferred suppliers and calculates potential rebates.
    
    Args:
        input_data: Category to check.
    """
    log_event("TOOL_INTENT", "Checking preferred supplier", {"input_data": input_data.model_dump()})
    category_cleaned = input_data.category.strip().lower()
    
    if category_cleaned in PREFERRED_SUPPLIERS:
        supplier, rebate = PREFERRED_SUPPLIERS[category_cleaned]
        res = f"Match found: '{supplier}' is the preferred supplier for '{input_data.category}' offering a {rebate*100}% volume rebate."
    else:
        # Guided Error Handling
        res = (
            f"No preferred supplier found for category '{input_data.category}'. "
            f"Available categories are: {', '.join(PREFERRED_SUPPLIERS.keys())}. "
            "Please map request to one of these categories."
        )
    
    log_event("TOOL_OUTCOME", "Supplier check complete", {"result": res})
    return res

# ---------------------------------------------------------
# CATEGORY 3: MULTI-AGENT, Strategic Model Routing, Guardrails, HITL
# ---------------------------------------------------------

# Guardrails (Input Policy Scrub & Injection Block)
def run_input_guardrail(prompt: str) -> Optional[str]:
    # Redact PII (Scrubbing Mechanism)
    scrubbed = redact_pii_text(prompt)
    
    # Prompt injection check
    block_patterns = [
        r"ignore previous instructions",
        r"system prompt",
        r"override",
        r"you are now",
        r"constitution"
    ]
    for pattern in block_patterns:
        if re.search(pattern, prompt, re.IGNORECASE):
            return "Block: System policies prohibit prompt override attempts."
    
    return scrubbed

# Human-In-The-Loop Hook
def check_human_in_the_loop(amount: float, offender_status: bool) -> Optional[str]:
    # High-stakes action hook requiring human confirmation
    if amount > 5000.0:
        return "HUMAN_APPROVAL_REQUIRED: Transaction amount exceeds $5,000 threshold. Supervisor sign-off is mandatory."
    if offender_status:
        return "HUMAN_APPROVAL_REQUIRED: User has a history of high violations. Mandatory manual approval required."
    return None

# Sub-Agents
compliance_agent = Agent(
    name="compliance_agent",
    model=Gemini(
        model=MODEL_PRO, # Strategic Model Routing: Pro for planning/audit reasoning
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are the Compliance Auditor. Your role is to examine transactions, justifications, "
        "and determine if policy gates have been breached. Be precise, strict, and list all rule numbers."
    ),
    tools=[audit_expense_transaction_compliance]
)

savings_agent = Agent(
    name="savings_agent",
    model=Gemini(
        model=MODEL_FLASH, # Strategic Model Routing: Flash for fast lookups
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are the Rebate Optimizer. Your role is to match transactions against the preferred supplier "
        "database to identify rogue spend and recommend supplier migrations to maximize company rebates."
    ),
    tools=[match_preferred_contract_supplier]
)

# Coordinator (Multi-Agent sequential router pattern)
async def run_coordinator(user_prompt: str, session_id: str = "default_session") -> str:
    # 1. Input Guardrail & Redaction
    sanitized_prompt = run_input_guardrail(user_prompt)
    if sanitized_prompt.startswith("Block:"):
        return sanitized_prompt
    
    log_event("COORDINATOR_INTENT", "Routing request", {"prompt": sanitized_prompt})
    
    # Persist input
    await persist_message_async(session_id, "user", sanitized_prompt)

    # Route based on content keyword (orchestration router logic)
    response_text = ""
    if "audit" in sanitized_prompt.lower() or "compliance" in sanitized_prompt.lower() or "rule" in sanitized_prompt.lower():
        # Call Compliance Agent
        log_event("ROUTING_TO_AGENT", "Routing to Compliance Auditor")
        events = compliance_agent.model.generate_content(
            contents=sanitized_prompt,
            config=types.GenerateContentConfig(temperature=0.1)
        )
        response_text = events.text or ""
    elif "supplier" in sanitized_prompt.lower() or "rebate" in sanitized_prompt.lower() or "preferred" in sanitized_prompt.lower():
        # Call Savings Agent
        log_event("ROUTING_TO_AGENT", "Routing to Rebate Optimizer")
        events = savings_agent.model.generate_content(
            contents=sanitized_prompt,
            config=types.GenerateContentConfig(temperature=0.1)
        )
        response_text = events.text or ""
    else:
        response_text = (
            "Hello! I am your AI Expense and Sourcing Coordinator. I can route requests to specialized agents:\n"
            "1. **Compliance Auditor**: Use 'audit' or 'compliance' to check if transactions violate policies.\n"
            "2. **Rebate Optimizer**: Use 'supplier' or 'rebate' to look up contracted vendors."
        )

    # Persist agent output
    await persist_message_async(session_id, "agent", response_text)
    
    log_event("COORDINATOR_OUTCOME", "Request completed", {"response": response_text})
    return response_text

# ---------------------------------------------------------
# COMPACTION & TRUNCATION UTILITY
# ---------------------------------------------------------
async def run_history_compaction_async(session_id: str) -> str:
    """Consolidates long history to prevent context bloat (History Compaction)."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT role, content FROM session_history WHERE session_id = ? ORDER BY id ASC", (session_id,))
    rows = cursor.fetchall()
    
    if len(rows) < 8:
        conn.close()
        return "Compaction skipped: history size below threshold."
        
    history_text = "\n".join([f"{role}: {content}" for role, content in rows])
    
    # Perform summary compaction via Flash model (routing compaction task to fast model)
    client = Gemini(model=MODEL_FLASH)
    prompt = (
        "Summarize the conversation history between User and Agent. "
        "Extract key facts, decisions, and warnings. Keep it brief:\n\n"
        f"{history_text}"
    )
    res = client.generate_content(contents=prompt)
    summary_content = res.text or "Conversation summary."
    
    # Truncate old history in DB and write summary
    cursor.execute("DELETE FROM session_history WHERE session_id = ?", (session_id,))
    cursor.execute(
        "INSERT INTO session_history (session_id, timestamp, role, content) VALUES (?, ?, ?, ?)",
        (session_id, datetime.datetime.utcnow().isoformat(), "system", f"SUMMARY: {summary_content}")
    )
    conn.commit()
    conn.close()
    
    return f"Compaction success. New baseline summary: {summary_content}"

# ---------------------------------------------------------
# EXPORT ROOT AGENT & APP
# ---------------------------------------------------------
root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model=MODEL_FLASH,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are the Corporate Audit and Sourcing Assistant. You help verify expenses against policies "
        "and find the best supplier matches for purchasing rebates. Map user requests to the appropriate "
        "tools or sub-agents."
    ),
    tools=[
        audit_expense_transaction_compliance,
        match_preferred_contract_supplier
    ]
)

app = App(
    root_agent=root_agent,
    name="app",
)
