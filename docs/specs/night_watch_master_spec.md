# **Night Watch — Master Technical Specification (v1.4 — Implementation Authorization)**

Status: FINAL IMPLEMENTATION CONTRACT — Authorized for direct step-by-step coding-agent execution.  
Authoritative Sources: Night\_Watch\_Problem\_Statement.pdf, Night\_Watch\_Rule\_Language.pdf, Night\_Watch\_Night\_0.json.  
Submission Lock: 10 December 2026, 10:00 PM BST (no commits or redeploys after this).  
Required Uptime Window: Continuously online and unchanged through at least 12 December 2026, 10:00 PM BST (48-hour evaluation window; recommended unchanged through 14 December 2026, 10:00 PM BST).

# **1\. Locked Architectural Decisions**

| Area | Locked Decision | Non-Negotiable Constraint |
| :---- | :---- | :---- |
| Stack & Runtime | Python 3.11+ · FastAPI · Uvicorn (asyncio) | Arbitrary-precision Python int prevents \>32-bit/53-bit overflow. |
| Frontend | NONE | Backend HTTPS API only (GET /health, HEAD /health, POST /decide). |
| State & Crash Recovery | Pure Single-Process In-Memory (--workers 1, single replica) | NO external DB, NO Redis, NO WAL. App Sleeping OFF. Verify hosting credits cover the full 48-hour evaluation window (keep backup config ready for Render/Fly.io if Railway credits are capped). |
| Sequencer / Concurrency | Single-Drainer Actor per Session with atomic SessionManager lock & in\_flight: PendingEntry \| None | Only 1 drainer per session\_id mutates state. Two-stage validation (Stateless before enqueue; State-Dependent inside drainer). |
| Transaction Integrity | Atomic TransitionPlan Commit (zero await during commit) | All balance, hold, freeze, history, index, and cache mutations commit atomically or not at all. |
| Rule Compiler | Dual-Provider Batched Structured Output (Primary: Gemini via google-genai; Fallback: OpenAI-compatible fast LLM via httpx such as Groq/Mistral/OpenRouter) | All model names loaded from env vars (smoke-tested before deploy; NEVER hardcode unverified model IDs). Absolute monotonic deadline: 6.0s on SESSION\_START, 4.5s on RULES\_UPDATE. Global Semaphore(8), cross-session in-flight dedup, semantic-only cache, all-or-nothing activation. Warm up HTTP clients on startup and /health. |
| Retention Policy | Retain processed, skipped\_seqs, ended\_seq, and status permanently in memory | NEVER evict ended sessions (guarantees late-duplicate replay and STALE\_SEQ enforcement). |
| Multi-Rule Aggregation | Isolated in app/evaluator.py:aggregate\_rule\_outcomes() | Marked \[ASSUMPTION\] (DECLINE \> HOLD \> APPROVE, evaluation-order matched\_rules, deduplicated reason\_codes dropping NONE when fraud reasons exist) for 1-line swap if organizers clarify. |

# **2\. Repository Layout & Capacity Bounds**

```
night-watch/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI routes: GET/HEAD /health (with LLM client warmup), POST /decide (manual raw body parsing, 1MB limit)
│   ├── models.py        # Stage 1 stateless validation, raw canonicalizer vs whitelisted field sanitizer, 15 event schemas
│   ├── session.py       # SessionManager (_manager_lock), Single-Drainer Actor, Stage 2 validation, gap timer
│   ├── ledger.py        # TransitionPlan builder, invariant verifier, atomic commit, 7-step pipeline
│   ├── facts.py         # Indexed history, EvalContext vs build_response_facts(), 36 event.* + 8 built-in + 49 features
│   ├── compiler.py      # Dual-provider batched compiler (Gemini primary + OpenAI-compatible fallback), recursive AST Pydantic schema, semantic cache, Semaphore(8)
│   └── evaluator.py     # Deterministic AST evaluator (10 ops, 3 combinators) + isolated aggregation
├── tests/
│   └── verify_all.py    # Full 11-group verification suite + Night 0 golden replay + adversarial compiler tests
├── Dockerfile
├── requirements.txt
├── railway.json
└── README.md            # Setup/run, tech stack, AI/tool disclosure, library credits
```

## **Memory & Input Bounds**

Max HTTP request body 1 MB; max rules per ruleset 50; max rule text 4000 chars; COMPILE\_CACHE LRU 5000 entries; max AST nesting depth 5; max AST nodes per rule 128; max list length in in/not\_in/contains\_any 200\. Estimated RAM for 100 nights x 500 events is \< 50 MB.

# **3\. Atomic Session Creation, Lifecycle & Termination (app/session.py)**

## **Atomic Creation**

SessionManager.\_manager\_lock \= asyncio.Lock()

* SESSION\_START restriction: SESSION\_START MUST have seq \== 1 (else 400 INVALID\_FIELD).  
* Under \_manager\_lock:  
  * If type \== "SESSION\_START" and session\_id not in \_sessions: atomically construct SessionState(session\_id), store in \_sessions\[session\_id\], and spawn exactly one drainer\_task. Simultaneous requests for the same session\_id can NEVER create two actors.  
  * If type \!= "SESSION\_START" and session\_id not in \_sessions: immediately return 400 {"error": "UNKNOWN\_SESSION"}.

## **Formal Session Lifecycle**

* UNINITIALIZED \-\> valid SESSION\_START (seq=1, compiled OK) \-\> ACTIVE  
* UNINITIALIZED \-\> valid SESSION\_START (seq=1, 422 compile fail) \-\> ACTIVE\_NO\_RULES (config & accounts exist; rules \= \[\]; every event reaching step 4 gets ruleset default)  
* ACTIVE \| ACTIVE\_NO\_RULES \-\> valid RULES\_UPDATE (compiled OK) \-\> ACTIVE (all-or-nothing replacement)  
* ACTIVE \| ACTIVE\_NO\_RULES \-\> valid RULES\_UPDATE (422 compile fail) \-\> unchanged state (keeps previous ruleset)  
* ACTIVE \| ACTIVE\_NO\_RULES \-\> valid SESSION\_END (seq \= N) \-\> ENDED

## **Termination Rules**

* On SESSION\_END (seq \= N): Commit 200 ACK, set status \= ENDED, ended\_seq \= N, resolve any unexpected pending futures (seq \> N) with 409 {"error": "STALE\_SEQ"}, cancel gap\_task, stop drainer\_task, and retain processed, skipped\_seqs, ended\_seq, and status permanently in memory.  
* After ENDED: seq in processed returns cached (status, body) if canonical matches (or 409 PAYLOAD\_MISMATCH); any other seq (skipped, \< N, or \> N) returns 409 STALE\_SEQ. Sessions can NEVER be restarted with the same session\_id.

# **4\. Raw Parsing, Two-Stage Validation, Idempotency Precedence & Single-Drainer**

## **Critical FastAPI Rule (app/main.py)**

* NEVER bind a Pydantic model directly to the POST /decide route handler (FastAPI would return HTTP 422 instead of 400 MALFORMED\_JSON / MISSING\_FIELD).  
* Always read raw bytes manually via raw\_body \= await request.body(), enforce len(raw\_body) \<= 1\_048\_576 (else 400 INVALID\_FIELD), parse via json.loads(), and verify isinstance(data, dict) (else 400 MALFORMED\_JSON).  
* Support both GET /health and HEAD /health returning HTTP 200 {"status": "ok"}. Warm up the primary and fallback LLM HTTP clients during FastAPI lifespan startup and lazily verify readiness on /health.

## **Canonical Payload vs Whitelisted Sanitized Event (Problem Statement §7.2)**

* Raw canonical key (for idempotency / 409 PAYLOAD\_MISMATCH): canonical \= json.dumps(raw\_data, sort\_keys=True, separators=(",", ":"), ensure\_ascii=False). Because JSON distinguishes "1", "true", and "1.0", this comparison is strictly type-safe.  
* Whitelisted sanitized event (for history, facts, and ledger): Stage 1 MUST construct a clean dict containing ONLY the schema-defined fields for that event type (and nested customer, counterparty, merchant, beneficiary, config, rules blocks), stripping all unlisted extra keys. This guarantees that unlisted extra fields injected by the grader (such as an extra "amount" field on a LOGIN event) NEVER pollute features like f.cust\_amt\_60m.

## **Exact Request Precedence (POST /decide)**

1. Raw Parse & Minimal Envelope: Enforce \<= 1 MB body; parse JSON (400 MALFORMED\_JSON); verify session\_id is non-empty str and seq is strict int \>= 1 (isinstance(x, int) and not isinstance(x, bool)) (400 MISSING\_FIELD / INVALID\_FIELD).  
2. Existing-Session Idempotency Check (BEFORE full schema validation):  
   If session\_id already exists in \_sessions, acquire session.state\_lock briefly:  
   * If seq in session.processed: canonical \== saved\_canonical \-\> return cached (status, body); else \-\> 409 PAYLOAD\_MISMATCH.  
   * If session.in\_flight is not None and session.in\_flight.seq \== seq: match \-\> release lock and return await asyncio.shield(in\_flight.shared\_future); else \-\> 409 PAYLOAD\_MISMATCH.  
   * If seq in session.pending: match \-\> release lock and return await asyncio.shield(pending\[seq\].shared\_future); else \-\> 409 PAYLOAD\_MISMATCH.  
3. Stage 1 — Stateless Validation (BEFORE enqueueing; never consumes seq or mutates state):  
   Validate type (400 UNKNOWN\_TYPE if not one of the 15 types), ts and received\_at (exact YYYY-MM-DDTHH:MM:SS+06:00 whole-second Bangladesh timestamp with valid calendar date/time), all type-specific required fields (absent or null on required field \-\> 400 MISSING\_FIELD, except counterparty.first\_seen where key is required and value may be null or valid YYYY-MM-DD, and optional memo), strict types (never accept bool where int is required; never accept float where int is required), enums, SESSION\_START seq \== 1, unique account\_ids in config.accounts, unique rule ids in rules, and size bounds (400 INVALID\_FIELD). Produce sanitized\_event stripping all unlisted keys.  
4. Session Lookup / Atomic Creation & Enqueue:  
   * Lookup or atomically create session (400 UNKNOWN\_SESSION if type \!= "SESSION\_START" and missing).  
   * Under session.state\_lock: re-check processed / in\_flight / pending (race guard); if status \== "ENDED" or seq in skipped\_seqs or seq \< next\_seq \-\> 409 STALE\_SEQ; else create PendingEntry(seq, sanitized\_event, canonical, loop.create\_future()), insert into pending\[seq\], wakeup.set(), release lock, and return await asyncio.shield(fut).

## **Single-Drainer Loop & Stage 2 State-Dependent Validation**

1. await session.wakeup.wait(); session.wakeup.clear()  
2. Under state\_lock: if status \== "ENDED" break; if next\_seq in pending, cancel gap\_task, increment gap\_gen \+= 1, pop entry \= pending.pop(next\_seq), set session.in\_flight \= entry. Else if pending non-empty and gap\_task is None, spawn gap\_timer(next\_seq, gap\_gen) and continue.  
   Gap Timer Behavior: sleep config.gap\_timeout\_ms / 1000.0; under state\_lock, if gap\_gen matches and next\_seq not in pending and status \!= "ENDED", add next\_seq to skipped\_seqs, increment next\_seq \+= 1, set gap\_task \= None, and wakeup.set() to drain contiguous buffered events.  
3. Stage 2 — State-Dependent Validation (inside Drainer, AFTER prior seqs have committed):  
   * Monotonic Timestamp: If session.last\_committed\_ts is not None and event\_ts \<= session.last\_committed\_ts \-\> reject 400 INVALID\_FIELD.  
   * Account Existence & Ownership (money events): If account\_id not in session.accounts \-\> 400 UNKNOWN\_ACCOUNT; if session.accounts\[account\_id\].customer\_id \!= customer\["id"\] \-\> 400 INVALID\_FIELD.  
   * INTERNAL Transfer Receiver: If counterparty.account\_id not in session.accounts \-\> 400 UNKNOWN\_ACCOUNT; if counterparty.account\_id \== account\_id \-\> 400 INVALID\_FIELD.  
   * On Stage 2 400 Failure: Under state\_lock, set session.in\_flight \= None, do NOT increment next\_seq, do NOT append to history or processed, resolve entry.shared\_future.set\_result((400, {"error": code})), and if pending is non-empty call wakeup.set() (re-arming gap\_timer for next\_seq so a corrected retry can arrive or time out).  
4. Compilation (Outside state\_lock, retaining in\_flight ownership):  
   If type in ("SESSION\_START", "RULES\_UPDATE"), run await compiler.compile\_ruleset(rules, deadline\_sec=6.0 if type \== "SESSION\_START" else 4.5). If compilation fails or times out, build a 422 TransitionPlan (never mutating active ruleset on RULES\_UPDATE; initializing config and accounts with rules=\[\] and status=ACTIVE\_NO\_RULES on SESSION\_START).  
5. Plan \-\> Verify \-\> Atomic Commit (TransitionPlan):  
   * Build immutable TransitionPlan without mutating session (fact evaluation \-\> rule evaluation \-\> balance/hold/freeze deltas \-\> response\_body).  
   * Verify invariants (balance\_after \>= 0, valid response schema).  
   * Under state\_lock (ZERO await calls): Apply all mutations in TransitionPlan, append sanitized\_event to session.history \+ secondary indexes (Universal History Lifecycle: every valid processed 200/422 event commits here; money events commit AFTER step 4 fact evaluation so "earlier" never accidentally includes the current event unless INC=True), update session.last\_committed\_ts \= event\_ts, store session.processed\[seq\] \= (canonical, status, body), set session.in\_flight \= None, increment session.next\_seq \+= 1, resolve entry.shared\_future.set\_result((status, body)).  
   * Unexpected Exception Guard: If any unhandled exception occurs before atomic commit, session remains unmutated; log full traceback, clear in\_flight, resolve shared\_future with (500, {"error": "INTERNAL\_ERROR"}).

# **5\. Complete Authoritative Schemas (app/models.py & app/compiler.py)**

## **15 Event Input Schemas**

Envelope on all: session\_id: str, seq: strict\_int \>= 1, type: str, ts: YYYY-MM-DDTHH:MM:SS+06:00, received\_at: YYYY-MM-DDTHH:MM:SS+06:00.

* SESSION\_START: config (night\_start, night\_end, hold\_capacity\_per\_hour \>= 0, gap\_timeout\_ms \>= 0, accounts: \[{account\_id, customer\_id, balance \>= 0}\] with unique account\_ids, rules: {version, default: {decision, reason}, rules: \[{id, priority, enabled, text}\]} with unique ids).  
* SESSION\_END: (no extra fields).  
* RULES\_UPDATE: rules.  
* ANALYST\_VERDICT: ref\_seq (strict\_int \>= 1), verdict (FRAUD \| LEGIT).  
* LOGIN: customer, device\_id, geo, success (strict bool).  
* SIM\_SWAP: customer.  
* DEVICE\_CHANGE: customer, old\_device\_id, new\_device\_id.  
* PASSWORD\_RESET: customer, device\_id, method.  
* BENEFICIARY\_ADD: customer, beneficiary: {account\_id, bank, name}.  
* SALARY\_CREDIT: customer, account\_id, amount (strict\_int \> 0), source.  
* REMITTANCE\_IN: customer, account\_id, amount (strict\_int \> 0), source\_country.  
* TRANSFER: customer, account\_id, amount (strict\_int \> 0), rail (NPSB \| BEFTN \| RTGS \| INTERNAL), device\_id, geo, counterparty: {account\_id, bank, name, first\_seen: YYYY-MM-DD \| None} (key required), memo: str \| None (optional).  
* MFS\_CASHOUT: customer, account\_id, amount (strict\_int \> 0), agent\_id, geo, memo: str \| None (optional; no device\_id).  
* CARD\_TXN: customer, account\_id, amount (strict\_int \> 0), card\_id, merchant: {id, category, country}, entry\_mode (ONLINE \| POS).  
* BILL\_PAY: customer, account\_id, amount (strict\_int \> 0), biller\_category.  
* customer block: id (str), segment (STUDENT \| SALARIED \| BUSINESS \| ELDERLY \| EXPAT\_FAMILY \| GENERAL), age\_band (18-25 \| 26-35 \| 36-45 \| 46-59 \| 60+), account\_age\_days (strict\_int \>= 0), last\_active\_days (strict\_int \>= 0), avg\_monthly\_out (strict\_int \>= 0), home\_geo (str).

## **Complete Recursive AST & Structured Output Contract**

```py
Operator = Literal["eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"]
Scalar = Union[str, int, bool, None]

class FactCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fact: str
    op: Operator
    value: Union[Scalar, list[Scalar]] = None

class AllCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    all: list["Condition"]

class AnyCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    any: list["Condition"]

class NotCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    not_: "Condition" = Field(alias="not")

Condition = Union[FactCondition, AllCondition, AnyCondition, NotCondition]

class RuleThen(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["APPROVE", "HOLD", "DECLINE"]
    reason: Literal[
        "ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "SOCIAL_ENGINEERING_SCAM",
        "CARD_TESTING", "DORMANT_REACTIVATION", "NONE"
    ]
    freeze: bool = False

class CompiledRuleItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idx: int
    when: Condition
    then: RuleThen
    stop: bool

class BatchCompiledRuleset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    compiled_rules: list[CompiledRuleItem]
```

## **Deterministic AST Validator Rules**

* Extra keys strictly forbidden (extra="forbid").  
* Max nesting depth \<= 5, total nodes \<= 128, list length \<= 200\.  
* Operator value types:  
  * is\_missing: ignores value (normalized to None).  
  * eq, neq: accept Scalar (str, strict\_int, bool, or None). Preserve exact JSON type — NEVER coerce "7000" to 7000 or 1 to True.  
  * gt, gte, lt, lte: require strict\_int (isinstance(v, int) and not isinstance(v, bool)).  
  * in, not\_in: require list\[Scalar\].  
  * contains\_any: require list\[str\].  
* Normalize then.freeze \= False if then.decision \!= "DECLINE".

## **Exact Response & Serialization Contract**

* Non-money 200: {"decision":"ACK","reason\_codes":\["NONE"\],"matched\_rules":\[\],"actions":\[\]} (omit balance\_after and facts).  
* Money-in / Step 2 / Step 3 200: {"decision":"APPROVE"\|"DECLINE","reason\_codes":\[...\],"matched\_rules":\[\],"actions":\[\],"balance\_after":,"explanation":} (omit facts).  
* Money-out Step 4+ 200: includes "facts": {}.  
  * CRITICAL SERIALIZATION RULE: NEVER strip None values from facts (do NOT use exclude\_none=True). Every referenced built-in fact or feature MUST appear in facts with JSON null when missing.  
  * Strictly exclude event.\* fields, facts read only by disabled rules, unreferenced built-ins/features, and unknown keywords (such as "unknown.").  
  * If enabled rules read zero built-in facts and zero features, send "facts": {}.  
* explanation: Required non-empty str on every money event, faithful to rules/facts (deterministic template permitted; not scored per Problem Statement §8.2).  
* Error (400/409/422): {"error":""}. Never invent 504\.

# **6\. Banking State Machines, 7-Step Pipeline & Evaluator (app/ledger.py, app/evaluator.py)**

## **Hold & Analyst Verdict State Machine**

* On final HOLD: reserve funds (sender balance \-= amount), increment holds\_per\_hour\[dhaka\_hour\] \+= 1, record HoldRecord(ref\_seq, status="OPEN", account\_id, amount, is\_internal, receiver\_account\_id).  
* On ANALYST\_VERDICT(ref\_seq, verdict):  
  1. Confirmed Fraud Payee Rule (independent of hold status): If verdict \== "FRAUD" and ref\_seq refers to a processed TRANSFER in this session, ALWAYS add its counterparty.account\_id to session.confirmed\_fraud\_payees — even if the original decision was APPROVE, DECLINE, or Step-5 APPROVE (HOLD\_CAPACITY\_EXCEEDED). Repeated verdicts change nothing more.  
  2. Money Effect Rule (ONLY if stored decision for ref\_seq was final HOLD and HoldRecord.status \== "OPEN"):  
     * FRAUD \-\> set status \= "RELEASED", return reserved amount to sender (sender.balance \+= amount).  
     * LEGIT \-\> set status \= "CAPTURED", and if is\_internal, credit receiver immediately (receiver.balance \+= amount, even if receiver is frozen).  
     * Capacity in holds\_per\_hour is NEVER refunded when a hold is resolved.  
  3. In all other cases (not HOLD, already resolved, skipped/never processed, future ref\_seq, non-money event), verdict has NO money effect and returns 200 ACK.

## **Freeze State Machine**

* Triggered ONLY when final decision is DECLINE and at least one matched DECLINE rule has freeze \== True.  
* Permanent for the rest of the night (cannot be undone).  
* Blocks all subsequent money-out events from account\_id at Step 2 with DECLINE \["ACCOUNT\_FROZEN"\].  
* NEVER blocks money-in (SALARY\_CREDIT, REMITTANCE\_IN) or incoming credits from approved/captured INTERNAL transfers.

## **7-Step Decision Pipeline (money events only)**

1. Money coming in (SALARY\_CREDIT, REMITTANCE\_IN): Credit amount to account\_id; respond APPROVE \["NONE"\], matched\_rules=\[\], actions=\[\], balance\_after=new\_balance. Skip steps 2–6.  
2. Frozen account: If account\_id is frozen \-\> DECLINE \["ACCOUNT\_FROZEN"\], matched\_rules=\[\], actions=\[\], balance\_after=current\_balance. Skip steps 3–6.  
3. Insufficient funds: If account.balance \< amount \-\> DECLINE \["INSUFFICIENT\_FUNDS"\], matched\_rules=\[\], actions=\[\], balance\_after=current\_balance. Skip steps 4–6.  
4. Rule engine: Compute all facts referenced by enabled=True rules (against history strictly BEFORE this event, plus current event for INC=True features). Evaluate enabled rules sorted by (priority ASC, id ASC Unicode code-point order). Stop evaluating further rules after the first matching rule with stop \== True. If no rule matches, use ruleset.default.  
5. Hold capacity: If aggregated decision is HOLD and holds\_per\_hour\[dhaka\_hour\] \>= config.hold\_capacity\_per\_hour \-\> decision becomes APPROVE, reason\_codes becomes \["HOLD\_CAPACITY\_EXCEEDED"\], matched\_rules stays unchanged. Does NOT consume hold capacity.  
6. Freeze action: If final decision is DECLINE and any matched DECLINE rule has freeze \== True \-\> actions \= \[{"type": "FREEZE", "account\_id": account\_id}\] and freeze account\_id. Otherwise actions \= \[\].  
7. Apply and store (Atomic TransitionPlan):  
   * APPROVE (including Step-5 overflow): debit sender (sender.balance \-= amount); if INTERNAL transfer, credit receiver (receiver.balance \+= amount) immediately.  
   * HOLD: reserve sender (sender.balance \-= amount), increment holds\_per\_hour\[dhaka\_hour\] \+= 1, create OPEN HoldRecord. Do NOT credit INTERNAL receiver yet.  
   * DECLINE: no balance change.  
   * Set balance\_after \= sender.balance (always the sender's available balance after this event).

## **Deterministic Evaluator (app/evaluator.py)**

* 10 operators: eq, neq, gt, gte, lt, lte, in, not\_in, contains\_any, is\_missing.  
* 3 combinators: all (empty \-\> True), any (empty \-\> False), not (negates child).  
* Strict typing: booleans are NOT ints (isinstance(x, int) and not isinstance(x, bool)).  
* Missing/null/type-mismatch rule: For EVERY operator except is\_missing, return False if the fact is missing/None or of a type incompatible with the operator or value — THIS INCLUDES neq and not\_in. A surrounding not flips that False to True.  
* Exact string comparison on eq/neq/in/not\_in: case-sensitive, no trimming.  
* contains\_any: fact must be str (else False); apply unicodedata.normalize("NFC", s).lower() to both fact and every needle; empty list \-\> False; empty string needle "" matches any present string.  
* In in / not\_in: an element of a different type never equals the fact (e.g., 1 \!= True). Empty list: in \-\> False, not\_in \-\> True.  
* Isolated Policy (aggregate\_rule\_outcomes) \[ASSUMPTION\]: Precedence DECLINE \> HOLD \> APPROVE; matched\_rules in (priority ASC, id ASC) order; deduplicate reason\_codes preserving first-seen order and drop "NONE" if any fraud reason is present (configurable via single constant DEDUPLICATE\_REASONS \= True).

# **7\. Complete Fact & Feature Registry (app/facts.py)**

## **36 Permitted event.\* Paths**

Absent or null \-\> None; empty string "" is present; unknown path \-\> None:  
event.type, event.amount, event.account\_id, event.customer.id, event.customer.segment, event.customer.age\_band, event.customer.account\_age\_days, event.customer.last\_active\_days, event.customer.avg\_monthly\_out, event.customer.home\_geo, event.geo, event.device\_id, event.rail, event.memo, event.counterparty.account\_id, event.counterparty.bank, event.counterparty.name, event.counterparty.first\_seen, event.agent\_id, event.card\_id, event.merchant.id, event.merchant.category, event.merchant.country, event.entry\_mode, event.biller\_category, event.source, event.source\_country, event.success, event.old\_device\_id, event.new\_device\_id, event.method, event.beneficiary.account\_id, event.beneficiary.bank, event.beneficiary.name, event.ref\_seq, event.verdict.

## **8 Built-in Facts (exact computation rules)**

* account.balance (int): sender's available balance just before this event. Money-out events only (None otherwise).  
* txn.hour (int): Dhaka clock hour (UTC+06:00, 0–23) of event.ts. Money-out events only.  
* txn.geo\_is\_home (bool): exact match event.geo \== customer.home\_geo. Money-out events that carry geo (TRANSFER, MFS\_CASHOUT); None on CARD\_TXN and BILL\_PAY.  
* txn.amount\_pct\_of\_monthly\_avg (int): PURE INTEGER FLOOR DIVISION (amount \* 100\) // max(1, avg\_monthly\_out) — NEVER use float division (protects \>53-bit ints). Money-out events only.  
* counterparty.is\_new (bool): counterparty.first\_seen is None. TRANSFER only (None on all other events).  
* counterparty.first\_seen\_days (int): Dhaka calendar-day difference (event\_ts\_dhaka.date() \- date.fromisoformat(counterparty.first\_seen)).days. None if first\_seen is None or non-TRANSFER.  
* counterparty.confirmed\_fraud (bool): counterparty.account\_id in session.confirmed\_fraud\_payees. TRANSFER only (None on all other events).  
* counterparty.mins\_since\_beneficiary\_add (int): (event\_ts\_epoch \- last\_ben\_add\_epoch) // 60 since this customer last executed BENEFICIARY\_ADD with beneficiary.account\_id \== counterparty.account\_id. None if never or non-TRANSFER.

## **39 Registry Entries \= 49 Concrete Feature Keywords**

(36 single \+ 4 failed\_logins \+ 5 out\_count \+ 4 out\_sum \= 49\)

### **Critical Implementation Rules for Features**

* Missing current-event group key \-\> return None (NOT 0). Past events missing the group key never count.  
* Present current-event group key with zero matching events \-\> return Default (0 or None as listed).  
* Window boundaries: inclusive on both ends \[t \- W \* 60, t\] using exact integer epoch seconds.  
* mins\_since\_\* calculation: (t \- prev\_t) // 60 (whole minutes floored).  
* Typed Distinct-Value Sets: For all 7 distinct-count features (f.agents\_90m, f.cp\_senders\_30m, f.dev\_people\_60m, f.devices\_60m, f.payers\_60m, f.senders\_15m, f.senders\_to\_cp\_60m), store (type(val), val) in the Python set so 1 and True never collapse into a single element.  
* Latest-field features (f.last\_memo, f.last\_out\_memo, f.last\_reset\_method, f.new\_device): inspect ONLY the single latest earlier qualifying event; if that event's field is null or absent, return None (do NOT fall back to older events).  
* MFS\_CASHOUT has no device\_id, so it can neither match as current event (key missing \-\> None) nor contribute as past event to f.dev\_big\_60m.  
* Universal history includes every processed valid non-duplicate event regardless of decision (APPROVE, HOLD, DECLINE).

| Keyword | Metric | Types | Filter | Key | Window | INC | Default |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| f.agents\_90m | distinct agent\_id | MFS\_CASHOUT | — | account\_id | 90m | True | 0 |
| f.bills\_20m | count | BILL\_PAY | — | account\_id | 20m | False | 0 |
| f.card\_30m | count | CARD\_TXN | — | card\_id | 30m | False | 0 |
| f.card\_cnt\_5m | count | CARD\_TXN | — | card\_id | 5m | False | 0 |
| f.card\_count\_10m | count | CARD\_TXN | — | card\_id | 10m | False | 0 |
| f.card\_max\_120m | max amount | CARD\_TXN | — | card\_id | 120m | True | None |
| f.card\_max\_30m | max amount | CARD\_TXN | — | card\_id | 30m | False | None |
| f.card\_txn\_15m | count | CARD\_TXN | — | card\_id | 15m | False | 0 |
| f.cash\_count\_60m | count | MFS\_CASHOUT | — | customer.id | 60m | False | 0 |
| f.cash\_max\_45m | max amount | MFS\_CASHOUT | — | account\_id | 45m | False | None |
| f.cashouts\_10m | count | MFS\_CASHOUT | — | account\_id | 10m | False | 0 |
| f.cp\_senders\_30m | distinct account\_id | TRANSFER | — | counterparty.account\_id | 30m | True | 0 |
| f.cust\_amt\_60m | sum amount (skip absent) | TRANSFER, LOGIN | — | customer.id | 60m | False | 0 |
| f.dev\_big\_60m | count | TRANSFER, MFS\_CASHOUT | amount \>= 10000 | device\_id | 60m | False | 0 |
| f.dev\_fail\_30m | count | LOGIN | success \== False | device\_id | 30m | False | 0 |
| f.dev\_people\_60m | distinct customer.id | LOGIN, TRANSFER | — | device\_id | 60m | False | 0 |
| f.devices\_60m | distinct device\_id | LOGIN | — | customer.id | 60m | False | 0 |
| f.failed\_25m | count | LOGIN | success \== False | customer.id | 25m | False | 0 |
| f.failed\_logins\_{20,30,45,60}m (4) | count | LOGIN | success \== False | customer.id | Nm | False | 0 |
| f.last\_memo | latest memo | TRANSFER | — | account\_id | all | False | None |
| f.last\_out\_memo | latest memo | TRANSFER, MFS\_CASHOUT | — | account\_id | all | False | None |
| f.last\_reset\_method | latest method | PASSWORD\_RESET | — | customer.id | all | False | None |
| f.mins\_since\_device\_change | floor mins since | DEVICE\_CHANGE | — | customer.id | all | False | None |
| f.mins\_since\_fail | floor mins since | LOGIN | success \== False | customer.id | all | False | None |
| f.mins\_since\_login | floor mins since | LOGIN | success \== True | customer.id | all | False | None |
| f.mins\_since\_out | floor mins since | TRANSFER, MFS\_CASHOUT, CARD\_TXN, BILL\_PAY | — | account\_id | all | False | None |
| f.mins\_since\_reset | floor mins since | PASSWORD\_RESET | — | customer.id | all | False | None |
| f.mins\_since\_sim\_swap | floor mins since | SIM\_SWAP | — | customer.id | all | False | None |
| f.new\_device | latest new\_device\_id | DEVICE\_CHANGE | — | customer.id | all | False | None |
| f.out\_cnt\_60m | count | TRANSFER, MFS\_CASHOUT, CARD\_TXN, BILL\_PAY | — | account\_id | 60m | False | 0 |
| f.out\_count\_{10,15,20,25,30}m (5) | count | TRANSFER, MFS\_CASHOUT, CARD\_TXN, BILL\_PAY | — | account\_id | Nm | False | 0 |
| f.out\_new\_sum\_90m | sum amount | TRANSFER | first\_seen is None | account\_id | 90m | False | 0 |
| f.out\_sum\_30m\_inc | sum amount | TRANSFER, MFS\_CASHOUT, CARD\_TXN, BILL\_PAY | — | account\_id | 30m | True | 0 |
| f.out\_sum\_{15,30,60,90}m (4) | sum amount | TRANSFER, MFS\_CASHOUT, CARD\_TXN, BILL\_PAY | — | account\_id | Nm | False | 0 |
| f.payers\_60m | distinct account\_id | TRANSFER | — | counterparty.account\_id | 60m | False | 0 |
| f.senders\_15m | distinct account\_id | TRANSFER | — | counterparty.account\_id | 15m | True | 0 |
| f.senders\_to\_cp\_60m | distinct account\_id | TRANSFER | — | counterparty.account\_id | 60m | True | 0 |
| f.small\_card\_10m | count | CARD\_TXN | amount \<= 100 | card\_id | 10m | False | 0 |
| f.tr\_max\_60m | max amount | TRANSFER | — | account\_id | 60m | False | None |

# **8\. Dual-Provider LLM Compiler Runtime Contract (app/compiler.py)**

## **Provider & Model Configuration (Environment-Driven, Never Hardcoded)**

* Primary Provider: Google Gemini via pinned google-genai SDK. Env vars: GEMINI\_API\_KEY, GEMINI\_MODEL (must be smoke-tested live before deployment; temperature=0.0, response\_mime\_type="application/json", response\_schema=BatchCompiledRuleset).  
* Secondary Fallback Provider: OpenAI-compatible fast JSON-mode endpoint via persistent httpx.AsyncClient (e.g., Groq, Mistral, or OpenRouter). Env vars: FALLBACK\_LLM\_BASE\_URL, FALLBACK\_LLM\_API\_KEY, FALLBACK\_LLM\_MODEL. If fallback env vars are unset, retry with GEMINI\_FALLBACK\_MODEL on Gemini.  
* Client Warmup: Pre-initialize SDK and httpx connection pools during FastAPI lifespan startup so the first /decide request pays zero DNS/TLS cold start.

## **Deadlines, Concurrency & Failover**

* Absolute Monotonic Deadline:  
  * SESSION\_START: 6.0s total (first pass \<= 3.5s, retry/fallback \<= 2.2s).  
  * RULES\_UPDATE: 4.5s total (first pass \<= 2.5s, retry/fallback \<= 1.8s).  
* Global Concurrency: LLM\_SEMAPHORE \= asyncio.Semaphore(8) across all sessions.  
* Cross-Session Deduplication: IN\_FLIGHT\_TEXT\_COMPILES maps sha256(f"v1.4:{rule\_text}") to an in-progress Future so identical rule texts arriving simultaneously across nights compile only once.  
* Chunking, Failover & All-or-Nothing Commit:  
  1. Skip enabled \== False rules completely.  
  2. Resolve cached texts from COMPILE\_CACHE (LRU 5000, key sha256(f"v1.4:{rule\_text}")).  
  3. Partition uncached enabled rules into chunks of \<= 10 and execute concurrently via asyncio.gather within the first-pass timeout.  
  4. Validate every returned AST with the deterministic AST validator (exact idx match, strict operator types, depth \<= 5, nodes \<= 128).  
  5. If any chunk fails (HTTP 429/5xx, timeout, JSON/schema error, or AST validation error) and remaining() \>= 0.3s: retry ONLY the failed rule indices on the Secondary Fallback Provider (or fallback Gemini model) within min(retry\_budget, remaining()).  
  6. All-or-nothing activation: Write validated semantic bodies {when, then, stop} to COMPILE\_CACHE only after passing AST validation. Activate the compiled ruleset ONLY if 100% of enabled rules pass; otherwise raise CompilationError \-\> 422 {"error": "COMPILATION\_FAILED"}.

## **System Prompt Requirements (embedded verbatim in app/compiler.py)**

* Embed all 36 event.\* paths, all 8 built-in facts, and all 49 concrete feature keywords WITH explicit include-current vs exclude-current flags (highlighting lookalike pairs: f.payers\_60m vs f.senders\_to\_cp\_60m, f.out\_sum\_30m vs f.out\_sum\_30m\_inc, f.card\_max\_30m vs f.card\_max\_120m, f.failed\_25m vs f.failed\_logins\_{20,30,45,60}m, f.out\_cnt\_60m vs f.out\_count\_{10,15,20,25,30}m).  
* Embed all Rule Language §1.7 desk conventions: exact digits, double-quoted open text with case/Bangla preserved, strict boundary phrases (gte/lte/gt/lt), neq vs not vs is\_missing, in/not\_in/contains\_any including empty-list/empty-group rules, exact outcome/freeze/stop phrasing.  
* Strict Type-Trap Instruction: If a rule says "the number 1" for a boolean fact, output integer 1 (do NOT coerce to true). If a rule says 'the string "7000"' for a numeric fact, output string "7000" (do NOT coerce to 7000).  
* Strict Unknown-Fact Instruction: If a rule references any metric, risk score, or time window NOT in the 49-feature table (e.g., "failed logins in the last 15 minutes"), NEVER map it to a nearby feature — output "unknown.\<snake\_case\_slug\>" so the evaluator treats it as missing.  
* Include 2 few-shot examples (Night 0 R-2 rules \+ 1 adversarial rule demonstrating unknown fact \+ strict type mismatch \+ empty list).

# **9\. Deployment, Verification & Submission Checklist**

## **Hosting & Uptime**

* Start command: uvicorn app.main:app \--host 0.0.0.0 \--port \${PORT:-8000} \--workers 1  
* Railway: numReplicas: 1, App Sleeping OFF. Verify trial/credit balance covers 48+ hours of continuous traffic; keep a backup Dockerfile deploy ready on Render or Fly.io before 10:00 PM BST if credits are limited.  
* Keep deployed service online and unchanged through at least 12 December 2026, 10:00 PM BST (recommended through 14 December 2026, 10:00 PM BST).

## **11-Group Verification Suite (tests/verify\_all.py)**

1. Night 0 exact field-by-field golden replay (Night\_Watch\_Night\_0.json), including out-of-order wave \[4, 3\], RULES\_UPDATE at seq 5, and exact facts/explanation/balance\_after on seq 6\.  
2. All 10 operators \+ 3 combinators \+ depth-5 nesting \+ Bangla Unicode NFC normalization in contains\_any \+ empty all/any/in/not\_in/contains\_any.  
3. Priority sorting, Unicode code-point tie-breaking on rule id, stop=True short-circuit, and multi-rule aggregation.  
4. Missing facts, null handling, neq/not\_in returning False on missing (and wrapping not flipping to True), strict typing (True \!= 1, "7000" \!= 7000), unknown keyword returning missing, and response facts preserving explicit JSON null values (never stripped).  
5. All 49 features: positive match, negative match, exact window boundary \[t \- W\*60, t\], INC=True vs INC=False lookalike pairs, missing group key \-\> None vs empty window \-\> 0, typed distinct sets ({1, True} count \== 2), f.last\_memo null-latest returning None, MFS\_CASHOUT excluded from f.dev\_big\_60m, and extra-field stripping (LOGIN with extra "amount": 99999 does NOT pollute f.cust\_amt\_60m).  
6. Universal history (DECLINED events still count in features) \+ \>53-bit integer precision on amount, balance, and txn.amount\_pct\_of\_monthly\_avg \+ Dhaka calendar day calculation on counterparty.first\_seen\_days.  
7. Hold, Freeze, Confirmed Fraud, Capacity overflow, and INTERNAL transfer state machines — including Step-5 HOLD-\>APPROVE immediately crediting frozen receiver and ANALYST\_VERDICT(FRAUD) marking confirmed\_fraud even on APPROVE/DECLINE/Step-5 transfers.  
8. Session lifecycle: GET/HEAD /health, manual 400 MALFORMED\_JSON/MISSING\_FIELD/INVALID\_FIELD/UNKNOWN\_TYPE/UNKNOWN\_SESSION/UNKNOWN\_ACCOUNT (never FastAPI 422), SESSION\_START seq\!=1, 422 compilation failure on start and update, ENDED \+ late duplicate replay \+ seq\>N STALE\_SEQ, Stage 2 400 not consuming seq.  
9. Concurrency & ordering: 30-request rush hour on single account with zero double-spend, seq 2 arriving while seq 1 compiles, in\_flight duplicate attach with asyncio.shield cancel safety, gap\_timeout\_ms expiry \-\> STALE\_SEQ, monotonic ts enforcement.  
10. Compiler runtime resilience: chunking \>10 rules, cross-session dedup, semantic cache hit, primary failure \-\> secondary fallback provider failover, absolute deadline \-\> 422 COMPILATION\_FAILED.  
11. Live Adversarial LLM Compiler Benchmark: run real LLM calls against 10 tricky hand-written rules (decoy unsupported window, "the number 1", 'the string "7000"', lookalike INC vs non-INC pairs, Bangla memo contains\_any, negated missing check, multi-nested grouping) and assert 100% exact AST match.

## **Submission Package (Before 10:00 PM BST)**

* Public HTTPS Base URL (verified live with GET /health, HEAD /health, and Night 0 replay).  
* GitHub repository (public or shared with organizer account) \+ exact deployed commit hash.  
* README.md (setup/run instructions, tech stack, AI models & coding tools disclosure, library credits — check Night\_Watch\_Participant\_Guidelines.pdf for any mandatory fields).  
* 2-minute tie-breaker explanation video.

# **10\. Step-by-Step Coding-Agent Build Playbook**

Hand this specification to your coding agent and execute strictly in these 7 sequential phases. Do NOT advance to the next phase until the phase gate passes.

## **Phase 1 — Project Scaffold, Models & Raw Validation (Target: 10 mins)**

* Prompt agent to create requirements.txt, Dockerfile, railway.json, app/**init**.py, and app/models.py.  
* Implement strict int checks (rejecting bool), exact \+06:00 timestamp parsing, all 15 event schemas, raw JSON canonicalizer, and whitelisted field sanitizer (stripping all unlisted keys).  
* Gate: Unit tests pass for all 400 error codes, bool-as-int rejection, and unlisted extra-field stripping.

## **Phase 2 — Fact & 49-Feature Engine (Target: 15 mins)**

* Prompt agent to build app/facts.py with indexed per-session history, all 36 event.\* paths, all 8 built-in facts (integer floor division, Dhaka calendar dates), and all 49 features (typed distinct sets, inclusive windows, INC flags, null-latest semantics).  
* Gate: Unit tests pass for all 49 features, lookalike INC pairs, missing key vs 0, and \>53-bit integer math.

## **Phase 3 — AST Evaluator & Banking Ledger (Target: 15 mins)**

* Prompt agent to build app/evaluator.py and app/ledger.py (7-step pipeline, TransitionPlan atomic commit, Hold/Freeze/ConfirmedFraud/INTERNAL transfer state machines, isolated aggregate\_rule\_outcomes).  
* Gate: Unit tests pass for all 10 operators, missing-fact semantics (neq/not\_in \-\> False), Step-5 capacity overflow on INTERNAL transfers, and ANALYST\_VERDICT on non-HOLD transfers.

## **Phase 4 — Single-Drainer Sequencer & FastAPI Entrypoint (Target: 15 mins)**

* Prompt agent to build app/session.py and app/main.py (SessionManager.\_manager\_lock, single-drainer actor, gap\_timer with gap\_gen, two-stage validation, raw request.body() parsing, GET/HEAD /health with warmup).  
* Gate: Mock-compiler tests pass Night 0 replay, 30-request rush hour concurrency, out-of-order \+ gap expiry \+ STALE\_SEQ, duplicate/PAYLOAD\_MISMATCH, and Stage 2 400 retry.

## **Phase 5 — Dual-Provider LLM Rule Compiler (Target: 20 mins)**

* Smoke-test your live GEMINI\_API\_KEY \+ GEMINI\_MODEL (and fallback provider key) in terminal FIRST.  
* Prompt agent to build app/compiler.py with the full verbatim 36 event.\* / 8 built-in / 49 feature system prompt, §1.7 rules, recursive Pydantic AST \+ deterministic validator, Semaphore(8), cross-session dedup, semantic cache, 6.0s/4.5s deadlines, and automatic failover to the fallback provider.  
* Gate: Live LLM compiles Night 0 (R-1 and R-2) with 100% exact AST match and passes all 10 adversarial compiler tests in Group 11\.

## **Phase 6 — Full 11-Group Verification Suite (Target: 10 mins)**

* Prompt agent to finalize tests/verify\_all.py covering Groups 1–11 and README.md.  
* Gate: 100% pass rate on pytest / verify\_all.py with zero warnings or skipped tests.

## **Phase 7 — Deploy & Live End-to-End Smoke Test (Target: 15 mins)**

* Deploy to Railway (--workers 1, numReplicas: 1, App Sleeping OFF, env vars set).  
* Run Night\_Watch\_Night\_0.json and a 30-request concurrent burst against the live public HTTPS URL; verify GET /health and HEAD /health return 200 {"status": "ok"}.  
* Record 2-minute explanation video, verify commit hash, and submit before 10:00 PM BST.

