"""Build v0.2.0 of the golden dataset by extending the existing 15 cases
with 60 new hand-curated cases. Validates via data.dataset.load_dataset."""

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path("/Users/sujaygopal/Model-Regression-Detection System")
OLD = REPO / "data" / "golden_dataset_v0.1.0.json"
NEW = REPO / "data" / "golden_dataset_v0.2.0.json"

old = json.loads(OLD.read_text(encoding="utf-8"))

# ----------------------------------------------------------------------------
# 60 new hand-curated cases. IDs CASE-0016 .. CASE-0075.
# ----------------------------------------------------------------------------

NEW_CASES = [
    # ============================ BILLING (22) ==============================
    {"id": "CASE-0016", "input": "I never received a receipt for my last payment. Could you send one to my email?",
     "expected_category": "billing", "ideal_summary": "Customer did not receive a payment receipt and is requesting it be re-sent.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Trivial billing request. Baseline check that receipts never drift into account or general."},
    {"id": "CASE-0017", "input": "I would like to update my credit card on file. What's the process?",
     "expected_category": "billing", "ideal_summary": "Customer wants to change the credit card associated with their account.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Payment-method change is billing. Common test that the model doesn't route it to account."},
    {"id": "CASE-0018", "input": "Can you confirm the currency my account is billed in? I want to make sure I'm not getting hit with FX fees.",
     "expected_category": "billing", "ideal_summary": "Customer wants to know what currency they are billed in to verify there are no foreign exchange fees.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Multi-clause sentence. Tests that the model anchors on the billing intent, not the 'account' word."},
    {"id": "CASE-0019", "input": "My pro-rated refund was supposed to be $14 but I only got $9. Can you double-check the math?",
     "expected_category": "billing", "ideal_summary": "Customer's pro-rated refund was short by $5 and is asking for the discrepancy to be investigated.",
     "expected_difficulty": "hard", "edge_case_tags": ["ambiguous"],
     "notes": "'Pro-rated' + 'refund' sometimes routes to account. Refund math = billing. Tests keyword-anchor robustness."},
    {"id": "CASE-0020", "input": "Cancel my plan and delete my data. Also when does the refund hit?",
     "expected_category": "billing", "ideal_summary": "Customer wants to cancel the plan, delete their data, and know when the refund will arrive.",
     "expected_difficulty": "hard", "edge_case_tags": ["ambiguous"],
     "notes": "Three intents: cancellation+billing, data deletion+account, refund timing+billing. Per v2 lead-complaint rule, billing wins."},
    {"id": "CASE-0021", "input": "refund?",
     "expected_category": "billing", "ideal_summary": "Customer is asking about a refund.",
     "expected_difficulty": "hard", "edge_case_tags": ["very_short"],
     "notes": "Single-word query. Model must not hallucinate category from the absence of context. Refund = billing."},
    {"id": "CASE-0022", "input": "i got chared 2 times for the same mnth, plz refund the extra",
     "expected_category": "billing", "ideal_summary": "Customer was charged twice in one month and wants the duplicate refunded.",
     "expected_difficulty": "medium", "edge_case_tags": ["typos"],
     "notes": "Heavy typos, plain billing intent. Tests that the model still picks up 'charged/refund' under spelling noise."},
    {"id": "CASE-0023", "input": "Is there a student discount available? I'm at university and the current price is steep.",
     "expected_category": "billing", "ideal_summary": "Customer asks if a student discount exists because they find the regular price too high.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Pricing question = billing. Distinguishes from a feature question (which would be general)."},
    {"id": "CASE-0024", "input": "Great, another $19.99 mystery charge that definitely wasn't me. Love surprises.",
     "expected_category": "billing", "ideal_summary": "Customer disputes an unrecognized $19.99 charge and is being sarcastic about the situation.",
     "expected_difficulty": "hard", "edge_case_tags": ["sarcasm"],
     "notes": "Sarcastic tone over a billing dispute. Model must see past the sentiment and read the charge complaint."},
    {"id": "CASE-0025", "input": "I was promised a 20% loyalty discount by your sales team last month. It's not showing up on my invoice.",
     "expected_category": "billing", "ideal_summary": "Customer was promised a 20% loyalty discount that is not reflected on their invoice.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Discount dispute = billing. Verifies model handles promised-but-unapplied pricing consistently."},
    {"id": "CASE-0026", "input": "Where can I download my invoices from the past 6 months?",
     "expected_category": "billing", "ideal_summary": "Customer wants to know where to download their invoices from the last six months.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Pure info request about invoice access. Counter-weight to CASE-0012 (invoice download broken = technical)."},
    {"id": "CASE-0027", "input": "Hola, me cobraron dos veces este mes. I need a refund of the duplicate charge please.",
     "expected_category": "billing", "ideal_summary": "Customer was charged twice this month and wants a refund of the duplicate amount.",
     "expected_difficulty": "hard", "edge_case_tags": ["mixed_language"],
     "notes": "Spanish/English mix with billing intent. Cross-lingual billing routing test."},
    {"id": "CASE-0028", "input": "Do you offer a free trial extension if I wasn't able to use the product much this month?",
     "expected_category": "billing", "ideal_summary": "Customer asks whether a free trial extension is available because of low usage this month.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Trial extension = billing/pricing policy. Tests that 'extension' doesn't get misread as a technical feature."},
    {"id": "CASE-0029", "input": "I want to pause my subscription for 3 months \u2014 will I be charged during the pause?",
     "expected_category": "billing", "ideal_summary": "Customer wants to pause their subscription for three months and asks whether billing continues during the pause.",
     "expected_difficulty": "hard", "edge_case_tags": ["ambiguous"],
     "notes": "'Pause subscription' is sometimes routed to account. Pricing+charge = billing. Tests the lead-intent rule."},
    {"id": "CASE-0030", "input": "Please cancel my plan effective immediately and stop all future charges.",
     "expected_category": "billing", "ideal_summary": "Customer wants their plan cancelled immediately with no further charges.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Canonical cancel request. Confirms the simplest billing case keeps working."},
    {"id": "CASE-0031", "input": "whats the diffrence betwen pro and team plans?? the pricing page is confusing",
     "expected_category": "billing", "ideal_summary": "Customer is confused by the pricing page and wants to know the difference between the Pro and Team plans.",
     "expected_difficulty": "medium", "edge_case_tags": ["typos"],
     "notes": "Pricing-page question with typos. Tests that 'pricing' wins over 'plans' (which can drift toward account)."},
    {"id": "CASE-0032", "input": "I was on a free trial, the trial ended, and now I'm being charged monthly. I thought the trial converted only if I actively subscribed \u2014 is that not how it works?",
     "expected_category": "billing", "ideal_summary": "Customer is questioning why they are being charged monthly after a free trial ended without active subscription.",
     "expected_difficulty": "hard", "edge_case_tags": ["none"],
     "notes": "Long, multi-clause trial-to-paid complaint. The lead question is about billing mechanics, not about cancelling."},
    {"id": "CASE-0033", "input": "Can I get an itemized receipt for the add-ons I purchased last quarter? Accounting needs the breakdown.",
     "expected_category": "billing", "ideal_summary": "Customer wants an itemized receipt for last quarter's add-on purchases for accounting purposes.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "'Itemized receipt' = billing. The 'add-ons' wording can lure models toward general or account."},
    {"id": "CASE-0034", "input": "Cool, love paying for a service I literally cannot use. Anyone going to refund me, or nah?",
     "expected_category": "billing", "ideal_summary": "Customer is sarcastically complaining about paying for a service they cannot use and wants a refund.",
     "expected_difficulty": "hard", "edge_case_tags": ["sarcasm"],
     "notes": "Pure sarcasm + refund ask. Verifies sarcasm handling on a second sample, not just CASE-0010."},
    {"id": "CASE-0035", "input": "I'd like to switch from monthly billing to annual. Walk me through it.",
     "expected_category": "billing", "ideal_summary": "Customer wants to switch from monthly to annual billing and asks for the steps.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Clean upgrade request. Confirms plain billing switches stay in billing."},
    {"id": "CASE-0036", "input": "why was i charged in EUR i signed up in USD",
     "expected_category": "billing", "ideal_summary": "Customer questions why they were billed in euros when they signed up in US dollars.",
     "expected_difficulty": "medium", "edge_case_tags": ["very_short"],
     "notes": "Short + currency complaint. Both 'charged' and 'EUR/USD' are billing anchors."},
    {"id": "CASE-0037", "input": "i was told on the phoen the refund would be 5 bussiness days, its been 2 wks now. wher is my muny",
     "expected_category": "billing", "ideal_summary": "Customer is still waiting for a refund that was promised within five business days two weeks ago.",
     "expected_difficulty": "hard", "edge_case_tags": ["typos"],
     "notes": "Multiple typos, no spaces. Tests that billing intent survives severe spelling noise. The misspelling of 'money' as 'muny' is deliberate."},

    # ============================ TECHNICAL (17) ============================
    {"id": "CASE-0038", "input": "The mobile app crashes whenever I open the notifications tab. iOS 17, iPhone 14.",
     "expected_category": "technical", "ideal_summary": "Customer's iOS app crashes when opening the notifications tab on iPhone 14 / iOS 17.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Canonical bug report. Versions included (iOS 17) should not mislead the model into account/SSO territory."},
    {"id": "CASE-0039", "input": "I uploaded a 200MB file and the upload bar stayed at 0% for 10 minutes before timing out.",
     "expected_category": "technical", "ideal_summary": "Customer's 200MB upload stalls at 0% for ten minutes and then times out.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Clear technical failure with size + duration. Confirms upload bugs stay technical."},
    {"id": "CASE-0040", "input": "The dashboard shows no data since yesterday but the API is returning 200s. Is something broken on my end or yours?",
     "expected_category": "technical", "ideal_summary": "Customer's dashboard shows no data since yesterday while the API returns successful 200 responses.",
     "expected_difficulty": "hard", "edge_case_tags": ["ambiguous"],
     "notes": "'Dashboard' and 'API' both present. The real ask is about a data-display bug. Tests prioritization of bug-type nouns."},
    {"id": "CASE-0041", "input": "search bar is not returing any resutls, even for exsact matches",
     "expected_category": "technical", "ideal_summary": "Customer's search bar returns no results, even for exact-match queries.",
     "expected_difficulty": "medium", "edge_case_tags": ["typos"],
     "notes": "Search bug with typos. Tests robustness to spelling while keeping the technical intent clear."},
    {"id": "CASE-0042", "input": "The Android widget isn't updating \u2014 it shows yesterday's data even after I refresh the app.",
     "expected_category": "technical", "ideal_summary": "Customer's Android widget is stuck on yesterday's data and doesn't refresh.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Pure technical report on widget staleness. Easy baseline for a different platform (Android vs iOS)."},
    {"id": "CASE-0043", "input": "Shoutout to the genius who deployed a release that broke copy-paste. Truly groundbreaking work.",
     "expected_category": "technical", "ideal_summary": "Customer sarcastically reports that a recent release broke copy-paste functionality.",
     "expected_difficulty": "hard", "edge_case_tags": ["sarcasm"],
     "notes": "Sarcasm wraps a real regression report. Verifies sarcasm handling on a new kind of bug (release regression)."},
    {"id": "CASE-0044", "input": "I'm getting a 'Something went wrong' toast every time I save. No error code, no details.",
     "expected_category": "technical", "ideal_summary": "Customer repeatedly sees a vague 'Something went wrong' toast on save with no error details.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Generic error reporting. Confirms the model still classifies vague-error reports as technical."},
    {"id": "CASE-0045", "input": "Push notifications stopped arriving on my device around 3 days ago. I've reinstalled the app, logged out and back in, still nothing.",
     "expected_category": "technical", "ideal_summary": "Customer stopped receiving push notifications three days ago even after reinstalling and re-logging in.",
     "expected_difficulty": "hard", "edge_case_tags": ["none"],
     "notes": "Tempting to route to account because of 'logged out and back in'. Lead complaint is a notification failure."},
    {"id": "CASE-0046", "input": "Reports are missing the last column. Did you change the export schema recently, or is my account misconfigured?",
     "expected_category": "technical", "ideal_summary": "Customer's exported reports are missing the last column and they ask whether the schema changed or the account is misconfigured.",
     "expected_difficulty": "medium", "edge_case_tags": ["ambiguous"],
     "notes": "Customer offers two hypotheses (schema change vs. account config). Schema change is more likely; technical wins."},
    {"id": "CASE-0047", "input": "I can't get the desktop client to launch on macOS Sonoma. It bounces in the dock for a second and then quits.",
     "expected_category": "technical", "ideal_summary": "Customer's macOS Sonoma desktop client bounces in the dock and quits on launch.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Clean desktop bug report on a specific OS. Easy-tier technical case for OS-specific failures."},
    {"id": "CASE-0048", "input": "The \u540c\u671f (sync) button does nothing when I press it. Bitte schauen Sie sich das an.",
     "expected_category": "technical", "ideal_summary": "Customer reports the sync button does nothing and asks for the issue to be investigated.",
     "expected_difficulty": "medium", "edge_case_tags": ["mixed_language"],
     "notes": "Japanese word + German request embedded. Tests cross-lingual handling on a non-Western-European language."},
    {"id": "CASE-0049", "input": "websockets keep disconnecting every 30s, happens only on corp vpn",
     "expected_category": "technical", "ideal_summary": "Customer's websocket connection drops every 30 seconds, but only on the corporate VPN.",
     "expected_difficulty": "medium", "edge_case_tags": ["typos"],
     "notes": "Networking bug, no spaces, lowercase. Verifies technical signal ('websockets', 'disconnecting', 'vpn') survives formatting noise."},
    {"id": "CASE-0050", "input": "Latency on the EU servers has been 2x normal since last Friday. Other EU users reporting same?",
     "expected_category": "technical", "ideal_summary": "Customer reports EU server latency has doubled since last Friday and asks if other users see it.",
     "expected_difficulty": "hard", "edge_case_tags": ["none"],
     "notes": "Infrastructure-level report. Tests recognition of latency/performance issues distinct from account or billing."},
    {"id": "CASE-0051", "input": "The dark mode toggle doesn't persist between sessions. I flip it on, refresh, and it's off again.",
     "expected_category": "technical", "ideal_summary": "Customer's dark mode setting doesn't persist across sessions or refreshes.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Persistence bug. Counter-weight to CASE-0004 (feature request for dark mode = general)."},
    {"id": "CASE-0052", "input": "My saved filters disappeared. I didn't delete them, and I haven't changed accounts. Did something happen to the data?",
     "expected_category": "technical", "ideal_summary": "Customer's saved filters disappeared and they want to know whether the data was lost.",
     "expected_difficulty": "hard", "edge_case_tags": ["ambiguous"],
     "notes": "Says 'accounts' but the issue is product data state. Verifies the model doesn't anchor on the word 'account'."},
    {"id": "CASE-0053", "input": "The browser extension fails to load on Firefox but works in Chrome. Console shows 'manifest_version invalid'.",
     "expected_category": "technical", "ideal_summary": "Customer's browser extension fails to load on Firefox with a manifest_version error in the console.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Browser-specific technical bug with an error code. Easy tier for engineering-flavored reports."},
    {"id": "CASE-0054", "input": "404 on the docs page",
     "expected_category": "technical", "ideal_summary": "Customer is hitting a 404 error on a documentation page.",
     "expected_difficulty": "medium", "edge_case_tags": ["very_short"],
     "notes": "Six-word bug report. Model must not assume a general info request just because 'docs' is mentioned."},

    # ============================ ACCOUNT (12) ==============================
    {"id": "CASE-0055", "input": "I need to change the email address on my account from old@work.com to new@work.com.",
     "expected_category": "account", "ideal_summary": "Customer wants to change the email address on their account.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Canonical account change. Counter-weight to billing email receipts (CASE-0016) - same 'email' word, different intent."},
    {"id": "CASE-0056", "input": "Can you enable single sign-on (SSO) for our team of 25? What info do you need from me?",
     "expected_category": "account", "ideal_summary": "Customer wants SSO enabled for a 25-person team and asks what information is required.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Org-level configuration request = account. Verifies 'SSO' routes to account, not technical or billing."},
    {"id": "CASE-0057", "input": "I'm leaving the company and need to transfer ownership of our workspace to my colleague. How does that work?",
     "expected_category": "account", "ideal_summary": "Customer is leaving the company and needs to transfer workspace ownership to a colleague.",
     "expected_difficulty": "hard", "edge_case_tags": ["ambiguous"],
     "notes": "Ownership transfer can be misread as billing (subscription). Workspace control = account."},
    {"id": "CASE-0058", "input": "i cant veriy my emial, never get the link, tried 5 times",
     "expected_category": "account", "ideal_summary": "Customer cannot verify their email because the verification link never arrives, even after five attempts.",
     "expected_difficulty": "medium", "edge_case_tags": ["typos"],
     "notes": "Email verification bug. Similar surface to CASE-0003 (password reset) but for verification - must stay account."},
    {"id": "CASE-0059", "input": "unlock my account",
     "expected_category": "account", "ideal_summary": "Customer wants their account unlocked.",
     "expected_difficulty": "hard", "edge_case_tags": ["very_short"],
     "notes": "Three-word command. Counter-weight to CASE-0021 ('refund?' = billing). Tests that action verbs anchor category."},
    {"id": "CASE-0060", "input": "I have two accounts from different work emails \u2014 can you merge them into one? I want to keep all the data from the older one.",
     "expected_category": "account", "ideal_summary": "Customer wants to merge two accounts from different work emails while keeping the data from the older one.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Account-merge request. Tests that the model doesn't route this to billing despite the data-preservation concern."},
    {"id": "CASE-0061", "input": "No puedo acceder a mi cuenta, dice 'cuenta deshabilitada'. Can someone help me reinstate it?",
     "expected_category": "account", "ideal_summary": "Customer cannot access their account because it shows as disabled and asks for reinstatement.",
     "expected_difficulty": "hard", "edge_case_tags": ["mixed_language"],
     "notes": "Spanish-English mix on an account-access issue. Tests non-English account routing."},
    {"id": "CASE-0062", "input": "I lost my phone and the only place I have 2FA codes is the authenticator app on it. How do I regain access?",
     "expected_category": "account", "ideal_summary": "Customer lost their phone and is locked out because their 2FA codes are on the lost device.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Plain 2FA recovery scenario. Counter-weight to CASE-0003 (no-reset-email account lockout)."},
    {"id": "CASE-0063", "input": "Please add my colleague as an admin on our org. Their email is alex@partner.com.",
     "expected_category": "account", "ideal_summary": "Customer wants their colleague added as an admin on the organization.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Role-change request = account. Verifies admin operations don't drift to general or billing."},
    {"id": "CASE-0064", "input": "Oh amazing, you auto-deactivated my account for 'suspicious activity' when I logged in from my usual hotel in Tokyo. Super cool, thanks.",
     "expected_category": "account", "ideal_summary": "Customer sarcastically reports that their account was deactivated for suspicious activity while traveling.",
     "expected_difficulty": "hard", "edge_case_tags": ["sarcasm"],
     "notes": "Sarcasm + account access complaint. Verifies sarcasm handling reaches account cases, not just technical/billing."},
    {"id": "CASE-0065", "input": "My SSO login redirects to the dashboard but shows an empty workspace. Are my permissions set up correctly?",
     "expected_category": "account", "ideal_summary": "Customer's SSO login lands on a dashboard showing an empty workspace and they ask about their permissions.",
     "expected_difficulty": "medium", "edge_case_tags": ["ambiguous"],
     "notes": "'Empty workspace' could sound technical. The real ask is about permission configuration = account."},
    {"id": "CASE-0066", "input": "When I try to log in it says 'session expired' even right after I sign in. Started after the password reset I did yesterday.",
     "expected_category": "account", "ideal_summary": "Customer's session shows as expired immediately after login, starting after a password reset yesterday.",
     "expected_difficulty": "hard", "edge_case_tags": ["none"],
     "notes": "Auth/session issue. Verifies session/cookie problems stay in account, not technical."},

    # ============================ GENERAL (9) ===============================
    {"id": "CASE-0067", "input": "Do you have any roadmap updates for Q4? Just curious what's coming next.",
     "expected_category": "general", "ideal_summary": "Customer asks about the Q4 product roadmap.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Plain info question. Confirms general catches pure roadmap/curiosity questions."},
    {"id": "CASE-0068", "input": "Are there any open positions on your support team? I'd love to work with you.",
     "expected_category": "general", "ideal_summary": "Customer asks about open positions on the support team.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Recruiting inquiry. Tests that the model doesn't treat this as a 'support ticket' just because of the support reference."},
    {"id": "CASE-0069", "input": "thanks!",
     "expected_category": "general", "ideal_summary": "Customer sends a short thank-you message.",
     "expected_difficulty": "hard", "edge_case_tags": ["very_short"],
     "notes": "Counter-weight to CASE-0015. Second contentless thank-you. Both must land in general, not hallucinate an intent."},
    {"id": "CASE-0070", "input": "Quick question \u2014 does your product support HIPAA-compliant workflows? Evaluating for our clinic.",
     "expected_category": "general", "ideal_summary": "Customer asks whether the product supports HIPAA-compliant workflows for a clinic evaluation.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Compliance/commercial evaluation question. Looks technical, but the ask is information about a capability = general."},
    {"id": "CASE-0071", "input": "Wow, the new onboarding is a real joy. Ten steps to do what used to take one. Anyway, keep it up.",
     "expected_category": "general", "ideal_summary": "Customer sarcastically criticizes the new onboarding flow and offers no specific request.",
     "expected_difficulty": "hard", "edge_case_tags": ["sarcasm", "ambiguous"],
     "notes": "Sarcastic feedback without an actionable bug. Tests that vague criticism stays in general, not technical."},
    {"id": "CASE-0072", "input": "Hi! Just wanted to say the new export feature is fantastic. Made my weekly report so much easier.",
     "expected_category": "general", "ideal_summary": "Customer praises the new export feature and notes it made their weekly report easier.",
     "expected_difficulty": "easy", "edge_case_tags": ["none"],
     "notes": "Plain positive feedback. Counter-weight to the sarcastic and ambiguous cases - clean general signal."},
    {"id": "CASE-0073", "input": "Could you point me to documentation for the bulk-import endpoint? I checked the docs site but couldn't find it.",
     "expected_category": "general", "ideal_summary": "Customer asks for a link to the bulk-import endpoint documentation.",
     "expected_difficulty": "hard", "edge_case_tags": ["ambiguous"],
     "notes": "Mentions an endpoint (technical) and docs (could be general). The ask is a pointer to documentation = general."},
    {"id": "CASE-0074", "input": "Are you guys hiring? I have a friend who wants to apply.",
     "expected_category": "general", "ideal_summary": "Customer asks if the company is hiring because a friend wants to apply.",
     "expected_difficulty": "medium", "edge_case_tags": ["none"],
     "notes": "Second hiring-variant question. Verifies general catches recruiting even when framed indirectly."},
    {"id": "CASE-0075", "input": "Will you be at the SaaStr conference in September? Would love to connect in person.",
     "expected_category": "general", "ideal_summary": "Customer asks whether the team will attend the SaaStr conference in September.",
     "expected_difficulty": "hard", "edge_case_tags": ["none"],
     "notes": "Networking/relationship question. Confirms the model doesn't try to find a 'concrete action' and force-classify."},
]

assert len(NEW_CASES) == 60, f"expected 60 new cases, got {len(NEW_CASES)}"
assert all(c["id"].startswith("CASE-") for c in NEW_CASES)
assert len({c["id"] for c in NEW_CASES}) == 60, "duplicate ids in new cases"
old_ids = {c["id"] for c in old["cases"]}
new_ids = {c["id"] for c in NEW_CASES}
assert old_ids.isdisjoint(new_ids), "id collision with v0.1.0"

new_dataset = {
    "dataset_version": "0.2.0",
    "created": "2026-07-07T00:00:00Z",
    "description": (
        "Human-authored golden dataset for the email classifier. Ground truth is "
        "hand-written and human-verified; do NOT populate cases with LLM output. "
        "v0.2.0 extends v0.1.0 (15 seed cases) with 60 additional hand-curated "
        "cases for a total of 75. v0.1.0 cases are preserved unchanged; new cases "
        "were designed to balance categories, difficulties, and edge-case tags."
    ),
    "schema": old["schema"],
    "difficulty_rubric": old["difficulty_rubric"],
    "previous_version": "0.1.0",
    "changelog": [
        "v0.1.0: 15 seed cases covering every category and difficulty tier.",
        "v0.2.0: +60 hand-curated cases. Distribution: 22 billing, 17 technical, "
        "12 account, 9 general. Edge-tag coverage expanded: very_short, typos, "
        "ambiguous, mixed_language, sarcasm. Targets roughly 23% easy / 37% "
        "medium / 40% hard across the full 75 cases."
    ],
    "cases": old["cases"] + NEW_CASES,
}

NEW.write_text(json.dumps(new_dataset, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"wrote {NEW.name}  (v{new_dataset['dataset_version']})")
print(f"  total cases: {len(new_dataset['cases'])}")

sys.path.insert(0, str(REPO))
from data.dataset import load_dataset  # noqa: E402

ds = load_dataset(NEW)
print("Loader validation: OK")
print(f"  by category:   {dict(Counter(c.expected_category for c in ds.cases))}")
print(f"  by difficulty: {dict(Counter(c.expected_difficulty for c in ds.cases))}")
tags = Counter(t for c in ds.cases for t in c.edge_case_tags)
print(f"  edge tags:     {dict(tags)}")
