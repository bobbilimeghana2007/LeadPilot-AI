"""Model 3 (TF-IDF + Cosine Similarity) template matcher, Smart Follow-up Assistant, and Marketing Content Generator."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Curated marketing & follow-up template library for TF-IDF similarity matching
CAMPAIGN_TEMPLATES: List[Dict[str, str]] = [
    {
        "id": "warm_reengagement",
        "title": "Warm Re-Engagement & Priority Offer",
        "keywords": "previous success contacted cellular high priority term deposit retention loyalty personalized call",
        "channel": "Phone Call + Personalized Email",
        "subject": "An exclusive follow-up tailored to your financial goals",
        "body": (
            "Hello, thank you for engaging with our previous campaign. Based on your prior interest, "
            "we have prepared a flexible term-deposit plan with transparent returns and dedicated advisor support. "
            "Would you be open to a brief 10-minute review this week?"
        ),
    },
    {
        "id": "wealth_growth",
        "title": "High-Balance Wealth & Fixed-Return Plan",
        "keywords": "management retired high balance savings wealth investment portfolio security stable return",
        "channel": "Advisor Email + Scheduled Consultation",
        "subject": "Put your idle savings to work with predictable returns",
        "body": (
            "With healthy cash reserves already in place, locking a portion into a structured savings or term-deposit "
            "tier can improve yield without sacrificing clarity. Let's review options tailored to your liquidity timeline."
        ),
    },
    {
        "id": "low_friction_starter",
        "title": "Low-Friction Starter & Financial Flexibility",
        "keywords": "housing loan personal loan blue-collar services low balance budget flexible starter",
        "channel": "SMS / WhatsApp + Short Email",
        "subject": "Flexible savings options built around your monthly commitments",
        "body": (
            "Managing existing housing or personal commitments takes priority. Our starter savings options require "
            "minimal upfront commitment and let you grow reserves at a comfortable pace—no pressure."
        ),
    },
    {
        "id": "digital_student_young",
        "title": "Digital-First Young Professional & Student Outreach",
        "keywords": "student single technician young cellular digital app fast onboarding goal savings",
        "channel": "Email + Social / Mobile Notification",
        "subject": "Smart automated savings designed for your next milestone",
        "body": (
            "Start building momentum with a digital-first account setup in under 5 minutes. Track your progress, "
            "automate small monthly contributions, and earn steady interest without branch visits."
        ),
    },
    {
        "id": "light_touch_nurture",
        "title": "Low-Frequency Educational Nurture (Anti-Fatigue)",
        "keywords": "high campaign contacts repeated calls unknown outcome low priority nurture educational",
        "channel": "Monthly Educational Newsletter",
        "subject": "3 practical ways to compare fixed-rate savings plans",
        "body": (
            "We respect your time and want to keep updates useful. Here is a quick, no-obligation guide comparing "
            "short-term vs. medium-term savings strategies whenever you are ready to explore."
        ),
    },
]

_VECTORIZER = TfidfVectorizer(stop_words="english")
_TEMPLATE_MATRIX = _VECTORIZER.fit_transform(
    [f"{t['title']} {t['keywords']} {t['body']}" for t in CAMPAIGN_TEMPLATES]
)


def recommend_templates_tfidf(query_text: str, top_k: int = 2) -> List[Dict[str, Any]]:
    """Rank marketing message templates using TF-IDF + cosine similarity."""
    cleaned = (query_text or "").strip()
    if not cleaned:
        cleaned = "general customer campaign outreach"

    query_vec = _VECTORIZER.transform([cleaned])
    scores = cosine_similarity(query_vec, _TEMPLATE_MATRIX).ravel()
    ranked_indices = np.argsort(scores)[::-1][:top_k]

    results: List[Dict[str, Any]] = []
    for idx in ranked_indices:
        tpl = CAMPAIGN_TEMPLATES[int(idx)]
        results.append(
            {
                "id": tpl["id"],
                "title": tpl["title"],
                "channel": tpl["channel"],
                "subject": tpl["subject"],
                "body": tpl["body"],
                "similarity_score": round(float(scores[int(idx)]), 4),
            }
        )
    return results


def generate_followup_recommendations(
    lead_data: Dict[str, Any],
    probability: float,
    priority: str,
    segment_info: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Generate actionable, transparent follow-up suggestions (never guarantees)."""
    suggestions: List[Dict[str, str]] = []

    campaign_count = int(lead_data.get("campaign", 1))
    pdays = int(lead_data.get("pdays", -1))
    previous = int(lead_data.get("previous", 0))
    poutcome = str(lead_data.get("poutcome", "unknown")).lower()
    contact = str(lead_data.get("contact", "unknown")).lower()
    housing = str(lead_data.get("housing", "no")).lower()
    balance = float(lead_data.get("balance", 0))

    if priority == "High":
        suggestions.append(
            {
                "title": "Prioritize Personalized 1-on-1 Follow-Up",
                "detail": (
                    f"Model estimates a {probability*100:.1f}% positive-response propensity (High Priority). "
                    "Assign to a senior advisor for a personalized call rather than generic bulk messaging."
                ),
                "badge": "Action",
            }
        )
    elif priority == "Medium":
        suggestions.append(
            {
                "title": "Schedule Targeted Value-Led Outreach",
                "detail": (
                    f"Model estimates a {probability*100:.1f}% positive-response propensity (Medium Priority). "
                    "Send a tailored benefit summary first, then follow up by phone if engaged."
                ),
                "badge": "Nurture",
            }
        )
    else:
        suggestions.append(
            {
                "title": "Use Low-Cost Automated Nurture",
                "detail": (
                    f"Model estimates a {probability*100:.1f}% positive-response propensity (Low Priority). "
                    "Avoid heavy manual call allocation; keep in educational email/digital nurture."
                ),
                "badge": "Efficiency",
            }
        )

    if pdays not in (-1, 999) or previous > 0:
        if poutcome == "success":
            suggestions.append(
                {
                    "title": "Leverage Positive Prior Campaign History",
                    "detail": "This lead responded positively in a previous campaign. Reference continuity and loyalty terms.",
                    "badge": "History",
                }
            )
        else:
            suggestions.append(
                {
                    "title": "Review Previous Interaction & Adjust Messaging",
                    "detail": (
                        f"Contacted {previous} time(s) in prior campaigns (outcome: {poutcome}). "
                        "Use a fresh angle instead of repeating the earlier script."
                    ),
                    "badge": "History",
                }
            )

    if campaign_count >= 4:
        suggestions.append(
            {
                "title": "Avoid Excessive Repeated Contact (Fatigue Risk)",
                "detail": (
                    f"Already contacted {campaign_count} times in this campaign. Pause outbound calls briefly "
                    "or switch to a light digital touchpoint to avoid diminishing returns."
                ),
                "badge": "Caution",
            }
        )

    if contact == "unknown":
        suggestions.append(
            {
                "title": "Enrich Contact Channel Details",
                "detail": "Primary contact channel is 'unknown'. Verify cellular or email preferences before scheduling outreach.",
                "badge": "Data",
            }
        )

    if housing == "yes" and balance < 500:
        suggestions.append(
            {
                "title": "Emphasize Low-Commitment Flexibility",
                "detail": "Active housing loan with modest balance suggests positioning low-minimum, flexible liquidity options.",
                "badge": "Positioning",
            }
        )

    # TF-IDF template matching (Model 3)
    seg_label = segment_info.get("label", "") if segment_info else ""
    query_tokens = (
        f"{priority} priority {lead_data.get('job', '')} {lead_data.get('marital', '')} "
        f"{contact} {poutcome} {seg_label} "
        f"{'high balance' if balance > 2000 else 'low balance'} "
        f"{'repeated calls' if campaign_count >= 4 else ''}"
    )
    matched_templates = recommend_templates_tfidf(query_tokens, top_k=2)

    return {
        "disclaimer": (
            "Suggestions are rule-based and TF-IDF similarity recommendations derived from model signals "
            "and historical Bank Marketing patterns — they are advisory aids, not guaranteed conversion outcomes."
        ),
        "suggestions": suggestions,
        "recommended_templates": matched_templates,
    }


def generate_marketing_content(
    purpose: str,
    target_audience: str,
    product_service: str,
    tone: str,
) -> Dict[str, Any]:
    """Generate structured marketing email, promo SMS, social caption, follow-up, and TF-IDF template match.

    Explicitly template/rule-based + local TF-IDF matching (no external generative AI API claimed).
    """
    purpose_clean = (purpose or "Lead Conversion").strip()
    audience_clean = (target_audience or "Prospective Customers").strip()
    product_clean = (product_service or "Term Deposit / Growth Plan").strip()
    tone_key = (tone or "professional").strip().lower()

    tone_openers = {
        "professional": "We would like to share a structured opportunity tailored to your goals.",
        "friendly": "Quick note — we thought you might appreciate a simple way to get more from your plan!",
        "urgent": "Limited-window priority terms are currently open for qualified prospects.",
        "consultative": "Before making any commitment, here is a clear breakdown designed around your needs.",
    }
    tone_ctas = {
        "professional": "Reply to schedule a brief 10-minute consultation at your convenience.",
        "friendly": "Hit reply or tap the link anytime if you'd like us to walk through it together!",
        "urgent": "Reserve your preferred slot this week before the current campaign window closes.",
        "consultative": "Let us know what questions matter most to you so we can tailor the numbers.",
    }

    opener = tone_openers.get(tone_key, tone_openers["professional"])
    cta = tone_ctas.get(tone_key, tone_ctas["professional"])

    email_subject = f"{product_clean}: Built for {audience_clean} ({purpose_clean})"
    email_body = (
        f"Dear {audience_clean} Prospect,\n\n"
        f"{opener}\n\n"
        f"With {product_clean}, our focus for your {purpose_clean.lower()} goal is straightforward: "
        f"clear terms, transparent value, and zero guesswork.\n\n"
        f"Key Highlights:\n"
        f"- Tailored specifically for {audience_clean}\n"
        f"- Aligned with your {purpose_clean.lower()} priorities\n"
        f"- Dedicated support from initial enquiry to onboarding\n\n"
        f"{cta}\n\n"
        f"Best regards,\nLeadPilot Growth Team"
    )

    promo_message = (
        f"[{purpose_clean}] {opener} Explore {product_clean} designed for {audience_clean}. {cta}"
    )

    social_caption = (
        f"Looking to elevate {purpose_clean.lower()}? Discover how {product_clean} empowers "
        f"{audience_clean} with clarity and confidence. {cta} #BusinessGrowth #SmartMarketing"
    )

    followup_message = (
        f"Hi there — following up briefly regarding {product_clean} for {audience_clean}. "
        f"{opener} If now isn't the right week, no worries at all; happy to reconnect whenever helpful."
    )

    tfidf_matches = recommend_templates_tfidf(
        f"{purpose_clean} {audience_clean} {product_clean} {tone_key}", top_k=2
    )

    return {
        "generation_mode": "Structured Template Engine + Local TF-IDF Cosine Similarity Matcher (No External LLM API)",
        "inputs": {
            "purpose": purpose_clean,
            "target_audience": audience_clean,
            "product_service": product_clean,
            "tone": tone_key,
        },
        "outputs": {
            "marketing_email": {"subject": email_subject, "body": email_body},
            "promotional_message": promo_message,
            "social_caption": social_caption,
            "followup_message": followup_message,
        },
        "tfidf_matches": tfidf_matches,
    }
