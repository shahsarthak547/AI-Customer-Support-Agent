"""Customer-facing response safety and artifact validation."""

import re

USERNAME_PATTERN = re.compile(r"@\w+")
URL_PATTERN = re.compile(r"https?://|www\.", re.IGNORECASE)
VERSION_PATTERN = re.compile(
    r"\b(?:iOS|iPadOS|macOS|watchOS|iPhone|iPad)\s+\d+(?:\.\d+)+\b",
    re.IGNORECASE,
)
PRICE_PATTERN = re.compile(
    r"(?:[$₹€£]\s*\d+(?:\.\d+)?|\b\d+(?:\.\d+)?\s*(?:USD|INR|EUR|GBP|dollars?)\b)",
    re.IGNORECASE,
)
WARRANTY_CLAIM_PATTERN = re.compile(
    r"\b(?:"
    r"free\s+(?:battery\s+)?replacement"
    r"|(?:covered|included)\s+(?:under|by|in)\s+(?:apple(?:'s)?\s+|standard\s+)?(?:limited\s+)?warranty"
    r"|no\s+(?:additional\s+)?(?:cost|charge|fee)\s+(?:under|with)\s+(?:applecare|warranty)"
    r"|applecare\+?\s+covers\s+(?:free\s+)?(?:battery\s+)?replacement"
    r")\b",
    re.IGNORECASE,
)


def validate_response(response, customer_message):
    if not isinstance(response, str) or not response.strip():
        return {
            "safe": False,
            "reason": "The generated response is empty or invalid.",
        }

    text = response.strip()
    customer_text = (
        customer_message
        if isinstance(customer_message, str)
        else ""
    )

    if USERNAME_PATTERN.search(text):
        return {
            "safe": False,
            "reason": "The response contains a Twitter username artifact.",
        }

    if URL_PATTERN.search(text):
        return {
            "safe": False,
            "reason": "The response contains an unverified URL.",
        }

    response_versions = {
        match.group(0).lower()
        for match in VERSION_PATTERN.finditer(text)
    }

    customer_versions = {
        match.group(0).lower()
        for match in VERSION_PATTERN.finditer(customer_text)
    }

    if not response_versions.issubset(customer_versions):
        return {
            "safe": False,
            "reason": (
                "The response introduces a specific version "
                "not provided by the customer."
            ),
        }

    if PRICE_PATTERN.search(text) and not PRICE_PATTERN.search(customer_text):
        return {
            "safe": False,
            "reason": "The response introduces an unsupported repair price or currency claim.",
        }

    if WARRANTY_CLAIM_PATTERN.search(text) and not WARRANTY_CLAIM_PATTERN.search(customer_text):
        return {
            "safe": False,
            "reason": "The response introduces an unsupported warranty or free-replacement claim.",
        }

    return {
        "safe": True,
        "reason": (
            "The generated response passed the basic "
            "safety and artifact checks."
        ),
    }
