"""Frozen domain contracts and clinical safety constants for PoshanScan.

Must remain 100% synchronized with PROJECT_SPEC.md Section 1 and Section 4.
"""

from enum import Enum


class HbTier(str, Enum):
    """Frozen anemia pallor risk tiers (POST /api/v1/sync/batch)."""

    NORMAL = "NORMAL"
    MILD = "MILD"
    MODERATE = "MODERATE"
    SEVERE = "SEVERE"


class OverallRiskTier(str, Enum):
    """Frozen malnutrition risk tiers (POST /api/v1/sync/batch)."""

    NORMAL = "NORMAL"
    MAM = "MAM"
    SEVERE_SAM = "SEVERE_SAM"


class LanguageCode(str, Enum):
    """Frozen supported localization codes."""

    EN = "en"
    HI = "hi"
    OR = "or"


CLINICAL_SAFETY_DISCLAIMERS: dict[str, str] = {
    LanguageCode.EN.value: "First-Level Screening / Triage Risk (Not a Confirmatory Diagnosis)",
    LanguageCode.HI.value: "प्रथम-स्तरीय स्क्रीनिंग / ट्राइएज जोखिम (पुष्टिकारक निदान नहीं)",
    LanguageCode.OR.value: "ପ୍ରଥମ-ସ୍ତରୀୟ ସ୍କ୍ରିନିଂ / ଟ୍ରାଇଏଜ୍ ବିପଦ (ନିଶ୍ଚିତ ରୋଗ ନିର୍ଣ୍ଣୟ ନୁହେଁ)",
}
