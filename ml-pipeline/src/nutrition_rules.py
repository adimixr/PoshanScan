"""Trilingual (en, hi, or) UI locale bundles and offline nutrition rule engine.

Generates and validates en.json, hi.json (Devanagari), and or.json (Odia script),
enforces the mandatory clinical safety disclaimer in every recommendation and TTS
readout, and builds age-appropriate local Anganwadi diet guidance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from contracts import (
    CLINICAL_SAFETY_DISCLAIMERS,
    HbTier,
    LanguageCode,
    OverallRiskTier,
)

LOCALE_BUNDLES: dict[str, dict] = {
    "en": {
        "schema_version": "1.0.0",
        "language_code": "en",
        "language_name": "English",
        "clinical_safety_disclaimer": CLINICAL_SAFETY_DISCLAIMERS["en"],
        "ui": {
            "app_title": "PoshanScan",
            "subtitle": "Offline Child Nutrition & Anemia Screening",
            "new_screening": "New Child Screening",
            "child_list": "Registered Children",
            "sync_now": "Sync Pending Records",
            "offline_mode": "Offline Mode Ready",
            "pending_sync_count": "Pending Sync",
            "synced_label": "Synced",
            "child_ref_label": "Child ID / Local Reference",
            "age_months_label": "Age (months, 0-60)",
            "sex_label": "Sex",
            "sex_male": "Boy (M)",
            "sex_female": "Girl (F)",
            "weight_kg_label": "Weight (kg)",
            "height_cm_label": "Length / Height (cm)",
            "muac_cm_label": "MUAC (cm)",
            "edema_label": "Bilateral Pitting Edema",
            "capture_card_title": "Capture Calibration Card + ROI",
            "capture_instructions": "Align all 4 corner markers and place target area inside center box under even indirect light.",
            "quality_rejected": "Photo rejected due to glare, blur, or missing card markers. Please retake.",
            "retake_photo": "Retake Photo",
            "run_screening": "Analyze Offline",
            "results_title": "Screening & Triage Summary",
            "malnutrition_tier_label": "Malnutrition Risk Tier",
            "anemia_tier_label": "Anemia Pallor Tier",
            "diet_plan_title": "Local Nutrition & Care Plan",
            "referral_banner": "Urgent PHC / NRC Referral Recommended",
            "read_aloud_tts": "Read Aloud (Offline Audio)",
            "stop_tts": "Stop Audio",
            "save_offline": "Save Offline Record",
            "tts_unavailable": "Offline voice pack for this language is unavailable on this device."
        },
        "risk_tiers": {
            "overall": {
                "NORMAL": "Normal Growth (Low Risk)",
                "MAM": "Moderate Acute Malnutrition (MAM)",
                "SEVERE_SAM": "Severe Acute Malnutrition (SEVERE SAM)"
            },
            "hb": {
                "NORMAL": "Normal Pallor Screen",
                "MILD": "Mild Anemia Risk",
                "MODERATE": "Moderate Anemia Risk",
                "SEVERE": "Severe Anemia Risk"
            }
        },
        "diet_rules": {
            "under_6_months": [
                "Exclusive breastfeeding on demand (day and night); avoid water, honey, or pre-lacteal feeds.",
                "Ensure mother receives iron-folic acid (IFA) and nutritious meals at the Anganwadi."
            ],
            "malnutrition": {
                "NORMAL": [
                    "Continue age-appropriate home meals 3-4 times daily with local grains, pulses, and seasonal vegetables.",
                    "Track weight and height monthly at the Anganwadi growth monitoring session."
                ],
                "MAM": [
                    "Provide energy-dense Take-Home Ration (THR) / Chhatua enriched with 1-2 teaspoons of oil or ghee daily.",
                    "Add 2 extra nutrient-rich snacks daily: sprouted moong/chana mash, boiled egg or milk, and seasonal fruit.",
                    "Re-weigh every 15 days at the Anganwadi Centre."
                ],
                "SEVERE_SAM": [
                    "Refer immediately to the nearest PHC / Nutrition Rehabilitation Centre (NRC) for clinical evaluation and therapeutic feeding.",
                    "Do not delay medical review if bilateral pitting edema, poor appetite, fever, or lethargy is present."
                ]
            },
            "anemia": {
                "NORMAL": [
                    "Include iron-rich local greens (moringa/drumstick leaves, spinach) with vitamin C (lemon/amla) weekly."
                ],
                "MILD": [
                    "Serve ragi (mandia) porridge or khichdi paired with finely chopped moringa/spinach leaves and a few drops of lemon.",
                    "Use small amounts of jaggery (gur) and roasted groundnut/sesame instead of refined sugar."
                ],
                "MODERATE": [
                    "Daily iron-rich foods: ragi/mandia, drumstick leaves, sprouted pulses, jaggery, plus boiled egg/animal protein if culturally accepted.",
                    "Schedule ANM / PHC visit within 7 days for confirmatory hemoglobin testing and pediatric IFA syrup dosing."
                ],
                "SEVERE": [
                    "Urgent PHC / Pediatric referral today for confirmatory blood test and medical management.",
                    "Watch for rapid breathing, extreme fatigue, or poor feeding; seek emergency care immediately."
                ]
            }
        }
    },
    "hi": {
        "schema_version": "1.0.0",
        "language_code": "hi",
        "language_name": "हिन्दी",
        "clinical_safety_disclaimer": CLINICAL_SAFETY_DISCLAIMERS["hi"],
        "ui": {
            "app_title": "पोषणस्कैन (PoshanScan)",
            "subtitle": "ऑफ़लाइन बाल पोषण एवं एनीमिया स्क्रीनिंग",
            "new_screening": "नई बाल जांच शुरू करें",
            "child_list": "पंजीकृत बच्चे",
            "sync_now": "लंबित रिकॉर्ड सिंक करें",
            "offline_mode": "ऑफ़लाइन मोड तैयार",
            "pending_sync_count": "सिंक बाकी",
            "synced_label": "सिंक हो गया",
            "child_ref_label": "बच्चे की आईडी / स्थानीय संदर्भ",
            "age_months_label": "आयु (महीने, 0-60)",
            "sex_label": "लिंग",
            "sex_male": "बालक (M)",
            "sex_female": "बालिका (F)",
            "weight_kg_label": "वजन (किग्रा)",
            "height_cm_label": "लंबाई / ऊंचाई (सेमी)",
            "muac_cm_label": "बाँह की गोलाई - MUAC (सेमी)",
            "edema_label": "दोनों पैरों में सूजन (एडिमा)",
            "capture_card_title": "कैलिब्रेशन कार्ड के साथ फोटो लें",
            "capture_instructions": "सभी 4 कोने के मार्कर फ्रेम में रखें और समान अप्रत्यक्ष रोशनी में मध्य बॉक्स में फोटो लें।",
            "quality_rejected": "चमक, धुंधलेपन या कार्ड मार्कर न दिखने के कारण फोटो अस्वीकृत। कृपया पुनः फोटो लें।",
            "retake_photo": "पुनः फोटो लें",
            "run_screening": "ऑफ़लाइन जांच करें",
            "results_title": "स्क्रीनिंग और ट्राइएज सारांश",
            "malnutrition_tier_label": "कुपोषण जोखिम स्तर",
            "anemia_tier_label": "एनीमिया (रक्ताल्पता) जोखिम स्तर",
            "diet_plan_title": "स्थानीय पोषण एवं देखभाल सलाह",
            "referral_banner": "तुरंत PHC / पोषण पुनर्वास केंद्र (NRC) रेफरल आवश्यक",
            "read_aloud_tts": "सुनें (ऑफ़लाइन आवाज़)",
            "stop_tts": "आवाज़ रोकें",
            "save_offline": "ऑफ़लाइन सहेजें",
            "tts_unavailable": "इस डिवाइस पर इस भाषा का ऑफ़लाइन वॉइस पैक उपलब्ध नहीं है।"
        },
        "risk_tiers": {
            "overall": {
                "NORMAL": "सामान्य वृद्धि (कम जोखिम)",
                "MAM": "मध्यम गंभीर कुपोषण (MAM)",
                "SEVERE_SAM": "अति गंभीर कुपोषण (SEVERE SAM)"
            },
            "hb": {
                "NORMAL": "सामान्य पीलापन जांच",
                "MILD": "हल्का एनीमिया जोखिम",
                "MODERATE": "मध्यम एनीमिया जोखिम",
                "SEVERE": "गंभीर एनीमिया जोखिम"
            }
        },
        "diet_rules": {
            "under_6_months": [
                "शिशु को दिन-रात केवल माँ का दूध पिलाएँ; पानी, शहद या घुट्टी न दें।",
                "माँ को आँगनवाड़ी से आयरन-फोलिक एसिड (IFA) और पौष्टिक आहार सुनिश्चित करें।"
            ],
            "malnutrition": {
                "NORMAL": [
                    "उम्र के अनुसार दिन में 3-4 बार घर का ताजा भोजन (अनाज, दाल, हरी सब्ज़ी) देते रहें।",
                    "हर महीने आँगनवाड़ी में वजन और लंबाई की जांच कराएँ।"
                ],
                "MAM": [
                    "आँगनवाड़ी से मिलने वाले टेक-होम राशन (THR) / सत्तू में रोज 1-2 चम्मच तेल या घी मिलाकर खिलाएँ।",
                    "दिन में 2 अतिरिक्त पौष्टिक नाश्ते दें: अंकुरित मूंग/चना का मसल, उबला अंडा या दूध और मौसमी फल।",
                    "हर 15 दिन में आँगनवाड़ी केंद्र में वजन की दोबारा जांच कराएँ।"
                ],
                "SEVERE_SAM": [
                    "चिकित्सकीय जांच और विशेष पोषण उपचार के लिए तुरंत नजदीकी PHC / पोषण पुनर्वास केंद्र (NRC) भेजें।",
                    "पैरों में सूजन, भूख न लगना, बुखार या सुस्ती होने पर बिल्कुल देरी न करें।"
                ]
            },
            "anemia": {
                "NORMAL": [
                    "सप्ताह में नियमित रूप से आयरन युक्त साग (सहजन/मुनगा पत्ता, पालक) के साथ नींबू या आंवला दें।"
                ],
                "MILD": [
                    "रागी (मडुआ) का हलवा या खिचड़ी में बारीक कटे सहजन/पालक के पत्ते और कुछ बूंद नींबू रस मिलाकर दें।",
                    "सफेद चीनी के बजाय गुड़ और भुनी मूंगफली/तिल का उपयोग करें।"
                ],
                "MODERATE": [
                    "रोजाना आयरन युक्त आहार दें: रागी, सहजन पत्ती, अंकुरित दाल, गुड़, और परिवार की स्वीकृति अनुसार उबला अंडा।",
                    "7 दिनों के भीतर ANM / PHC में हीमोग्लोबिन की पुष्टिकारक जांच और IFA सिरप के लिए दिखाएँ।"
                ],
                "SEVERE": [
                    "आज ही रक्त जांच और उपचार के लिए नजदीकी PHC / बाल चिकित्सक के पास तुरंत रेफर करें।",
                    "तेज सांस चलना, अत्यधिक कमजोरी या दूध/भोजन न लेने पर तुरंत आपातकालीन चिकित्सा लें।"
                ]
            }
        }
    },
    "or": {
        "schema_version": "1.0.0",
        "language_code": "or",
        "language_name": "ଓଡ଼ିଆ",
        "clinical_safety_disclaimer": CLINICAL_SAFETY_DISCLAIMERS["or"],
        "ui": {
            "app_title": "ପୋଷଣସ୍କାନ୍ (PoshanScan)",
            "subtitle": "ଅଫଲାଇନ୍ ଶିଶୁ ପୁଷ୍ଟିହୀନତା ଓ ରକ୍ତହୀନତା ସ୍କ୍ରିନିଂ",
            "new_screening": "ନୂତନ ଶିଶୁ ଯାଞ୍ଚ",
            "child_list": "ପଞ୍ଜୀକୃତ ଶିଶୁ",
            "sync_now": "ବାକି ତଥ୍ୟ ସିଙ୍କ୍ କରନ୍ତୁ",
            "offline_mode": "ଅଫଲାଇନ୍ ମୋଡ୍ ପ୍ରସ୍ତୁତ",
            "pending_sync_count": "ସିଙ୍କ୍ ବାକି ଅଛି",
            "synced_label": "ସିଙ୍କ୍ ହୋଇଛି",
            "child_ref_label": "ଶିଶୁ ଆଇଡି / ସ୍ଥାନୀୟ ସନ୍ଦର୍ଭ",
            "age_months_label": "ବୟସ (ମାସ, 0-60)",
            "sex_label": "ଲିଙ୍ଗ",
            "sex_male": "ପୁଅ (M)",
            "sex_female": "ଝିଅ (F)",
            "weight_kg_label": "ଓଜନ (କିଗ୍ରା)",
            "height_cm_label": "ଲମ୍ବ / ଉଚ୍ଚତା (ସେମି)",
            "muac_cm_label": "ବାହୁ ମାପ - MUAC (ସେମି)",
            "edema_label": "ଦୁଇ ଗୋଡ଼ରେ ଫୁଲା (ଇଡିମା)",
            "capture_card_title": "କାଲିବ୍ରେସନ୍ କାର୍ଡ ସହିତ ଫଟୋ ନିଅନ୍ତୁ",
            "capture_instructions": "ସମସ୍ତ ୪ଟି କୋଣ ମାର୍କର୍ ଫ୍ରେମରେ ରଖନ୍ତୁ ଏବଂ ସମାନ ଆଲୋକରେ ମଝି ବକ୍ସ ଭିତରେ ଫଟୋ ନିଅନ୍ତୁ।",
            "quality_rejected": "ଅଧିକ ଆଲୋକ, ଝାପସା କିମ୍ବା କାର୍ଡ ମାର୍କର୍ ନଥିବାରୁ ଫଟୋ ଗ୍ରହଣ ହେଲା ନାହିଁ। ଦୟାକରି ପୁଣି ଫଟୋ ନିଅନ୍ତୁ।",
            "retake_photo": "ପୁଣି ଫଟୋ ନିଅନ୍ତୁ",
            "run_screening": "ଅଫଲାଇନ୍ ଯାଞ୍ଚ କରନ୍ତୁ",
            "results_title": "ସ୍କ୍ରିନିଂ ଓ ଟ୍ରାଇଏଜ୍ ସାରାଂଶ",
            "malnutrition_tier_label": "ପୁଷ୍ଟିହୀନତା ବିପଦ ସ୍ତର",
            "anemia_tier_label": "ରକ୍ତହୀନତା ବିପଦ ସ୍ତର",
            "diet_plan_title": "ସ୍ଥାନୀୟ ପୁଷ୍ଟିକର ଖାଦ୍ୟ ଓ ଯତ୍ନ ପରାମର୍ଶ",
            "referral_banner": "ତୁରନ୍ତ PHC / NRC କୁ ପଠାଇବା ଆବଶ୍ୟକ",
            "read_aloud_tts": "ଶୁଣନ୍ତୁ (ଅଫଲାଇନ୍ ଅଡିଓ)",
            "stop_tts": "ଅଡିଓ ବନ୍ଦ କରନ୍ତୁ",
            "save_offline": "ଅଫଲାଇନ୍ ସେଭ୍ କରନ୍ତୁ",
            "tts_unavailable": "ଏହି ଡିଭାଇସରେ ଏହି ଭାଷାର ଅଫଲାଇନ୍ ଭଏସ୍ ପ୍ୟାକ୍ ଉପଲବ୍ଧ ନାହିଁ।"
        },
        "risk_tiers": {
            "overall": {
                "NORMAL": "ସାଧାରଣ ବୃଦ୍ଧି (କମ୍ ବିପଦ)",
                "MAM": "ମଧ୍ୟମ ତୀବ୍ର ପୁଷ୍ଟିହୀନତା (MAM)",
                "SEVERE_SAM": "ଅତି ତୀବ୍ର ପୁଷ୍ଟିହୀନତା (SEVERE SAM)"
            },
            "hb": {
                "NORMAL": "ସାଧାରଣ ସ୍କ୍ରିନିଂ",
                "MILD": "ସାମାନ୍ୟ ରକ୍ତହୀନତା ବିପଦ",
                "MODERATE": "ମଧ୍ୟମ ରକ୍ତହୀନତା ବିପଦ",
                "SEVERE": "ଗୁରୁତର ରକ୍ତହୀନତା ବିପଦ"
            }
        },
        "diet_rules": {
            "under_6_months": [
                "ଶିଶୁକୁ ଦିନରାତି କେବଳ ମା’ କ୍ଷୀର ଦିଅନ୍ତୁ; ପାଣି, ମହୁ କିମ୍ବା ଅନ୍ୟ କିଛି ଦିଅନ୍ତୁ ନାହିଁ।",
                "ମା’ଙ୍କୁ ଅଙ୍ଗନୱାଡ଼ିରୁ ଆଇରନ୍-ଫୋଲିକ୍ ଏସିଡ୍ (IFA) ଓ ପୁଷ୍ଟିକର ଖାଦ୍ୟ ସୁନିଶ୍ଚିତ କରନ୍ତୁ।"
            ],
            "malnutrition": {
                "NORMAL": [
                    "ବୟସ ଅନୁଯାୟୀ ଦିନକୁ ୩-୪ ଥର ଘରେ ତିଆରି ଭାତ, ଡାଲି, ଶାଗ ଓ ପନିପରିବା ଦିଅନ୍ତୁ।",
                    "ପ୍ରତି ମାସରେ ଅଙ୍ଗନୱାଡ଼ିରେ ଓଜନ ଓ ଉଚ୍ଚତା ମାପ କରାନ୍ତୁ।"
                ],
                "MAM": [
                    "ଅଙ୍ଗନୱାଡ଼ି ଛତୁଆ (THR) ରେ ପ୍ରତିଦିନ ୧-୨ ଚାମଚ ତେଲ କିମ୍ବା ଘିଅ ମିଶାଇ ଖାଇବାକୁ ଦିଅନ୍ତୁ।",
                    "ଦିନକୁ ୨ ଥର ଅତିରିକ୍ତ ପୁଷ୍ଟିକର ଜଳଖିଆ ଦିଅନ୍ତୁ: ଗଜା ମୁଗ/ବୁଟ, ସିଝା ଅଣ୍ଡା କିମ୍ବା କ୍ଷୀର ଓ ଋତୁକାଳୀନ ଫଳ।",
                    "ପ୍ରତି ୧୫ ଦିନରେ ଅଙ୍ଗନୱାଡ଼ି କେନ୍ଦ୍ରରେ ପୁନଃ ଓଜନ କରାନ୍ତୁ।"
                ],
                "SEVERE_SAM": [
                    "ଡାକ୍ତରୀ ପରୀକ୍ଷା ଓ ବିଶେଷ ପୁଷ୍ଟି ଚିକିତ୍ସା ପାଇଁ ତୁରନ୍ତ ନିକଟସ୍ଥ PHC / NRC କୁ ପଠାନ୍ତୁ।",
                    "ଗୋଡ଼ ଫୁଲା, ଖାଇବାକୁ ଇଚ୍ଛା ନହେବା, ଜ୍ୱର କିମ୍ବା ଦୁର୍ବଳତା ଥିଲେ ବିଳମ୍ବ କରନ୍ତୁ ନାହିଁ।"
                ]
            },
            "anemia": {
                "NORMAL": [
                    "ସପ୍ତାହରେ ନିୟମିତ ସଜନା ଶାଗ, ପାଳଙ୍ଗ ଶାଗ ସହିତ ଲେମ୍ବୁ କିମ୍ବା ଅଁଳା ରସ ମିଶାଇ ଦିଅନ୍ତୁ।"
                ],
                "MILD": [
                    "ମାଣ୍ଡିଆ (ରାଗି) ଜାଉ କିମ୍ବା ଖେଚୁଡ଼ିରେ ସଜନା ଶାଗ ଓ କିଛି ବୁନ୍ଦା ଲେମ୍ବୁ ରସ ମିଶାଇ ଦିଅନ୍ତୁ।",
                    "ଚିନି ବଦଳରେ ଗୁଡ଼ ଓ ଭଜା ବାଦାମ/ରାଶି ବ୍ୟବହାର କରନ୍ତୁ।"
                ],
                "MODERATE": [
                    "ପ୍ରତିଦିନ ଆଇରନ୍ ଯୁକ୍ତ ଖାଦ୍ୟ ଦିଅନ୍ତୁ: ମାଣ୍ଡିଆ, ସଜନା ଶାଗ, ଗଜା ଡାଲି, ଗୁଡ଼ ଓ ସିଝା ଅଣ୍ଡା।",
                    "୭ ଦିନ ଭିତରେ ANM / PHC ରେ ରକ୍ତ ପରୀକ୍ଷା ଓ ଶିଶୁ IFA ସିରପ୍ ପାଇଁ ଦେଖାନ୍ତୁ।"
                ],
                "SEVERE": [
                    "ଆଜି ହିଁ ରକ୍ତ ପରୀକ୍ଷା ଓ ଡାକ୍ତରୀ ଚିକିତ୍ସା ପାଇଁ PHC / ଶିଶୁ ବିଶେଷଜ୍ଞଙ୍କ ପାଖକୁ ପଠାନ୍ତୁ।",
                    "ଦ୍ରୁତ ନିଃଶ୍ୱାସ, ଅତ୍ୟଧିକ ଦୁର୍ବଳତା କିମ୍ବା ଖାଇବା ବନ୍ଦ ହେଲେ ତୁରନ୍ତ ଜରୁରୀ ଚିକିତ୍ସା ନିଅନ୍ତୁ।"
                ]
            }
        }
    }
}


@dataclass(frozen=True)
class TriageRecommendation:
    """Localized screening guidance and offline TTS readout payload."""

    language: str
    clinical_safety_disclaimer: str
    malnutrition_label: str
    anemia_label: str
    referral_recommended: bool
    diet_points: list[str]
    tts_summary: str


def build_triage_recommendation(
    language: str,
    age_months: int,
    overall_risk_tier: OverallRiskTier,
    estimated_hb_tier: HbTier,
) -> TriageRecommendation:
    """Build deterministic localized care & diet recommendations offline."""
    lang = language if language in LOCALE_BUNDLES else LanguageCode.EN.value
    bundle = LOCALE_BUNDLES[lang]

    disclaimer = bundle["clinical_safety_disclaimer"]
    mal_label = bundle["risk_tiers"]["overall"][overall_risk_tier.value]
    hb_label = bundle["risk_tiers"]["hb"][estimated_hb_tier.value]

    diet_points: list[str] = []
    if age_months < 6:
        diet_points.extend(bundle["diet_rules"]["under_6_months"])
    else:
        diet_points.extend(bundle["diet_rules"]["malnutrition"][overall_risk_tier.value])
        diet_points.extend(bundle["diet_rules"]["anemia"][estimated_hb_tier.value])

    referral = (
        overall_risk_tier in (OverallRiskTier.MAM, OverallRiskTier.SEVERE_SAM)
        or estimated_hb_tier in (HbTier.MODERATE, HbTier.SEVERE)
    )

    tts_parts = [
        disclaimer,
        f"{bundle['ui']['malnutrition_tier_label']}: {mal_label}.",
        f"{bundle['ui']['anemia_tier_label']}: {hb_label}.",
    ]
    if referral:
        tts_parts.append(bundle["ui"]["referral_banner"] + ".")
    tts_parts.extend(diet_points[:2])

    return TriageRecommendation(
        language=lang,
        clinical_safety_disclaimer=disclaimer,
        malnutrition_label=mal_label,
        anemia_label=hb_label,
        referral_recommended=referral,
        diet_points=diet_points,
        tts_summary=" ".join(tts_parts),
    )


def export_locale_bundles(locales_dir: Path) -> list[Path]:
    """Export en.json, hi.json, and or.json with UTF-8 encoding."""
    locales_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for lang, payload in LOCALE_BUNDLES.items():
        path = locales_dir / f"{lang}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    for p in export_locale_bundles(root / "ml-pipeline" / "locales"):
        print(f"Exported locale: {p}")
