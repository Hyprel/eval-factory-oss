"""PII taxonomy and the Span record shared by every detector."""
from __future__ import annotations

from dataclasses import dataclass, field

MASK = "mask"
KEEP = "keep"


@dataclass(frozen=True)
class PIIType:
    name: str
    group: str
    description: str
    default_action: str = MASK


# Insurance-first taxonomy. Detection always runs for every type; the client
# config only decides which detected types are masked (action) or left alone.
TYPES: dict[str, PIIType] = {t.name: t for t in [
    PIIType("PERSON", "Identity", "Person name: policyholder, nominee, family member, agent, doctor"),
    PIIType("DOB", "Identity", "Date of birth in any written or spoken form"),
    PIIType("AGE", "Identity", "Age of a person"),
    PIIType("AADHAAR", "Government ID", "Aadhaar number (12 digits, Verhoeff checksum)"),
    PIIType("PAN", "Government ID", "Permanent Account Number"),
    PIIType("PASSPORT", "Government ID", "Passport number"),
    PIIType("VOTER_ID", "Government ID", "Voter ID (EPIC) number"),
    PIIType("DL_NUMBER", "Government ID", "Driving licence number"),
    PIIType("GSTIN", "Government ID", "GST identification number"),
    PIIType("CKYC", "Government ID", "Central KYC record number"),
    PIIType("PHONE", "Contact", "Phone or mobile number"),
    PIIType("EMAIL", "Contact", "Email address"),
    PIIType("ADDRESS", "Contact", "Street-level address, flat, landmark, locality"),
    PIIType("PINCODE", "Contact", "Postal PIN code"),
    PIIType("IP_ADDRESS", "Contact", "IPv4 or IPv6 address"),
    PIIType("LOCATION", "Contact", "City, district or state"),
    PIIType("BANK_ACCOUNT", "Financial", "Bank account number or IBAN"),
    PIIType("IFSC", "Financial", "Bank branch IFSC code"),
    PIIType("INCOME", "Financial", "Salary or income amount stated by the customer"),
    PIIType("UPI", "Financial", "UPI virtual payment address"),
    PIIType("CARD", "Financial", "Payment card number"),
    PIIType("SECRET", "Financial", "OTP, CVV, PIN or password"),
    PIIType("POLICY_NO", "Insurance record", "Policy or certificate number"),
    PIIType("CLAIM_NO", "Insurance record", "Claim or reference number"),
    PIIType("CUSTOMER_ID", "Insurance record", "Customer, member or proposal identifier"),
    PIIType("AGENT_ID", "Insurance record", "Agent code or licence number"),
    PIIType("HEALTH", "Health", "Diagnosis, condition, procedure or medication"),
    PIIType("PROVIDER", "Health", "Named hospital, clinic or lab"),
    PIIType("VEHICLE_REG", "Vehicle", "Vehicle registration number"),
    PIIType("VEHICLE_ID", "Vehicle", "Chassis or engine number"),
]}

# How each type is found, in plain words (shown in the UI and the coverage guide). Keep in step with the detectors.
APPROACH: dict[str, str] = {
    "PERSON": "Cue phrases (my name is, Mr/Ms, mera naam, मेरा नाम) + first-name and surname lists in Latin and Devanagari + optional learned model for uncued names. Hinglish word guard; insurer names are never masked.",
    "DOB": "Date patterns, written and spoken, next to a birth cue (born, DOB, janm tithi, जन्म तिथि).",
    "AGE": "Pattern: '54 years old', 'aged 54'.",
    "AADHAAR": "12 digits with Verhoeff checksum. Spoken digits decoded. An 'Aadhaar' cue accepts a misheard number that fails the checksum.",
    "PAN": "Format AAAAA9999A with valid entity letter; spoken letters ('A as in apple') decoded; looser match when a PAN cue is present.",
    "PASSPORT": "Format letter + 7 digits, accepted only next to a passport cue.",
    "VOTER_ID": "Format 3 letters + 7 digits, accepted only next to a voter-ID cue.",
    "DL_NUMBER": "Driving-licence format (state code + year + serial), accepted only next to a licence cue.",
    "GSTIN": "15-character format with checksum.",
    "CKYC": "14 digits next to a CKYC cue.",
    "PHONE": "Indian mobile shape (10 digits starting 6-9, optional +91/0), spoken digits in English, Hinglish and Devanagari; cue words raise confidence.",
    "EMAIL": "Regex for written addresses; decoder for spoken ones ('at the rate', 'dot com').",
    "ADDRESS": "Cue rules (address is, I live at, flat/house number + locality words), then boundaries trimmed; optional learned model.",
    "PINCODE": "6 digits (first digit 1-8) next to a pincode cue or straight after an address.",
    "IP_ADDRESS": "IPv4 with octet range check and IPv6 validated by the standard library; version-number look-alikes skipped.",
    "LOCATION": "City and state lists in Latin and Devanagari. Of the learned models, only piiranha labels places; chitragupta does not.",
    "BANK_ACCOUNT": "9-18 digits next to an account cue; IBAN by format + mod-97 checksum.",
    "IFSC": "Format 4 letters + 0 + 6 characters.",
    "INCOME": "An amount (digits, 'lakh/crore/hazaar', spoken numbers) next to an income cue (income, salary, kamai, आय). 'Premium' and 'sum assured' amounts are excluded.",
    "UPI": "Handle shape name@bank, kept apart from email by the bank part.",
    "CARD": "13-19 digits with Luhn checksum; spoken digits decoded.",
    "SECRET": "OTP, CVV, PIN or password: 3-8 characters next to the matching cue.",
    "POLICY_NO": "Cue-anchored identifier: 5-20 characters containing a digit, after 'policy number' and similar cues.",
    "CLAIM_NO": "Cue-anchored identifier after 'claim number' and similar cues.",
    "CUSTOMER_ID": "Cue-anchored identifier after customer, member or proposal cues.",
    "AGENT_ID": "Cue-anchored identifier after agent-code or licence cues.",
    "HEALTH": "Diagnosis, procedure and medicine lists in English, Hinglish and Hindi; product names such as 'Critical Care Max' are protected.",
    "PROVIDER": "Hospital list + '<Name> Hospital/Clinic/Diagnostics' pattern.",
    "VEHICLE_REG": "State-code registration format, validated.",
    "VEHICLE_ID": "Chassis or engine number: cue-anchored identifier.",
}

# Detector priorities: when two different types overlap, higher priority wins.
PRIORITY_VALIDATED = 100   # checksum / strict format confirmed
PRIORITY_PATTERN = 80      # format + context
PRIORITY_CUE = 60          # lexical cue rules
PRIORITY_MODEL = 50        # learned model
PRIORITY_NER = 40          # generic NER


@dataclass
class Span:
    start: int
    end: int
    type: str
    score: float = 0.8
    source: str = ""
    priority: int = PRIORITY_MODEL
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return self.end - self.start

    def overlaps(self, other: "Span") -> bool:
        return self.start < other.end and other.start < self.end

    def text(self, source_text: str) -> str:
        return source_text[self.start:self.end]
