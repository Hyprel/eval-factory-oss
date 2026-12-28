"""Registry of known Hugging Face PII models and their label mappings.

Label names come from each model card at the time of writing and MUST be checked
against the downloaded checkpoint with ``piimask models inspect <id-or-dir>``,
which prints ``id2label`` and flags labels that have no mapping.
"""
from __future__ import annotations

REGISTRY: dict[str, dict] = {
    # Hindi + English + Hinglish, 141M params, Apache-2.0, ONNX int8 about 142 MB (model card).
    "altslate/indic-pii-redactor-small": {
        "threshold": 0.5,
        "label_map": {
            "AADHAAR": "AADHAAR", "PAN": "PAN", "GSTIN": "GSTIN", "IFSC": "IFSC", "UPI_ID": "UPI",
            "BANK_ACCOUNT": "BANK_ACCOUNT", "PHONE": "PHONE", "VOTER_ID": "VOTER_ID", "PASSPORT": "PASSPORT",
            "DRIVING_LICENCE": "DL_NUMBER", "VEHICLE_REG": "VEHICLE_REG", "PINCODE": "PINCODE",
            "PERSON": "PERSON", "ADDRESS": "ADDRESS", "EMAIL": "EMAIL", "DATE_OF_BIRTH": "DOB",
        },
    },
    # XLM-R large based, 18 labels, Hindi/Hinglish and 11 more Indian languages, Apache-2.0, about 560M params.
    "arunp0/chitragupta-pii-indic": {
        "threshold": 0.5,
        "label_map": {
            "PERSON": "PERSON", "DOB": "DOB", "PHONE": "PHONE", "EMAIL": "EMAIL", "ADDRESS": "ADDRESS",
            "PINCODE": "PINCODE", "AADHAAR": "AADHAAR", "PAN": "PAN", "VOTER_ID": "VOTER_ID",
            "PASSPORT": "PASSPORT", "DRIVING_LICENCE": "DL_NUMBER", "VEHICLE_REG": "VEHICLE_REG",
            "UPI_ID": "UPI", "BANK_ACCOUNT": "BANK_ACCOUNT", "IFSC": "IFSC", "CARD_NUMBER": "CARD", "GSTIN": "GSTIN", "IP_ADDRESS": "IP_ADDRESS",
        },
    },
    # MuRIL based, PERSON / ADDRESS / DOB only, about 200M params, Apache-2.0. Card recommends threshold 0.25.
    "rotalabs/sakshi-pii-in": {
        "threshold": 0.25,
        "label_map": {"PERSON": "PERSON", "ADDRESS": "ADDRESS", "DOB": "DOB"},
    },
    # 280M, MIT, English and 5 European languages. Labels per model card: verify with `models inspect`.
    "iiiorg/piiranha-v1-detect-personal-information": {
        "threshold": 0.5,
        "label_map": {
            "GIVENNAME": "PERSON", "SURNAME": "PERSON", "EMAIL": "EMAIL", "TELEPHONENUM": "PHONE",
            "DATEOFBIRTH": "DOB", "CITY": "LOCATION", "STREET": "ADDRESS", "BUILDINGNUM": "ADDRESS",
            "ZIPCODE": "PINCODE", "ACCOUNTNUM": "BANK_ACCOUNT", "CREDITCARDNUMBER": "CARD",
            "IDCARDNUM": "PASSPORT", "DRIVERLICENSENUM": "DL_NUMBER", "TAXNUM": "PAN", "PASSWORD": "SECRET",
        },
    },
}
