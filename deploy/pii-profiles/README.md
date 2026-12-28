# PII masking profiles

Point `PIIMASK_CONFIG` at one file. It decides what finds personal data before anything is stored.

- `banking-default.yaml`: banking and general Indian or Hinglish calls.
- `healthcare-insurance.yaml`: the same, plus health terms, hospitals and cities.
- `agnost-english-optin.yaml`: English only, opt-in; needs `agnost-pii` and `transformers>=5`.
- `dev-rules-only.yaml`: local development, no model.

The first two need `transformers`, `torch` and the model in the Hugging Face cache. On a connected machine run
`hf download arunp0/chitragupta-pii-indic`; with no network, set `HF_HUB_OFFLINE=1`, or set `model:` to a
local folder named `chitragupta-pii-indic`.

If a detector cannot load, intake fails closed: nothing is stored.
