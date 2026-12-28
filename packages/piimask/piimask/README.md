# piimask (the package)

| File | What it does |
|---|---|
| `engine.py` | The masking engine: runs the detectors, resolves, masks, tags, verifies |
| `resolve.py` | The resolve steps: trim, Hinglish guard, merge, never-mask list, confidence floor, priority conflicts |
| `detectors/patterns.py` | IDs with checksums or fixed formats, spoken digits, IDs inside links and file names |
| `detectors/cues.py` | Names from cue words and lists, addresses, health terms, hospitals, cities |
| `detectors/hf_token.py` | The learned model detector (Chitragupta and other Hugging Face token classifiers) |
| `detectors/spacy_ner.py`, `gliner_det.py` | Optional extra detectors, off by default |
| `models.py` | Registry of known models and how their labels map to our PII types |
| `config.py` | Reads the settings file; shared by the command line, engine and UI |
| `types.py` | The list of PII types and the span record every detector produces |
| `policy.py` | Per-field rules for records and OTLP traces (`FieldPolicy`, `QuarantineError`) |
| `validators.py` | Checksums and formats: Aadhaar (Verhoeff), cards (Luhn), PAN, IFSC, GSTIN, vehicle numbers |
| `spoken.py` | Turns spoken digits and spelled letters into the original text positions |
| `lang.py` | English, Hinglish and Hindi (Devanagari) support |
| `bulk.py` | Bulk jobs: upload, safe unzip, background processing, review, re-mask, export, retention |
| `auth.py` | Users, hashed passwords, sessions, lockout |
| `ui/` | The web app: `server.py` (API), `index.html` (main page), `login.html` |
| `evaluate.py`, `gold.py` | Scoring against labelled calls, and the gold file format |
| `synth.py`, `synth_hi.py` | Seeded expansion of hand-written cases into many variants |
| `tools.py` | Admin tools: `words`, `bench`, `compare` |
| `cli.py` | The `piimask` command: run, eval, ui, selfcheck, fetch-models, and more |
| `data/` | Word lists (names, cities, hospitals, health terms, Hinglish and Hindi common words, default insurer list) and self-check cases |

## Customer rules

```yaml
custom_patterns:                       # a regex; priority over cue and format rules
  - {name: employee, type: EMP_ID, pattern: 'EMP-\d{5}'}
context_rules:                         # a value shape (digits | alphanumeric | custom) within max_gap_chars after a cue
  - {name: mrn, type: MRN, cues: [medical record], value_shape: alphanumeric, max_gap_chars: 80}
types: {EMP_ID: keep}                  # toggle built-in or declared custom types
```

`allowlist.terms` suppresses these matches too. `key_hints` adds to the default hints and may name a custom type.
Empty-matching patterns, patterns over 500 characters and patterns that could backtrack without end are rejected:
backreferences, variable repeats nested or side by side (`(a+)+`, `\d*\d*`), and alternation or lookaround inside a repeat.
