# piimask seed data

**`"lists: seed"`** — these are small clean-room lists written to replace the 0.4.0 lists, which are
missing from the repository. They are Apache-2.0 (see `/LICENSE`).

**Real-world recall with these lists is unmeasured.** Names, cities, hospitals and health terms that are
not listed here are found only when a cue ("my name is", "Mr.") or a learned model finds them. The lists
were extended until the gold sets that `pytest` runs passed, so those scores are not independent
evidence. The larger `gold/expanded_*` and `gold/real_like_holdout.yaml` sets still show misses.

| File | Used for |
|---|---|
| `first_names.txt`, `surnames.txt` | Names behind cues and given-name + surname pairs |
| `cities.txt` | LOCATION and address boundaries |
| `health_terms.txt`, `hospitals.txt` | HEALTH and PROVIDER |
| `allowlist_orgs.txt` | Generic organisation terms that are never masked. Put insurer and product names in the client config (`allowlist.terms`) |
| `hinglish_common.txt`, `hindi_common.txt` | Everyday words that are never names or places |
| `selfcheck_hard_*.yaml` | `piimask selfcheck` cases (synthetic) |

One entry per line; lines starting with `#` are comments.
