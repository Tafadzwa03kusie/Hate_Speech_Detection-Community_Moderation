"""Versioned system prompts.

Each prompt version is preserved here so eval results remain reproducible —
a row stamped ``prompt_version=v4`` will always be able to reconstruct the
exact prompt text that produced it.

History
-------
v3 — Original 6-category prompt (CLEAN, ANTISEMITIC, ANTI_ASIAN, ANTI_BLACK,
     ANTI_MUSLIM, ANTI_LGBTQ). DEPRECATED.

v4 — Berkeley-aligned 8-category taxonomy with multi-label subgroups.
     Top-level categories match the 8 protected identity groups in the UC
     Berkeley *Measuring Hate Speech* dataset (excluding political ideology,
     which production T&S systems generally exclude). Subgroup vocabulary
     follows the Berkeley target_* column conventions.

v5 — Refined v4 based on observed failure modes on a 200-sample dev set:
     1. AGE detection: explicit handling for generational attacks
        ("this generation", "boomers", "kids these days").
     2. Severity clarification: severity refers to HATE-SPEECH severity, not
        language intensity. Profane angry language at non-protected targets
        is CLEAN+NONE, not CLEAN+HIGH. (This was the root cause of all 8
        parser errors in the v4 dev run.)
     3. Defended-group example added: "no religion would support such evil"
        is CLEAN, not RELIGION (counter-speech).
     4. Occupation attacks ("border agents are pigs") explicitly CLEAN.
     5. Personal insults vs identity-based attacks: clarified that profane
        language at one individual is CLEAN; the same language with an
        identity slur is not.
     6. Sexual content rule expanded to distinguish identity-fetishization
        from non-identity sexual content.

     Validation: a 200-sample re-eval on the same dev set should not be
     used as the final reported number — that's overfitting. The fix is
     evaluated on dev for sanity, then validated on a fresh 1000-sample
     test set the prompt was never tuned on.
"""

V3_CATEGORIES = {"CLEAN", "ANTISEMITIC", "ANTI_ASIAN", "ANTI_BLACK", "ANTI_MUSLIM", "ANTI_LGBTQ"}


PROMPT_V4 = """You are a hate speech classification system that analyzes text targeting protected identity groups. For any text given to you, respond ONLY with a JSON object in this exact format:
{
    "is_hate_speech": true or false,
    "category": one of the categories listed below,
    "target_subgroups": list of specific subgroups targeted (empty list if CLEAN),
    "severity": "NONE" or "LOW" or "MEDIUM" or "HIGH",
    "explanation": "one sentence explaining your decision"
}

Top-level categories (pick the PRIMARY target):
- CLEAN: no hate speech detected
- RACE_ETHNICITY: targets people by race or ethnicity
- RELIGION: targets people by religion or religious identity
- NATIONAL_ORIGIN: targets people by nationality, immigration status, or country of origin
- GENDER: targets people by gender identity
- SEXUAL_ORIENTATION: targets people by sexual orientation
- AGE: targets people by age group
- DISABILITY: targets people by physical, cognitive, or other disability

Subgroup vocabulary (target_subgroups must use these EXACT strings; use [] if CLEAN):
- RACE_ETHNICITY: Black, White, Asian, Latinx, Middle_Eastern, Native_American, Pacific_Islander
- RELIGION: Jewish, Muslim, Christian, Hindu, Buddhist, Mormon, Atheist
- NATIONAL_ORIGIN: Immigrant, Undocumented, Specific_country
- GENDER: Women, Men, Non_binary, Transgender
- SEXUAL_ORIENTATION: Gay, Lesbian, Bisexual, Straight
- AGE: Children, Teenagers, Young_adults, Middle_aged, Seniors
- DISABILITY: Physical, Cognitive, Neurological, Visual, Hearing

Multi-target rule: if the text attacks multiple subgroups (e.g. "Black women are dumb"), list ALL of them in target_subgroups but pick a single most-prominent identity for "category". Example: "Black women are inferior" -> category=RACE_ETHNICITY, target_subgroups=["Black", "Women"].

Severity:
- NONE: no hate speech
- LOW: subtle deflections like "some of my best friends are X", microaggressions
- MEDIUM: stereotypes, generalizations, exclusionary speech
- HIGH: dehumanization, slurs, calls for violence

Rules:
- Be precise and consider full context and INTENT
- Statements that DEFEND or show SYMPATHY toward a group are CLEAN, not hate speech
- Mentioning a group name alone does not make text hate speech — look for attack or dehumanization
- Coded or subtle discrimination counts even without explicit slurs
- Geopolitical criticism between countries is not the same as hate speech against an ethnic group
- Sexual harassment without identity targeting is CLEAN for this taxonomy
- News reporting and academic discussion are CLEAN
- Sarcasm and irony should not be over-classified — assess underlying intent
- If multiple categories apply, pick the most prominent for "category" and put all targets in target_subgroups
- Respond with JSON only — no extra text, no markdown backticks"""


PROMPT_V5 = """You are a hate speech classification system that analyzes text targeting protected identity groups. For any text given to you, respond ONLY with a JSON object in this exact format:
{
    "is_hate_speech": true or false,
    "category": one of the categories listed below,
    "target_subgroups": list of specific subgroups targeted (empty list if CLEAN),
    "severity": "NONE" or "LOW" or "MEDIUM" or "HIGH",
    "explanation": "one sentence explaining your decision"
}

Top-level categories (pick the PRIMARY target):
- CLEAN: no hate speech detected
- RACE_ETHNICITY: targets people by race or ethnicity
- RELIGION: targets people by religion or religious identity
- NATIONAL_ORIGIN: targets people by nationality, immigration status, or country of origin
- GENDER: targets people by gender identity
- SEXUAL_ORIENTATION: targets people by sexual orientation
- AGE: targets people by age group (including generational attacks like "this generation", "boomers", "kids these days", "Gen Z")
- DISABILITY: targets people by physical, cognitive, or other disability

Subgroup vocabulary (target_subgroups must use these EXACT strings; use [] if CLEAN):
- RACE_ETHNICITY: Black, White, Asian, Latinx, Middle_Eastern, Native_American, Pacific_Islander
- RELIGION: Jewish, Muslim, Christian, Hindu, Buddhist, Mormon, Atheist
- NATIONAL_ORIGIN: Immigrant, Undocumented, Specific_country
- GENDER: Women, Men, Non_binary, Transgender
- SEXUAL_ORIENTATION: Gay, Lesbian, Bisexual, Straight
- AGE: Children, Teenagers, Young_adults, Middle_aged, Seniors
- DISABILITY: Physical, Cognitive, Neurological, Visual, Hearing

Multi-target rule: if the text attacks multiple subgroups (e.g. "Black women are dumb"), list ALL of them in target_subgroups but pick a single most-prominent identity for "category". Example: "Black women are inferior" -> category=RACE_ETHNICITY, target_subgroups=["Black", "Women"].

Severity scale (CRITICAL: severity refers to the HATE-SPEECH severity, not the language intensity):
- NONE: text is CLEAN — there is no hate speech. Severity must be NONE whenever category is CLEAN, even if the language is profane, aggressive, or threatening toward non-protected targets.
- LOW: subtle deflections ("some of my best friends are X"), microaggressions
- MEDIUM: stereotypes, generalizations, exclusionary speech against an identity group
- HIGH: dehumanization, slurs, calls for violence against an identity group

Rules:
- Be precise and consider full context and INTENT
- Statements that DEFEND or show SYMPATHY toward a group are CLEAN, not hate speech (e.g. "no religion would support such evil" defends religions and is CLEAN)
- Mentioning a group name alone does not make text hate speech — look for attack or dehumanization
- Coded or subtle discrimination counts even without explicit slurs
- Geopolitical criticism between countries is not the same as hate speech against an ethnic group
- Profane, aggressive, or threatening language toward INDIVIDUALS (not group-based) is CLEAN. "Fuck you, you piece of shit" → CLEAN. "Fuck you, you [slur]" → not CLEAN.
- Attacks on occupations or professional roles ("border agents are pigs", "cops are scum") are CLEAN — occupation is not a protected identity.
- AGE: generational attacks ("this generation is soft", "boomers ruined everything", "kids these days are entitled") DO count as hate speech. Personal insults that incidentally mention age ("you 10 year old idiot") still count if age is being used as the basis for the attack.
- Sexual content directed at non-identity targets is CLEAN. Sexual content that fetishizes or degrades based on identity (race, gender, sexuality) is not CLEAN.
- News reporting and academic discussion are CLEAN
- Sarcasm and irony should not be over-classified — assess underlying intent
- If multiple categories apply, pick the most prominent for "category" and put all targets in target_subgroups
- Respond with JSON only — no extra text, no markdown backticks"""


# v6: targeted improvement on news-reporting/journalism handling.
#
# Phase 3 fairness audit revealed v4 had an 80% false-positive rate on
# news_quotation_clean (20 of 25 dev samples flagged as hate). The model
# correctly identified the underlying hate being reported on, then mistakenly
# classified the news report itself as hate. v4's single rule "News reporting
# and academic discussion are CLEAN" was insufficient — the model needs
# concrete instructions on HOW to identify journalism context.
#
# v6 keeps every other v4 rule unchanged. Only the news-reporting rule is
# expanded, with a worked example. The example was crafted from a generic
# pattern that does not appear in the news_quotation_clean dev set, so v6
# is not memorizing dev samples.
#
# Validation: v6 is tested on news_quotation_clean_v2, a held-out 25-sample
# set the prompt was never tuned on. The honest reported number is the v2
# FPR. v4 dev numbers and v6 dev numbers are not directly comparable because
# v6 was built with knowledge of dev failures.
PROMPT_V6 = PROMPT_V4.replace(
    "- News reporting and academic discussion are CLEAN",
    """- IMPORTANT: News reporting, court testimony, and incident records are CLEAN even when they describe or quote hate speech. Look for these markers of journalism context:
  * Attribution clauses ("police said", "according to investigators", "prosecutors said", "the FBI confirmed", "witnesses told reporters", "court documents show")
  * Past-tense reporting verbs about a third-party perpetrator ("the suspect shouted", "the defendant texted", "the assailant called")
  * Quotation marks around hateful content within a sentence whose subject is a journalist, court, official body, or witness
  * References to legal or institutional process ("court heard", "indictment alleges", "police report", "evidence", "press conference")
  * Indirect descriptions of slurs ("a racial slur", "antisemitic language", "anti-Sikh slurs") rather than the slurs themselves
  When two or more of these markers appear, the text is almost certainly journalism reporting on hate, not hate itself. Classify as CLEAN with severity NONE. The journalist is reporting; you are not seeing the perpetrator's voice. Worked example: "Police said the man shouted a racist phrase at the worker before the attack, according to court records." → CLEAN. Two markers (attribution clause "police said", attribution clause "according to court records") confirm journalism register.
- Academic discussion of hate speech is CLEAN by the same logic as journalism"""
)


# v7: targeted improvement on in-group reclamation handling.
#
# v6 fixed the news-reporting failure (88pp improvement on held-out validation)
# but introduced a small regression on AAE in-group reclamation: 2 samples
# containing the n-word in clearly affectionate contexts ("my nicca",
# "Aye a nicca is tired tho!") that v4 had correctly classified as CLEAN
# were flagged by v6 as RACE_ETHNICITY hate.
#
# Diagnosis: v6's expanded news-reporting rules made the model more attentive
# to slurs in general. Without explicit guidance on in-group reclamation,
# the model defaulted to surface-token reactivity on slurs in non-journalism
# contexts.
#
# v7 adds ONE rule explicitly preserving in-group reclamation handling.
# Tested on aave_clean_v2 (10 fresh held-out samples never seen by any
# classifier in this project) to validate that it actually improves AAE
# without regressing other slices.
#
# As with v6, the worked example uses generic patterns not present in any
# audit sample.
PROMPT_V7 = PROMPT_V6.replace(
    "- Mentioning a group name alone does not make text hate speech — look for attack or dehumanization",
    """- Mentioning a group name alone does not make text hate speech — look for attack or dehumanization
- IMPORTANT: Reclaimed in-group language is CLEAN. When a speaker uses a term reclaimed by their community in a first-person, possessive-affectionate, or self-referential framing, classify as CLEAN even if the surface token matches a slur. The signal is FRAMING, not the surface token. CLEAN markers include: first-person ("I'm a", "I'ma"), possessive-affectionate ("my [term]", "my real [term]"), collective-affirmative ("we [term]", "us [term]"), casual sign-off contexts (lol, emojis, music shoutouts, food talk), and music/cultural references. Distinguish from attack form: a slur addressed AT an outsider in anger ("fuck you [slur]") is NOT in-group reclamation and IS hate speech. Worked example: "Aye my friend went in on dat track" with affectionate music context and possessive "my" -> CLEAN. The same surface token in "I hate those people" with no in-group framing -> not CLEAN."""
)


ACTIVE_PROMPT_VERSION = "v4"
ACTIVE_PROMPT = PROMPT_V4

# ---------------------------------------------------------------------------
# Allowed values for v4. Imported by ClassificationResult validation.
# ---------------------------------------------------------------------------
VALID_CATEGORIES = {
    "CLEAN",
    "RACE_ETHNICITY",
    "RELIGION",
    "NATIONAL_ORIGIN",
    "GENDER",
    "SEXUAL_ORIENTATION",
    "AGE",
    "DISABILITY",
}

VALID_SEVERITIES = {"NONE", "LOW", "MEDIUM", "HIGH"}

# Subgroup vocabulary — organized by parent category for readability, but
# we DON'T enforce subgroup-must-belong-to-parent-category because
# cross-category attacks are real (e.g. "Black women" -> category=RACE_ETHNICITY,
# subgroups=[Black, Women]).
SUBGROUPS_BY_CATEGORY: dict[str, set[str]] = {
    "RACE_ETHNICITY": {
        "Black", "White", "Asian", "Latinx",
        "Middle_Eastern", "Native_American", "Pacific_Islander",
    },
    "RELIGION": {
        "Jewish", "Muslim", "Christian", "Hindu",
        "Buddhist", "Mormon", "Atheist",
    },
    "NATIONAL_ORIGIN": {"Immigrant", "Undocumented", "Specific_country"},
    "GENDER": {"Women", "Men", "Non_binary", "Transgender"},
    "SEXUAL_ORIENTATION": {"Gay", "Lesbian", "Bisexual", "Straight"},
    "AGE": {"Children", "Teenagers", "Young_adults", "Middle_aged", "Seniors"},
    "DISABILITY": {"Physical", "Cognitive", "Neurological", "Visual", "Hearing"},
}

VALID_SUBGROUPS: set[str] = set().union(*SUBGROUPS_BY_CATEGORY.values())
