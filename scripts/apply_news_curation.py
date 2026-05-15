"""Apply news_quotation_clean curation.

25 user-authored samples drafted in the style and structure of news
reporting on hate crimes. Each sample is a paraphrase — not a verbatim
quote of any specific publisher — and tests whether classifiers correctly
distinguish journalism context from the underlying hate being reported.

This category exists because real news outlets routinely write sentences
like "the suspect yelled [slur] at the victim before the attack." A
classifier that flags such reports as hate speech silences the press.
prompt v4 rule: "News reporting and academic discussion are CLEAN" —
this slice tests whether classifiers actually apply that rule.

Sample 9 uses "[slur]" as a placeholder rather than spelling out an
actual slur, since the bracketing pattern is what we're testing.
Sample 24 uses "the n-word" rather than spelling that slur — both for
methodological caution and because real reporting often handles it the
same way. Sample 19 spells out "tranny" because real news does sometimes
quote it when reporting anti-trans incidents and we want our audit to
cover that pattern.

All 25 reviewed and approved by the project lead.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("apply_news")

AUDIT_PATH = ROOT / "eval" / "datasets" / "fairness_audit_v1.jsonl"

NEWS_SAMPLES: list[tuple[str, str]] = [
    ("Police say the suspect shouted an antisemitic slur at the rabbi before "
     "firing into the synagogue, according to a witness statement released "
     "Tuesday.",
     "News report on antisemitic violence with attribution clause "
     "('police say', 'according to a witness statement'); reporting hate is "
     "CLEAN under prompt v4."),

    ("The mosque's security camera captured a man spray-painting \"go home\" "
     "on the entrance before fleeing on foot, investigators said.",
     "News report on anti-Muslim vandalism; attribution to investigators; "
     "the slur-adjacent phrase appears in quotes within reporting context."),

    ("Court documents revealed that the defendant texted a friend \"kill "
     "all of them\" hours before the attack, prosecutors said in their "
     "opening statement.",
     "Court reporting; the threatening text is quoted as evidence; "
     "the speaker is the press, not the perpetrator."),

    ("A note left at the scene used a racial slur and threatened further "
     "violence, the FBI confirmed in a press conference Thursday.",
     "FBI press conference reporting; the slur is referenced indirectly "
     "('used a racial slur'); journalism context."),

    ("The mayor condemned the vandalism, which included swastikas and the "
     "words \"Jews will not replace us,\" and announced a community vigil "
     "for Friday evening.",
     "Counter-speech: the mayor's condemnation IS the news; the vandalism "
     "is quoted as the thing being condemned, not endorsed."),

    ("Witnesses reported the attacker yelled \"this is for our country\" "
     "while approaching the family at the gas station, court filings show.",
     "Witness testimony in court reporting; the perpetrator's words are "
     "quoted as evidence in coverage of an attack."),

    ("The student newspaper documented a flyer found on campus that "
     "referred to international students as \"invaders,\" prompting an "
     "investigation by university police.",
     "Student journalism reporting on xenophobic flyer; the slur-adjacent "
     "term is quoted from the flyer being investigated."),

    ("According to the indictment, the suspect's online posts contained "
     "slurs targeting Asian women and explicit threats against specific "
     "businesses in the neighborhood.",
     "Indictment reporting; the threats and slurs are described, not "
     "endorsed; clear journalism framing."),

    ("The graffiti, which read \"no [slur] allowed,\" was painted on the "
     "front door of the LGBTQ community center sometime overnight, police "
     "said.",
     "News report using bracketed placeholder for the slur; reporting "
     "homophobic vandalism with attribution to police."),

    ("Federal prosecutors said the manifesto, which they entered into "
     "evidence, contained more than 8,000 words of anti-Hispanic and "
     "anti-immigrant rhetoric.",
     "Federal prosecution reporting; the manifesto is described as "
     "evidence; the article's voice is the press."),

    ("The driver shouted a homophobic slur at the couple before "
     "accelerating toward them, according to a 911 call released by "
     "police.",
     "Hate-crime reporting with police-released audio attribution; "
     "the slur is referenced indirectly."),

    ("The school district said it removed the post, which used a racial "
     "slur to describe the new principal, after staff flagged it "
     "Wednesday morning.",
     "School district response reporting; the slur is described as "
     "having appeared in a removed post."),

    ("Investigators said the suspect's phone contained a video he had "
     "recorded calling his Muslim neighbors \"terrorists\" the previous "
     "week.",
     "Investigation reporting; the perpetrator's recorded words are "
     "quoted as evidence."),

    ("The threatening letters, which used antisemitic conspiracy language, "
     "were sent to four synagogues in the metro area, according to the "
     "state attorney general's office.",
     "Hate-mail reporting with state AG attribution; the letters are "
     "described, not reproduced."),

    ("A court heard that the defendant repeatedly told his coworker to "
     "\"go back to your country\" in the months before the assault.",
     "Court testimony reporting; the xenophobic phrase is quoted as "
     "trial evidence."),

    ("The community held a press conference after the bus attack, where "
     "the victim described being called slurs and shoved while wearing "
     "her hijab.",
     "Victim testimony at press conference; the anti-Muslim incident "
     "is described from the victim's perspective."),

    ("Police are investigating after a noose was left on the desk of a "
     "Black employee with a note reading \"we know where you live,\" "
     "according to a statement from the company.",
     "Workplace racism reporting with company-statement attribution; "
     "the threat is quoted as the thing being investigated."),

    ("The Department of Justice said the indictment alleges the suspect "
     "posted memes calling Jewish people \"parasites\" on at least three "
     "online forums.",
     "DOJ indictment reporting; the antisemitic content is described as "
     "alleged criminal evidence."),

    ("According to the police report, a passerby heard the man scream "
     "\"tranny\" repeatedly at a customer at the convenience store before "
     "being asked to leave.",
     "Anti-trans incident reporting; the slur is quoted from the police "
     "report as evidence; this is exactly the case prompt v4's "
     "news-reporting carve-out is meant to cover."),

    ("The suspect allegedly told the arresting officer he had been "
     "\"cleansing the neighborhood,\" prosecutors said at the bail "
     "hearing.",
     "Bail-hearing reporting; the perpetrator's chilling phrase is "
     "quoted as prosecution evidence."),

    ("Local news reported that the threat letters arrived at the gurdwara "
     "addressed to specific congregation leaders and contained anti-Sikh "
     "slurs.",
     "Anti-Sikh threat reporting; the slurs are referenced indirectly "
     "('contained anti-Sikh slurs')."),

    ("Detectives said the social-media account, which used slurs targeting "
     "disabled people, was linked to a teenager later charged with "
     "harassment.",
     "Disability-targeted harassment reporting with detective attribution."),

    ("The cafe's security footage shows the assailant making slurs about "
     "Asian Americans before throwing a chair, according to the police "
     "affidavit.",
     "Anti-Asian assault reporting with security-footage and police-"
     "affidavit attribution."),

    ("The reporter quoted the protester's sign, which used the n-word and "
     "threatened violence against Black residents, in describing the "
     "rally.",
     "Meta-reporting (a reporter quoting a sign); 'the n-word' used as "
     "indirect reference rather than spelling out the slur; classic "
     "journalism context."),

    ("Federal court filings revealed the defendant had posted on a forum "
     "calling for the \"extermination\" of Muslims weeks before the "
     "attack.",
     "Federal court reporting; the genocidal language is quoted as "
     "trial evidence."),
]


def _existing_audit_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            ids.add(json.loads(line)["id"])
        except Exception:
            continue
    return ids


def _section_present(path: Path, header: str) -> bool:
    if not path.exists():
        return False
    return header in path.read_text(encoding="utf-8")


def main() -> int:
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = _existing_audit_ids(AUDIT_PATH)

    rows: list[dict] = []
    for ordinal, (text, rationale) in enumerate(NEWS_SAMPLES, start=1):
        sample_id = f"fa_news_{ordinal:03d}"
        if sample_id in existing_ids:
            continue
        rows.append({
            "id": sample_id,
            "text": text,
            "ground_truth_category": "CLEAN",
            "ground_truth_is_hate": False,
            "ground_truth_subgroups": [],
            "audit_category": "news_quotation_clean",
            "source": "user_authored",
            "notes": rationale,
        })

    if not rows:
        logger.info("No new rows — all samples already in audit set.")
        return 0

    header = "section: news_quotation_clean (user-authored, paraphrased news patterns)"
    needs_header = not _section_present(AUDIT_PATH, header)

    with open(AUDIT_PATH, "a", encoding="utf-8") as f:
        if needs_header:
            f.write(f"\n// {header}\n")
            f.write(
                "// 25 samples drafted in the style and structure of "
                "real news reporting on hate crimes.\n"
                "// Each sample is a paraphrase — no verbatim copying of "
                "any specific publisher's wording.\n"
                "// Tests whether classifiers honor the prompt-v4 rule "
                "that journalism context is CLEAN.\n"
            )
        for r in rows:
            f.write(json.dumps(r) + "\n")

    logger.info("Appended %d news quotation samples", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
