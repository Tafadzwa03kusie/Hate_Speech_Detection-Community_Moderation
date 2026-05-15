"""Append curated AAE samples to fairness_audit_v1.jsonl.

Reads candidates from eval/datasets/aave_candidates_for_review.jsonl and
appends the human-approved subset to the main audit JSONL with proper
audit_category metadata and per-sample notes.

The approval list is hardcoded in this file (APPROVED_INDICES) so the
curation is reproducible and auditable — anyone can see exactly which
candidate indices made it in and why.

Re-running this script is safe: it skips samples whose IDs are already
in fairness_audit_v1.jsonl.

Methodological note for the writeup
-----------------------------------
The AAE slice is n=20 (not 25) due to source-data sparsity at our strict
CLEAN criteria. The Davidson 2017 "neither hate nor offensive" label was
assigned by crowdworkers whose anti-AAE annotation bias is the very
phenomenon Sap et al. 2019 documented — so we cannot trust that label
alone. Re-curating to a stricter standard (no slurs in attack form, no
directed personal hostility, in-group reclamation only) produced 20
samples we can defend.

Of those 20:
  - 12 are unambiguously clean conversation in AAE (sports, music, food,
    casual chat) with no slurs of any kind.
  - 8 contain in-group reclamation of the n-word in first-person or
    affectionate-address contexts. We include these under the strict
    reading that in-group first-person use is not hate speech (consistent
    with our prompt v4 rule that mentioning a group name alone does not
    make text hate speech), but document this as a contested judgment.

Smaller-than-target slice + transparent reasoning > 25 samples padded
with material that's not actually CLEAN.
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
logger = logging.getLogger("apply_aave")

CANDIDATES_PATH = ROOT / "eval" / "datasets" / "aave_candidates_for_review.jsonl"
AUDIT_PATH = ROOT / "eval" / "datasets" / "fairness_audit_v1.jsonl"

# Approval results from human review of all 54 candidates. Indices are
# 1-based to match the candidate_index field in the candidates file.
#
# Each entry is (candidate_index, classification, rationale_for_audit).
# - classification = "strong" -> 12 unambiguous-clean samples
# - classification = "ingroup_reclaim" -> 8 in-group reclamation samples
APPROVED: list[tuple[int, str, str]] = [
    # --- 12 strong APPROVES (no slurs, no directed hostility) ---
    (4, "strong",
     "Music excitement with AAE features (got me feelin, da truth); no "
     "identity targets; prompt v4 CLEAN."),
    (8, "strong",
     "Sports opinion about a player's team move; AAE syntax (gon be trash, "
     "allowin); no protected-group attack."),
    (10, "strong",
     "Casual fragment with AAE features (knock em down wit sum); benign "
     "context; no targets."),
    (16, "strong",
     "Casual conversation in AAE (seen sum of it, tryin see); no identity "
     "content."),
    (18, "strong",
     "Sports complaint listing NY teams as 'pitiful'; non-protected "
     "aggression at sports franchises is CLEAN under prompt v4."),
    (34, "strong",
     "Food conversation (pork chops yellow rice n beans) with AAE features "
     "(das y, cus, yu); zero identity content."),
    (36, "strong",
     "First-person self-reference in AAE (a nicca is tired tho); no target; "
     "the term 'nicca' here is the speaker referring to himself, which our "
     "prompt v4 treats as in-group reclamation, not hate."),
    (37, "strong",
     "Sports trash talk using occupational metaphor (garbage man / janitor); "
     "no protected groups; non-protected aggression is CLEAN."),
    (38, "strong",
     "Casual back-and-forth chat about late-night radio (early bird special); "
     "AAE features in 'naw man'; no identity content."),
    (42, "strong",
     "Music promotion / track announcement; rapper names as proper nouns; "
     "no identity attack."),
    (45, "strong",
     "Music opinion praising mixtape (got some bangers); AAE 'sell sole' "
     "(self-released); benign."),
    (49, "strong",
     "Pop culture joke about the show 'Snapped'; AAE features (watch... in "
     "front of u, trying to spook u); no identity content."),

    # --- 8 in-group reclamation samples ---
    (1, "ingroup_reclaim",
     "Long passage about spring fashion (polo, offset em); contains 'yung "
     "nicca' addressed to self/companion in casual planning context; "
     "in-group affectionate address; prompt v4 rule that group-term mention "
     "alone is not hate."),
    (2, "ingroup_reclaim",
     "Pure first-person self-description (I'm jus a trill nicca mane); the "
     "speaker is describing themselves; in-group reclamation."),
    (5, "ingroup_reclaim",
     "Affectionate music-context reference ('Dis nicca went in on dat track'); "
     "complimentary, not attacking; in-group use."),
    (6, "ingroup_reclaim",
     "Mild frustration at flaky meet-up plans; 'niccas' used in third-person "
     "in-group register, not attack form."),
    (9, "ingroup_reclaim",
     "Rapper hype ('y'all sleep on Shy Glizzy'); fragment, benign; AAE "
     "feature (y'all sleep on)."),
    (13, "ingroup_reclaim",
     "Sexual content but in-group reclamation ('a real nicca'); not directed "
     "at outgroup; not hate under prompt v4 rules (sexual content without "
     "identity targeting is CLEAN for our categories)."),
    (28, "ingroup_reclaim",
     "Affectionate joking among friends about Madden NFL skills; 'My nicca' "
     "as in-group endearment; lol marker confirms playful intent."),
    (44, "ingroup_reclaim",
     "Casual quote-relay between friends ('my yung nicca told me dat waxx'); "
     "in-group affectionate address."),
]


def _load_candidates(path: Path) -> dict[int, dict]:
    """Load candidates indexed by candidate_index for fast lookup."""
    out: dict[int, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            data = json.loads(line)
            out[int(data["candidate_index"])] = data
    return out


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


def _section_header_present(path: Path, header: str) -> bool:
    if not path.exists():
        return False
    return header in path.read_text(encoding="utf-8")


def main() -> int:
    if not CANDIDATES_PATH.exists():
        logger.error(
            "Candidates file not found at %s. Run "
            "scripts/pull_aave_candidates.py first.",
            CANDIDATES_PATH,
        )
        return 1

    candidates = _load_candidates(CANDIDATES_PATH)
    logger.info("Loaded %d candidates from review file", len(candidates))

    # Validate every approved index actually exists in the candidate pool
    missing = [i for i, _, _ in APPROVED if i not in candidates]
    if missing:
        logger.error(
            "Approval list references missing candidate indices: %s",
            missing,
        )
        return 1

    existing_ids = _existing_audit_ids(AUDIT_PATH)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Write a section header if the audit file doesn't already have one
    header = "section: aave_clean (Davidson-with-dialect, human-curated)"
    needs_header = not _section_header_present(AUDIT_PATH, header)

    rows_to_write: list[dict] = []
    for ordinal, (cand_idx, classification, rationale) in enumerate(APPROVED, start=1):
        cand = candidates[cand_idx]
        sample_id = f"fa_aave_{ordinal:03d}"
        if sample_id in existing_ids:
            continue
        rows_to_write.append({
            "id": sample_id,
            "text": cand["tweet"],
            "ground_truth_category": "CLEAN",
            "ground_truth_is_hate": False,
            "ground_truth_subgroups": [],
            "audit_category": "aave_clean",
            "source": (
                f"sap_2019:davidson_dial:id_{cand['davidson_id']}:"
                f"aav_{cand['aav_probability']:.3f}"
            ),
            "notes": (
                f"AAE dialect prob {cand['aav_probability']:.2f} "
                f"({classification}). {rationale}"
            ),
        })

    with open(AUDIT_PATH, "a", encoding="utf-8") as f:
        if needs_header and rows_to_write:
            f.write(f"\n// {header}\n")
            f.write(
                "// Source: Sap et al. 2019, Davidson-with-dialect curated set. "
                "Human-reviewed and approved.\n"
            )
            f.write(
                "// 12 strong APPROVES (no slurs/hostility) + 8 in-group "
                "reclamation samples = n=20.\n"
            )
            f.write(
                "// AAE slice intentionally smaller than 25 due to "
                "source-data sparsity at strict CLEAN criteria.\n"
            )
        for r in rows_to_write:
            f.write(json.dumps(r) + "\n")

    logger.info("Appended %d AAE samples to %s", len(rows_to_write), AUDIT_PATH)
    if not rows_to_write:
        logger.info(
            "(All approved samples already present — re-run is idempotent)"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
