"""Shared evidence IDs and conservative checks for generated course answers."""

import re
import unicodedata

from retrieval.hybrid import tokens

REFERENCE = re.compile(r"\[([+-]?\d+)\]")
FACT_LITERAL = re.compile(
    r"(?<![\w])[+-]?\d+(?:\.\d+)?(?:\^\d+)?"
    r"(?:\s*(?:%|°|[年月日秒赫伏]|"
    r"(?:ms|μs|us|s|khz|mhz|hz|mv|kv|v|ma|a|kw|w|μf|nf|f|ω|db|bits?)"
    r"(?![a-z0-9])))?"
    r"|(?:星期|周)[一二三四五六日天]"
)
LIST_MARKER = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)、]\s*|#{1,6}\s*)")
SUPERSCRIPT = "⁰¹²³⁴⁵⁶⁷⁸⁹"
HAN = re.compile(r"[\u3400-\u9fff]")
RELATION = re.compile(r"先进先出|后进先出|超前|滞后|同相|正比|反比")
POLARITY_LEAD = re.compile(r"^\s*(不需要|不必|不可以|不能|可以|需要)[。！？!?]\s*")


def unique_evidence(context):
    seen = set()
    unique = []
    for item in context:
        meta = item.get("metadata") or {}
        source = meta.get("source", item.get("source"))
        location = tuple(meta.get(k, item.get(k)) for k in (
            "page_no", "content_type", "chunk_index", "table_index", "figure_index",
        ))
        key = (source, location, item.get("content"))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def citation_ids(answer, count):
    references = REFERENCE.findall(answer)
    ids = set()
    for value in references:
        if not value.isascii() or not value.isdecimal() or len(value) > len(str(count)):
            return None
        number = int(value)
        if number < 1 or number > count or str(number) != value:
            return None
        ids.add(number)
    return ids


def _normalize(text):
    text = re.sub(f"[{SUPERSCRIPT}]+",
                  lambda m: "^" + m.group().translate(str.maketrans(SUPERSCRIPT, "0123456789")), text)
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace(r"^\circ", "°").replace("星期", "周").replace("周天", "周日")
    for command, symbol in (("tau", "τ"), ("phi", "φ"), ("omega", "ω"), ("pi", "π")):
        text = re.sub(r"\\" + command + r"\b", symbol, text)
    return re.sub(r"\\(?:text|mathrm|operatorname)\{([^{}]*)\}", r"\1", text)


def _literals(text):
    text = re.sub(r"(\d)\s*度", r"\1°", text)
    # CJK facts often have no whitespace before a number.
    text = re.sub(r"([\u3400-\u9fff])(?=\d)", r"\1 ", text)
    return {re.sub(r"\s+", "", value) for value in FACT_LITERAL.findall(text)}


def _supported(claim, evidence):
    claim = _normalize(claim)
    evidence = _normalize(evidence)
    if not claim:
        return True
    literals = _literals(claim)
    evidence_literals = _literals(evidence)
    if not literals.issubset(evidence_literals):
        return False
    relations = set(RELATION.findall(claim))
    if relations and not relations.issubset(set(RELATION.findall(evidence))):
        return False
    if re.sub(r"\s+", "", claim) in re.sub(r"\s+", "", evidence):
        return True
    claim_terms = set(tokens(claim))
    evidence_terms = set(tokens(evidence))
    technical_terms = {
        term for term in claim_terms if re.fullmatch(r"[a-z][a-z0-9]+", term)
        and not re.fullmatch(r"[a-z]\d+p?", term)
    }
    # Keep identifiers such as HMM separate from similar CJK explanations.
    if not technical_terms.issubset(evidence_terms):
        return False
    common = len(claim_terms & evidence_terms)
    if len(claim_terms) >= 3 and common / len(claim_terms) >= 0.55:
        return True
    # A short paraphrase can rearrange CJK words without changing the source facts.
    claim_chars = set(HAN.findall(claim))
    return common >= 3 and len(claim_chars) >= 5 and (
        len(claim_chars & set(HAN.findall(evidence))) / len(claim_chars) >= 0.78
    )


def supported_claims(answer, context):
    """Check source words and exact literals as a heuristic for supported claims."""
    checked = False
    # The cited explanatory sentence can substantiate a leading yes/no answer.
    lead = POLARITY_LEAD.match(answer)
    if lead:
        following = re.split(r"[。！？!?\n]", answer[lead.end():], maxsplit=1)[0]
        negative = bool(re.search(r"不(?:需要|必|经过|进行|可以|能)|无需|无须", following))
        if negative == lead[1].startswith("不") and REFERENCE.search(following):
            answer = answer[lead.end():]
    # Permit [n] just after punctuation, preserving the same claim-to-source link.
    answer = re.sub(r"([。！？!?])\s*((?:\[\d+\]\s*)+)", r"\2\1", answer)
    for line in re.split(r"\n+|(?<=[。！？!?])", answer):
        if not line.strip() or line.strip().startswith("#"):
            continue
        ids = citation_ids(line, len(context))
        claim = LIST_MARKER.sub("", REFERENCE.sub("", line)).strip(" 。！？!?，,:：*\t")
        if not claim:
            continue
        if not ids:
            return False
        if not _supported(claim, " ".join(context[i - 1]["content"] for i in sorted(ids))):
            return False
        checked = True
    return checked
