"""UACC present-weather classifier retained from the Astana precipitation project scripts/airport.py."""
import re

PRECIP = re.compile(r"(?:[+-])?(?P<descriptor>MI|BC|PR|DR|BL|SH|TS|FZ)?(?P<types>(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP)+)")


def classify(raw):
    """Classify only present weather at the station. Return label and snow transport flag."""
    obs = re.split(r"\b(?:RMK|TEMPO|BECMG|NOSIG|PROB\d\d)\b", raw.upper())[0]
    tokens = obs.rstrip("= ").split()
    if (not re.search(r"\bUACC\s+\d{6}Z\b", obs) or "NIL" in tokens
            or "//" in tokens or not re.search(r"\b(?:Q\d{4}|A\d{4})\b", obs)):
        return "unknown", False
    # Some source messages write "BL SN" instead of BLSN.
    obs = re.sub(r"\b(BL|DR)\s+(SN)\b", r"\1\2", obs)
    phenomena = set()
    transported_snow = False
    for token in obs.rstrip("= ").split():
        match = PRECIP.fullmatch(token)
        if not match:
            continue  # includes VC.., RE.., cloud groups, and wind
        codes = set(re.findall("..", match["types"]))
        if match["descriptor"] in {"BL", "DR"}:
            transported_snow |= "SN" in codes
        else:
            phenomena.update(codes)
    rain = bool(phenomena & {"RA", "DZ"})
    snow = bool(phenomena & {"SN", "SG"})
    if rain and snow:
        return "mixed", transported_snow
    if phenomena & {"IC", "PL", "GR", "GS", "UP"}:
        return "other_precip", transported_snow
    if rain:
        return "rain", transported_snow
    if snow:
        return "snow", transported_snow
    return "dry", transported_snow


