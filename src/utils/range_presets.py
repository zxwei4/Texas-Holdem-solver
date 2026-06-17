RANGE_PRESETS = {
    "random": "*",

    # Very tight value-heavy range
    "tight": "88+,ATs+,KQs,AQo+",

    # Wider playable range
    "loose": "22+,A2s+,K9s+,QTs+,JTs,T9s,98s,87s,A9o+,KTo+,QJo",

    # Approximate button open range
    "btn_open": "22+,A2s+,K2s+,Q5s+,J7s+,T7s+,97s+,86s+,75s+,65s,A2o+,K8o+,Q9o+,J9o+,T9o",

    # Approximate big blind defend range
    "bb_defend": "22+,A2s+,K2s+,Q2s+,J5s+,T6s+,96s+,85s+,74s+,64s+,54s,A2o+,K7o+,Q8o+,J8o+,T8o+,98o",

    # Strong 3-bet style range
    "three_bet": "TT+,AQs+,A5s-A2s,KQs,AKo",

    # Value-heavy range
    "value": "JJ+,AKs,AQs,AKo,AQo",
}


def get_range_preset_names() -> list[str]:
    return list(RANGE_PRESETS.keys())


def resolve_range_preset(name_or_range: str) -> str:
    """
    If input is a preset name, return preset range string.
    Otherwise return the original custom range string.
    """
    key = name_or_range.strip().lower()

    return RANGE_PRESETS.get(key, name_or_range)