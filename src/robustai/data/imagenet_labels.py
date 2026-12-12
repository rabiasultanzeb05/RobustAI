# The 10 Imagenette classes: WordNet ID -> ImageNet-1k class index
IMAGENETTE_WNID_TO_INDEX = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}


def resolve_label(label, categories) -> int:
    """Turn an index, a WordNet ID or a class name into an ImageNet index."""
    s = str(label).strip()
    if s.isdigit():
        idx = int(s)
        if not 0 <= idx < len(categories):
            raise ValueError(f"Class index out of range: {idx}")
        return idx
    if s in IMAGENETTE_WNID_TO_INDEX:
        return IMAGENETTE_WNID_TO_INDEX[s]
    matches = [i for i, c in enumerate(categories) if c.lower() == s.lower()]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Unknown or ambiguous label: '{s}'")