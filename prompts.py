"""Prompt wording variants for the 80 COCO categories.

Each variant is a different way of naming the same concept. A variant maps to
None when no clean form exists for that category, so the analysis always
compares a variant against the canonical name on the same (image, category) pairs.
"""

# Common alternative names. Only categories with a genuinely equivalent term are listed.
SYNONYMS = {
    "person": "human",
    "bicycle": "bike",
    "car": "automobile",
    "motorcycle": "motorbike",
    "airplane": "plane",
    "truck": "lorry",
    "boat": "watercraft",
    "traffic light": "stoplight",
    "fire hydrant": "fireplug",
    "cat": "feline",
    "dog": "canine",
    "cow": "cattle",
    "backpack": "rucksack",
    "handbag": "purse",
    "tie": "necktie",
    "suitcase": "luggage",
    "frisbee": "flying disc",
    "sports ball": "ball",
    "baseball glove": "baseball mitt",
    "tennis racket": "tennis racquet",
    "wine glass": "wineglass",
    "cup": "mug",
    "hot dog": "hotdog",
    "donut": "doughnut",
    "couch": "sofa",
    "potted plant": "houseplant",
    "dining table": "dinner table",
    "tv": "television",
    "laptop": "notebook computer",
    "mouse": "computer mouse",
    "remote": "remote control",
    "keyboard": "computer keyboard",
    "cell phone": "mobile phone",
    "microwave": "microwave oven",
    "sink": "washbasin",
    "refrigerator": "fridge",
    "teddy bear": "plush bear",
    "hair drier": "hair dryer",
}

# Irregular plurals; None means the name has no distinct plural form.
PLURAL_EXCEPTIONS = {
    "person": "people",
    "sheep": None,
    "skis": None,
    "scissors": None,
    "broccoli": None,
    "knife": "knives",
    "mouse": "mice",
}

ALREADY_PLURAL = {"skis", "scissors"}


def pluralize(name):
    if name in PLURAL_EXCEPTIONS:
        return PLURAL_EXCEPTIONS[name]
    if name.endswith(("s", "x", "ch", "sh")):
        return name + "es"
    return name + "s"


def with_article(name):
    if name in ALREADY_PLURAL:
        return "a pair of " + name
    return ("an " if name[0] in "aeiou" else "a ") + name


def make_typo(name):
    """Swap two adjacent interior letters of the longest word (deterministic)."""
    words = name.split(" ")
    idx = max(range(len(words)), key=lambda i: len(words[i]))
    w = words[idx]
    if len(w) < 4:
        return None
    i = len(w) // 2
    if w[i] == w[i - 1]:
        i += 1
        if i >= len(w) - 1:
            return None
    words[idx] = w[: i - 1] + w[i] + w[i - 1] + w[i + 1 :]
    return " ".join(words)


VARIANTS = ["canonical", "plural", "article", "upper", "sentence", "synonym", "typo"]


def make_variants(name):
    """Return {variant_name: prompt or None} for one COCO category name."""
    return {
        "canonical": name,
        "plural": pluralize(name),
        "article": with_article(name),
        "upper": name.upper(),
        "sentence": "the " + name + " in the image",
        "synonym": SYNONYMS.get(name),
        "typo": make_typo(name),
    }


if __name__ == "__main__":
    import sys

    for n in sys.argv[1:] or ["person", "dog", "skis", "wine glass", "tv", "elephant"]:
        print(n, make_variants(n))
