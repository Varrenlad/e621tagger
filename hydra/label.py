from ._subcat import _SUBCATEGORY_MAP

__all__ = ("Label",)

COLOR_PREFIXES = (
    "black_",
    "blue_",
    "brown_",
    "green_",
    "grey_",
    "orange_",
    "pink_",
    "purple_",
    "red_",
    "tan_",
    "teal_",
    "white_",
    "yellow_",
    "dark_",
    "darkened_",
    "light_",
    "blonde_",
    "monotone_",
    "two_tone_",
    "countershad",
    "reverse_countershad",
    "multicolored_",
    "camo_",
    "cosmic_",
    "mottled_",
    "plaid_",
    "pride_color_",
    "rainbow_",
)

COLOR_EXCEPTIONS = (
    "_background",
    "_border",
    "_outline",
    "_bars",
    "_flag",
    "dark_room",
    "light_beam",
    "light_bulb",
    "rainbow_symbol",
    "tan_line",
)


def _resolve_subcategory(label: str, category: str) -> str | None:
    if category != "general":
        return None
    if label in _SUBCATEGORY_MAP:
        return _SUBCATEGORY_MAP[label]
    if label.startswith(COLOR_PREFIXES) and not label.endswith(COLOR_EXCEPTIONS):
        return "color"
    return None


class Label:
    __slots__ = ("label", "category", "subcategory")

    def __init__(self, label: str, category: str) -> None:
        self.label = label
        self.category = category
        self.subcategory = _resolve_subcategory(label, category)
