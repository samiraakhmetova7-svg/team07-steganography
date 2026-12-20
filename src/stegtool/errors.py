"""Exception hierarchy for stegtool.

All errors raised on purpose by the library derive from StegToolError so the
CLI can catch them in one place and print a short message instead of a stack
trace (secure error handling: no internal details leak to the user).
"""


class StegToolError(Exception):
    """Base class for all expected errors."""


class InvalidImageError(StegToolError):
    """The input file is not a usable image (wrong type, too large, corrupt)."""


class CapacityError(StegToolError):
    """The message does not fit into the cover image."""


class ExtractionError(StegToolError):
    """Extraction failed.

    The message is deliberately generic: "no hidden data", "wrong password" and
    "image was modified" must look the same to an attacker, so the tool does not
    act as an oracle that confirms whether a message exists.
    """

    GENERIC = (
        "Extraction failed: no hidden message was found, the password is wrong, "
        "or the image has been modified."
    )

    def __init__(self, detail: str = ""):
        super().__init__(self.GENERIC)
        self.detail = detail  # kept for --verbose / unit tests only
