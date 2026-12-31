"""Legacy Nepali ASCII-font conversion helpers.

The mapping tables and post-rules are vendored from the MIT-licensed
``nepali-converter`` 0.1.1 package so PDF text that uses legacy font
encodings can be decoded without an extra runtime dependency.

Original project: https://github.com/nepalibhasha/nepali-fonts
See ``LICENSE`` in this directory for the full licence text.
"""

from .converter import convert
from .maps import FONT_MAPS, SUPPORTED_FONTS

__all__ = ["FONT_MAPS", "SUPPORTED_FONTS", "convert"]
