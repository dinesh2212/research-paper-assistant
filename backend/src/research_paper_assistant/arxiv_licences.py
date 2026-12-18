"""Read the rights link for an arXiv article and check the demo's licence allowlist."""

import re
from html.parser import HTMLParser

_RIGHTS_URL = re.compile(
    r"https?://(creativecommons\.org/[a-z/.\-0-9]+|arxiv\.org/licenses/[a-z/.\-0-9]+)"
)
_REDISTRIBUTABLE = re.compile(
    r"creativecommons\.org/(licenses/(by|by-sa)/\d\.\d|publicdomain/zero/1\.0)/?"
)


class _RightsLink(HTMLParser):
    licence = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a" or self.licence:
            return
        attributes = dict(attrs)
        if attributes.get("title") != "Rights to this article":
            return
        href = _RIGHTS_URL.fullmatch(attributes.get("href") or "")
        if href:
            self.licence = href.group(1).rstrip("/") + "/"


def article_licence(html: str) -> str:
    """Return the article's rights link without its scheme, or an empty string."""
    parser = _RightsLink()
    parser.feed(html)
    return parser.licence


def is_redistributable(licence: str) -> bool:
    return _REDISTRIBUTABLE.fullmatch(licence) is not None
