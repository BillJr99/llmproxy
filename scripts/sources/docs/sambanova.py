"""Parse the SambaCloud Free Tier table, which publishes RPM, RPD and TPD."""

from __future__ import annotations

from ..base import Evidence
from .base import DocsScraperBase, _bs, _evidence

URL = "https://docs.sambanova.ai/docs/en/models/rate-limits"
_LIMITS = {"RPM": "requests_per_minute", "RPD": "requests_per_day", "TPD": "tokens_per_day"}


class SambaNovaDocs(DocsScraperBase):
    name = "sambanova-docs"
    url = URL
    provider_key = "sambanova"

    def parse(self, html: str) -> list[Evidence]:
        out: list[Evidence] = []
        for table in _bs(html).find_all("table"):
            headers = [cell.get_text(strip=True).upper() for cell in table.find_all("th")]
            # The Developer Tier table has no TPD column.
            if "MODEL ID" not in headers or not _LIMITS.keys() <= set(headers):
                continue
            for row in table.find_all("tr"):
                cells = [cell.get_text(strip=True) for cell in row.find_all("td")]
                if len(cells) != len(headers):
                    continue
                model = cells[headers.index("MODEL ID")]
                try:
                    limits = {
                        key: int(cells[headers.index(column)].replace(",", ""))
                        for column, key in _LIMITS.items()
                    }
                except ValueError:
                    continue
                if model and all(value > 0 for value in limits.values()):
                    out.append(_evidence(
                        provider="sambanova",
                        model=model,
                        source=self.name,
                        url=self.url,
                        is_free=True,
                        limits=limits,
                    ))
        return out
