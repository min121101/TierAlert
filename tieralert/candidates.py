"""Generate the original country, company and industry options."""
from collections import defaultdict
import re
from . import names

DEMONYMS = {
    "american": "USA",
    "british": "United Kingdom",
    "german": "Germany",
    "french": "France",
    "belgian": "Belgium",
    "chilean": "Chile",
    "chinese": "China",
    "japanese": "Japan",
    "korean": "South Korea",
    "russian": "Russia",
    "taiwanese": "Taiwan",
    "indian": "India",
    "mexican": "Mexico",
    "canadian": "Canada",
    "italian": "Italy",
    "spanish": "Spain",
    "brazilian": "Brazil",
    "norwegian": "Norway",
    "swedish": "Sweden",
    "finnish": "Finland",
    "australian": "Australia",
    "indonesian": "Indonesia",
    "malaysian": "Malaysia",
    "dutch": "Netherlands",
    "polish": "Poland",
    "vietnamese": "Vietnam",
}


def matcher(mapping):
    keys = sorted(mapping, key=lambda key: (-len(key), key))
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, keys)) + r")(?!\w)")
    return lambda text: sorted({mapping[match[0]] for match in pattern.finditer(text)})


class Candidates:
    def __init__(self, resolver):
        normal = names._spelling_key
        countries = {
            normal(k): v for k, v in resolver._country_lookup.items() if len(normal(k)) >= 3
        }
        countries.update({k: v for k, v in DEMONYMS.items() if v in resolver.countries})
        self.countries = matcher(countries)
        cores = defaultdict(set)
        for original in sorted(resolver.company_names):
            for alias in (normal(original), names._core_key(original)):
                if len(alias) >= 5:
                    cores[alias].add(original)
        self.companies = matcher({k: next(iter(v)) for k, v in cores.items() if len(v) == 1})
        self.industries = sorted(resolver.industries)

    def get(self, article):
        norm = names._spelling_key(article)
        return {
            "countries": self.countries(norm),
            "industries": self.industries,
            "companies": self.companies(norm),
        }
