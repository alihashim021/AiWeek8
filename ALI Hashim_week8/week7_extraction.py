import re


class InformationExtractor:
    def __init__(self):
        self.date_patterns = (
            r'\b\d{4}-\d{2}-\d{2}\b',
            r'\b\d{1,2}/\d{1,2}/\d{2,4}\b',
            r'\b\d{1,2}-\d{1,2}-\d{2,4}\b',
        )
        self.amount_patterns = (
            r'\$\s?\d+(?:,\d{3})*(?:\.\d{2})?',
            r'\b\d+(?:,\d{3})*\.\d{2}\b',
        )

    def _unique_matches(self, patterns, text):
        matches = []
        for pattern in patterns:
            matches.extend(re.findall(pattern, text))
        return list(dict.fromkeys(matches))

    def dates(self, text):
        return self._unique_matches(self.date_patterns, text)

    def amounts(self, text):
        return self._unique_matches(self.amount_patterns, text)

    def entities(self, text):
        matches = re.findall(r'\b[A-Z][A-Za-z&]+(?:\s+[A-Z][A-Za-z&]+){0,3}\b', text)
        return list(dict.fromkeys(matches[:20]))


extractor = InformationExtractor()


def extract_dates(text):
    return extractor.dates(text)


def extract_amounts(text):
    return extractor.amounts(text)


def extract_entities(text):
    return extractor.entities(text)
