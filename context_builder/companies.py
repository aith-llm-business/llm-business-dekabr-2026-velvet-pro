"""Определение компании по ИНН или названию из запроса."""
import re
from difflib import SequenceMatcher

from .text import stem, tokens

_LEGAL = {"ооо", "ао", "пао", "ип"}
_WEIGHTS = (2, 4, 10, 3, 5, 9, 4, 6, 8)


def valid_inn(inn):
    """Контрольная сумма ИНН юридического лица (10 цифр)."""
    if not re.fullmatch(r"\d{10}", inn):
        return False
    return sum(int(d) * w for d, w in zip(inn, _WEIGHTS)) % 11 % 10 == int(inn[9])


def _same(a, b):
    return a == b or (min(len(a), len(b)) >= 5 and SequenceMatcher(None, a, b).ratio() >= 0.85)


class CompanyResolver:
    def __init__(self, companies):
        self.companies = companies
        self._names = {c["inn"]: [stem(t) for t in tokens(c["name"]) if t not in _LEGAL] for c in companies}

    def _positions(self, inn, words):
        """Позиции слов названия в запросе; None, если нашлись не все."""
        found = []
        for part in self._names[inn]:
            hit = next((i for i, w in enumerate(words) if i not in found and _same(part, w)), None)
            if hit is None:
                return None
            found.append(hit)
        return frozenset(found)

    def resolve(self, query):
        """Возвращает (status, компании, пояснение, слова запроса о компании)."""
        raw = tokens(query)
        words = [stem(t) for t in raw]
        numbers = re.findall(r"инн\D{0,3}(\d+)", query.lower()) or re.findall(r"\b\d{10}\b", query)
        if any(not valid_inn(n) for n in numbers):
            return "invalid_input", [], "ИНН не прошёл проверку контрольной суммы", set()

        hits = {c["inn"]: p for c in self.companies if (p := self._positions(c["inn"], words))}
        # «Северный Профиль Сервис» точнее, чем входящий в него «Северный Профиль».
        hits = {i: p for i, p in hits.items() if not any(p < other for other in hits.values())}
        by_name = [c for c in self.companies if c["inn"] in hits]
        used = {raw[i] for p in hits.values() for i in p} | set(numbers)

        if numbers:
            by_inn = [c for c in self.companies if c["inn"] in numbers]
            if len(by_inn) < len(set(numbers)):
                return "not_found", [], "ИНН отсутствует в справочнике", used
            if len(by_inn) == 1 and (not by_name or by_inn[0] in by_name):
                return "ok", by_inn, "Компания найдена по ИНН", used
            found = [c for c in self.companies if c in by_inn or c in by_name]
            return "ambiguous", found, "ИНН и название указывают на разные компании", used

        if not by_name:
            return "not_found", [], "Компания не названа или отсутствует в справочнике", used
        if len(by_name) > 1:
            # Город различает тёзок; сравниваем начало слова: «казанский» — «Казань».
            def in_city(c):
                root = c["city"].lower()[:5]
                return any(t.startswith(root) for t in raw)

            same_name = len({c["name"] for c in by_name}) == 1
            local = [c for c in by_name if in_city(c)] if same_name else []
            if len(local) != 1:
                return "ambiguous", by_name, "Под запрос подходит несколько компаний, уточните ИНН", used
            by_name = local
            used |= {t for t in raw if t.startswith(local[0]["city"].lower()[:5])}
        return "ok", by_name, "Компания найдена по названию", used
