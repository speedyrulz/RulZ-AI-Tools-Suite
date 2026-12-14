"""Where the knowledge base for each model is weakest, so a test run can be aimed at the gap that teaches most."""
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime

from .knowledge import Knowledge

OLD_SOURCE_MONTHS = 6   # a source dated more than this many months before today counts as old
GAP_KINDS = ('guess', 'reported', 'disputed', 'old_source', 'no_measured', 'open_question')  # listing order


@dataclass
class Gap:
    kind: str    # "guess" | "reported" | "disputed" | "old_source" | "no_measured" | "open_question"
    key: str     # the setting key (guess/reported/disputed), the source id (old_source), "" otherwise
    text: str    # one plain-English line for the UI


@dataclass
class ModelGaps:
    model_id: str
    name: str
    gaps: list[Gap]
    counts: dict[str, int]      # kind -> number of gaps of that kind (every kind present, 0 when none)
    settings: int               # number of distinct setting keys looked at
    measured: int               # number of settings + facts with confidence MEAS
    newest_source: str | None   # newest source date as "YYYY-MM" (or "YYYY-MM-DD" as written), None when none parse


def _months_before(today: date, months: int) -> date:
    index = today.year * 12 + today.month - 1 - months
    year, month = divmod(index, 12)
    month += 1
    return date(year, month, min(today.day, monthrange(year, month)[1]))


def _parse_date(value) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        for form in ('%Y-%m-%d', '%Y-%m'):
            try:
                return datetime.strptime(value.strip(), form).date()
            except ValueError:
                pass
    return None


def _date_text(value) -> str:
    # The date as written when it is text, otherwise the ISO form of the date object.
    if isinstance(value, str):
        return value.strip()
    return _parse_date(value).isoformat()


def _setting_places(model) -> list[tuple[str, dict]]:
    places = [('base', getattr(model, 'base', None))]
    rules = getattr(model, 'adjust', None)
    for rule in rules if isinstance(rules, list) else []:
        places.append((f'rule {getattr(rule, "id", "?")}', getattr(rule, 'set', None)))
    return [(where, values) for where, values in places if isinstance(values, dict)]


def model_gaps(k: Knowledge, model_id: str, today: date) -> ModelGaps:
    model = k.models[model_id]
    found = {kind: [] for kind in GAP_KINDS}
    keys = set()
    measured = 0
    for where, values in _setting_places(model):
        for key, setting in values.items():
            keys.add(key)
            confidence = getattr(setting, 'confidence', None)
            if confidence == 'MEAS':
                measured += 1
            elif confidence == 'GUESS':
                found['guess'].append(Gap('guess', key, f'{key} ({where}): Guess, no evidence. A test run would settle it.'))
            elif confidence == 'REP':
                found['reported'].append(Gap('reported', key, f'{key} ({where}): one source only.'))
            elif confidence == 'DISP':
                found['disputed'].append(Gap('disputed', key, f'{key} ({where}): sources disagree.'))
    steps = getattr(model, 'steps', None)  # the step count is its own entry, beside base and the rules
    if isinstance(steps, dict) and steps.get('confidence'):
        keys.add('steps')
        confidence = steps.get('confidence')
        if confidence == 'MEAS':
            measured += 1
        elif confidence == 'GUESS':
            found['guess'].append(Gap('guess', 'steps', 'steps (step count): Guess, no evidence. A test run would settle it.'))
        elif confidence == 'REP':
            found['reported'].append(Gap('reported', 'steps', 'steps (step count): one source only.'))
        elif confidence == 'DISP':
            found['disputed'].append(Gap('disputed', 'steps', 'steps (step count): sources disagree.'))
    facts = getattr(model, 'facts', None)
    for fact in facts if isinstance(facts, list) else []:
        if isinstance(fact, dict) and fact.get('confidence') == 'MEAS':
            measured += 1
    cutoff = _months_before(today, OLD_SOURCE_MONTHS)
    sources = getattr(model, 'sources', None)
    newest = None  # (date, text) of the newest source whose date parses
    for source_id, source in sources.items() if isinstance(sources, dict) else []:
        if not isinstance(source, dict):
            continue
        when = _parse_date(source.get('date'))
        if when is None:
            continue
        text = _date_text(source.get('date'))
        if newest is None or when > newest[0]:
            newest = (when, text)
        if when < cutoff:
            where = source.get('where') or source_id
            found['old_source'].append(Gap('old_source', str(source_id),
                                           f'{where} ({text}) is more than {OLD_SOURCE_MONTHS} months old.'))
    if measured == 0:
        found['no_measured'].append(Gap('no_measured', '', 'Nothing on this model is measured in our own runs yet.'))
    questions = getattr(model, 'open_questions', None)
    for question in questions if isinstance(questions, list) else []:
        if isinstance(question, str) and question.strip():
            found['open_question'].append(Gap('open_question', '', question.strip()))
    gaps = [gap for kind in GAP_KINDS for gap in found[kind]]
    counts = {kind: len(found[kind]) for kind in GAP_KINDS}
    name = getattr(model, 'name', None)
    return ModelGaps(model_id, str(name) if name is not None else model_id, gaps, counts, len(keys), measured,
                     newest[1] if newest else None)


def all_gaps(k: Knowledge, today: date) -> list[ModelGaps]:
    result = [model_gaps(k, model_id, today) for model_id in k.models]
    result.sort(key=lambda m: (-(m.counts['guess'] + m.counts['reported']), m.name))
    return result
