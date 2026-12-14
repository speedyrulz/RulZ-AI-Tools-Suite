from rulz_optimizer.knowledge import validate, source_text
from rulz_optimizer.trainer_keys import KEYS
from rulz_optimizer.knowledge import Rule, Setting


def test_validate(knowledge):
    assert validate(knowledge, set(KEYS)) == []
    assert source_text(knowledge, 'krea2', 'test') == 'Test, 2026-10, 1 people'


def test_validation_errors(knowledge):
    model = knowledge.models['krea2']
    model.base['not_a_key'] = Setting('not_a_key', 1, 'why', 'BAD', ['missing'])
    model.adjust.append(Rule('bad', {'unknown_condition': 1}, {}, None))
    errors = ' '.join(validate(knowledge, set(KEYS)))
    assert all(s in errors for s in ('not_a_key', 'BAD', 'missing', 'unknown_condition'))


def _knowledge_dir(tmp_path, race_sides_yaml):
    """A copy of the test knowledge whose krea2 learning_rate is disputed and carries race_sides_yaml."""
    import shutil
    from pathlib import Path
    root = tmp_path / 'knowledge'
    shutil.copytree(Path(__file__).resolve().parent / 'fixtures' / 'knowledge', root)
    path = root / 'models' / 'krea2.yaml'
    text = path.read_text(encoding='utf-8')
    old = "  learning_rate: {value: 0.0001, why: Test rate, confidence: REP, sources: [test]}\n"
    assert text.count(old) == 1
    new = ("  learning_rate:\n    value: 0.0001\n    why: Test rate\n    confidence: DISP\n    sources: [test]\n"
           + race_sides_yaml)
    path.write_text(text.replace(old, new), encoding='utf-8')
    return root


def test_race_sides_load(tmp_path):
    from rulz_optimizer.knowledge import load
    k = load(_knowledge_dir(tmp_path, (
        "    race_sides:\n"
        "      - name: other\n"
        "        why: Another rate\n"
        "        set:\n"
        "          learning_rate: {value: 2.0e-4, source_alpha: 32, source_rank: 16}\n"
        "          lora_ema: {value: 0.99}\n")))
    entry = k.models['krea2'].base['learning_rate']
    (side,) = entry.race_sides
    assert (side.name, side.why, side.confidence, side.sources) == ('other', 'Another rate', 'DISP', ['test'])
    assert side.set['learning_rate'].value == 4e-4 and side.set['learning_rate'].source_value == 2e-4
    assert side.set['lora_ema'].value == 0.99
    assert k.models['krea2'].base['lora_rank'].race_sides == []
    assert validate(k, set(KEYS)) == []


def test_race_sides_shape_errors(tmp_path):
    import pytest
    from rulz_optimizer.knowledge import KnowledgeError, load
    bad = {
        'not a list': "    race_sides: {name: x}\n",
        'no name': "    race_sides:\n      - set: {learning_rate: {value: 2.0e-4}}\n",
        'no set': "    race_sides:\n      - name: x\n",
        'empty set': "    race_sides:\n      - name: x\n        set: {}\n",
        'setting without value': "    race_sides:\n      - name: x\n        set: {learning_rate: 2.0e-4}\n",
    }
    for i, (case, text) in enumerate(bad.items()):
        with pytest.raises(KnowledgeError):
            load(_knowledge_dir(tmp_path / str(i), text))
        assert case


def test_race_sides_validation_errors(knowledge):
    from rulz_optimizer.knowledge import RaceSide
    def side(name, **values):
        return RaceSide(name, 'why', {k: Setting(k, v, 'why', 'DISP', ['test']) for k, v in values.items()},
                        'DISP', ['test'])
    base = knowledge.models['krea2'].base
    def errors_for(sides, confidence='DISP', key='learning_rate', value=1e-4, keys=set(KEYS)):
        base[key] = Setting(key, value, 'why', confidence, ['test'], race_sides=sides)
        return ' | '.join(validate(knowledge, keys))
    assert errors_for([side('ok', learning_rate=2e-4)]) == ''
    assert 'need confidence DISP' in errors_for([side('ok', learning_rate=2e-4)], confidence='REP')
    assert '1 to 3 sides' in errors_for([side(f's{i}', learning_rate=i * 1e-5) for i in range(1, 5)])
    assert 'used twice' in errors_for([side('a', learning_rate=2e-4), side('a', learning_rate=3e-4)])
    assert 'row name' in errors_for([side('bad name', learning_rate=2e-4)])
    assert "Optimizer's own row" in errors_for([side('twin', learning_rate=2e-4)])
    assert "Optimizer's own row" in errors_for([side('Current', learning_rate=2e-4)])
    assert 'steps cannot change inside a race' in errors_for([side('a', learning_rate=2e-4, steps=100)])
    assert 'unknown TrainConfig key lora_ema' in errors_for([side('a', learning_rate=2e-4, lora_ema=0.9)],
                                                            keys=set(KEYS) - {'lora_ema'})
    assert 'must set learning_rate itself' in errors_for([side('a', lora_ema=0.9)])
    assert 'is the same as the recommendation' in errors_for([side('a', learning_rate=1e-4)])
    assert 'optimizer prodigyplus cannot be raced' in errors_for([side('a', optimizer='prodigyplus')],
                                                                key='optimizer', value='adamw')
    assert 'network_type delora cannot be raced' in errors_for([side('a', network_type='delora')],
                                                               key='network_type', value='lora')
    assert 'network_type PSOFT cannot be raced' in errors_for([side('a', network_type='PSOFT')],
                                                              key='network_type', value='lora')
    # only on a model's base settings
    base['learning_rate'].race_sides = []
    knowledge.models['krea2'].adjust[0].set['lora_rank'].race_sides = [side('a', lora_rank=4)]
    assert "base settings only" in ' '.join(validate(knowledge, set(KEYS)))
