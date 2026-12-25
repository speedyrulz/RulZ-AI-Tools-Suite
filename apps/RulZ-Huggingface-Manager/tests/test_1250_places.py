"""HF Manager 1.25.0, a folder per file: which places are allowed, how the plan uses them and how kits keep them. No
network, no ssh, no page."""

from __future__ import annotations

import copy

import pytest

from rulz_hf_manager import config, kits, places, vast

A = vast.Source('model', 'u/a')
B = vast.Source('model', 'u/b')
LISTED = {0: [('unet/x.safetensors', 10, 'unet/x.safetensors', {}), ('vae/y.safetensors', 20, 'vae/y.safetensors', {}),
              ('README.md', 1, 'README.md', {})]}


@pytest.fixture(autouse=True)
def no_kits():
    config.get().vast_kits = []
    yield
    config.get().vast_kits = []


def place(path: str, dest: str, repo: str = 'u/a', kind: str = 'model', revision: str | None = None) -> dict:
    return {'kind': kind, 'repo_id': repo, 'revision': revision, 'path': path, 'dest': dest}


def plan(*overrides: dict, sources=(A,), layout='keep', include='', exclude='', listed=None) -> vast.Plan:
    return vast.build_plan(list(sources), layout, vast.split_patterns(include), vast.split_patterns(exclude),
                           listed=listed or LISTED, overrides=places.as_table(list(overrides)))


def dests(p: vast.Plan) -> dict[str, str]:
    return {i.path: i.dest for i in p.items}


# ---------------------------------------------------------------- what a place may be

@pytest.mark.parametrize('dest', [
    '/etc/x', '../x', 'a/../x', './x', 'a/./x', 'a//x', 'a/', '', 'a\\x', 'C:/x', 'c:x', '~/x', 'a/\x00', 'a\n/x',
    'a/\x7fx', 'a/x\u202e', 'a/\u200bx', '..', '.', '/', 'a/' + 'x' * 5000])
def test_a_place_outside_the_base_folder_or_that_reads_differently_is_refused(dest):
    assert places.problem(dest)
    with pytest.raises(ValueError):
        places.read([place('README.md', dest)])
    with pytest.raises(ValueError):  # also when it came some other way
        vast.build_plan([A], 'keep', listed=LISTED, overrides={places.key('model', 'u/a', None, 'README.md'): dest})


@pytest.mark.parametrize('dest', ['x', 'vae/x', 'loras/flux/x y.safetensors', 'a/..x', 'a/x..', '...', '.hidden/x',
                                  'Modèles/日本.bin', 'a/~', 'ab:c/x'])
def test_an_ordinary_place_is_allowed(dest):
    assert places.problem(dest) == ''


def test_a_folder_keeps_the_files_name():
    assert places.in_folder('vae', 'deep/in/y.safetensors') == 'vae/y.safetensors'
    assert places.in_folder(' loras/flux/ ', 'y.safetensors') == 'loras/flux/y.safetensors'
    assert places.in_folder('', 'deep/y.safetensors') == 'y.safetensors'
    for bad in ('/vae', '../vae', 'a//b', 'vae//', '/', 'C:\\models', 'C:/models', '.', '~', 'a /b', 'a/ b'):
        with pytest.raises(ValueError) as e:
            places.in_folder(bad, 'y.safetensors')
        assert str(e.value).endswith('.')  # a sentence for the user


PERSIAN = 'loras/\u0645\u06cc\u200c\u0631\u0648\u0645.safetensors'  # its name needs a "zero width non-joiner"


def test_a_files_own_name_may_hold_unseen_characters_but_no_chosen_folder():
    dest = places.in_folder('vae', PERSIAN)
    assert dest == 'vae/' + PERSIAN.split('/')[1]
    listed = {0: [(PERSIAN, 1, PERSIAN, {})]}
    assert dests(plan(place(PERSIAN, dest), listed=listed)) == {PERSIAN: dest}  # places.read lets it through too
    for folder, path in (('v\u200cae', PERSIAN), ('vae', 'a/x\x07.bin'), ('vae', 'a/x\n.bin')):
        with pytest.raises(ValueError, match='cannot be seen'):
            places.in_folder(folder, path)
    with pytest.raises(ValueError):  # another file's name does not excuse it
        places.read([place('README.md', dest)])


# ---------------------------------------------------------------- the plan

def test_a_place_is_for_one_file_and_comes_after_the_layout():
    got = plan(place('vae/y.safetensors', 'text_encoders/y.safetensors'), layout='flat')
    assert dests(got) == {'unet/x.safetensors': 'x.safetensors', 'vae/y.safetensors': 'text_encoders/y.safetensors',
                          'README.md': 'README.md'}
    assert not got.places_gone and not got.places_filtered


@pytest.mark.parametrize('other', [
    place('vae/y.safetensors', 'z/y', repo='u/other'), place('vae/y.safetensors', 'z/y', kind='dataset'),
    place('vae/y.safetensors', 'z/y', revision='dev'), place('VAE/y.safetensors', 'z/y'),
    place('y.safetensors', 'z/y')])
def test_a_place_never_goes_to_another_file(other):
    got = plan(other)
    assert dests(got) == dests(plan())
    assert got.places_gone == {places.key(*(other[f] for f in ('kind', 'repo_id', 'revision', 'path')))}


def test_main_and_no_revision_are_the_same_place():
    got = plan(place('README.md', 'docs/README.md', revision='main'))
    assert dests(got)['README.md'] == 'docs/README.md'
    got = plan(place('README.md', 'docs/README.md'), sources=[vast.Source('model', 'u/a', 'main')])
    assert dests(got)['README.md'] == 'docs/README.md'


def test_a_filtered_file_and_a_gone_one_are_told_apart():
    got = plan(place('vae/y.safetensors', 'z/y'), place('gone.bin', 'z/gone.bin'), exclude='vae/*')
    assert got.places_filtered == {('model', 'u/a', 'main', 'vae/y.safetensors')}
    assert got.places_gone == {('model', 'u/a', 'main', 'gone.bin')}
    assert 'z/y' not in dests(got).values() and 'z/gone.bin' not in dests(got).values()


def test_clashes_are_looked_at_with_the_final_places():
    assert plan(place('unet/x.safetensors', 'vae/y.safetensors')).collisions() == ['vae/y.safetensors']
    # The other way round: a place takes a clash of the layout away.
    two = {0: [('m.bin', 1, 'm.bin', {})], 1: [('m.bin', 1, 'm.bin', {})]}
    assert plan(sources=(A, B), layout='flat', listed=two).collisions() == ['m.bin']
    assert not plan(place('m.bin', 'b/m.bin', repo='u/b'), sources=(A, B), layout='flat', listed=two).collisions()
    # The instance is a Linux computer: there these are two files.
    assert not plan(place('unet/x.safetensors', 'VAE/y.safetensors')).collisions()


def test_a_file_cannot_be_the_folder_of_another_one(monkeypatch):
    got = plan(place('README.md', 'vae'))
    assert got.in_the_way() == ['vae'] and not got.collisions()
    assert plan(place('README.md', 'VAE')).in_the_way() == [] == plan().in_the_way()
    monkeypatch.setattr(vast, 'Remote', None)  # not even asked
    with pytest.raises(vast.VastError, match='also the folder'):
        vast.start_transfer(got, '/workspace', 'keep', 't', vast.Conn(host='h', port=1, route='direct'), False)


def test_the_cache_layout_uses_no_place():
    got = plan(place('README.md', 'vae'), layout='cache')
    assert dests(got) == dests(plan(layout='cache'))
    assert not got.places_gone and not got.places_filtered and not got.in_the_way()


def test_the_instance_gets_the_final_places(monkeypatch):
    sent = {}

    class Remote:
        def __init__(self, conn):
            pass

        def __getattr__(self, name):
            def call(*args, **kw):
                sent.setdefault('calls', []).append((name, args, kw))
                return {'id': 'j', 'state': 'queued'}
            return call
    monkeypatch.setattr(vast, 'Remote', Remote)
    monkeypatch.setattr(vast, '_refuse_if_switched', lambda *a: None)
    vast.start_transfer(plan(place('README.md', 'docs/README.md')), '/workspace', 'keep', 't',
                        vast.Conn(host='h', port=1, route='direct'), False)
    assert 'docs/README.md' in repr(sent['calls'])


# ---------------------------------------------------------------- kits

def kit(*overrides: dict, **kw) -> kits.Kit:
    return kits.Kit('Comfy', [A], 'flat', dest='/workspace/models', overrides=list(overrides), **kw)


def test_a_kit_keeps_its_places():
    kits.save(kit(place('vae/y.safetensors', 'vae/y.safetensors'), place('gone.bin', 'x/gone.bin')))
    assert kits.get('Comfy').overrides == [place('vae/y.safetensors', 'vae/y.safetensors'),
                                           place('gone.bin', 'x/gone.bin')]


def test_a_kit_without_places_is_written_as_before():
    kits.save(kit())
    (raw,) = config.get().vast_kits
    assert raw['v'] == 1 and not raw.get('overrides')


GOOD = place('README.md', 'docs/README.md')


@pytest.mark.parametrize('overrides', [
    'x', {}, None, [None], ['x'], [{**GOOD, 'dest': '../x'}], [{**GOOD, 'dest': None}], [{**GOOD, 'dest': ''}],
    [{**GOOD, 'more': 1}], [{k: v for k, v in GOOD.items() if k != 'revision'}], [{**GOOD, 'kind': 'space?'}],
    [{**GOOD, 'repo_id': ''}], [{**GOOD, 'revision': ''}], [{**GOOD, 'revision': 1}], [GOOD, GOOD],
    [GOOD, {**GOOD, 'revision': 'main', 'dest': 'z'}]])
def test_a_kit_with_damaged_places_cannot_be_read_and_stays_as_it_is(overrides):
    kits.save(kit(GOOD))
    raw = config.get().vast_kits[0]
    raw['overrides'] = overrides
    before = copy.deepcopy(raw)
    assert kits.list_kits() == [] and kits.unreadable() == 1
    kits.rename_ref('model', 'u/a', 'u/new')
    assert config.get().vast_kits == [before]


def test_renaming_a_repo_renames_it_in_the_places_too():
    kits.save(kits.Kit('Comfy', [A, B], 'flat', dest='/m', overrides=[
        GOOD, place('README.md', 'b/README.md', repo='u/b'), place('README.md', 'd/README.md', kind='dataset')]))
    kits.rename_ref('model', 'u/a', 'u/new')
    got = kits.get('Comfy')
    assert [s.repo_id for s in got.sources] == ['u/new', 'u/b']
    assert [(o['kind'], o['repo_id'], o['dest']) for o in got.overrides] == [
        ('model', 'u/new', 'docs/README.md'), ('model', 'u/b', 'b/README.md'), ('dataset', 'u/a', 'd/README.md')]


def test_a_renamed_repo_does_not_get_the_places_left_from_an_older_repo_of_its_new_id():
    left = [place('README.md', 'old/README.md', repo='u/new'), place('other.bin', 'old/other.bin', repo='u/new')]
    dataset = place('README.md', 'old/README.md', repo='u/new', kind='dataset')
    assert places.renamed([*left, dataset, GOOD], 'model', 'u/a', 'u/new') == [dataset, {**GOOD, 'repo_id': 'u/new'}]
    assert places.renamed([GOOD], 'model', 'u/a', 'u/a') == [GOOD]
    # In a kit that has nothing of the renamed repo nothing changes.
    kits.save(kits.Kit('Other', [vast.Source('model', 'u/new')], 'flat', dest='/m', overrides=left))
    kits.rename_ref('model', 'u/a', 'u/new')
    assert kits.get('Other').overrides == left
