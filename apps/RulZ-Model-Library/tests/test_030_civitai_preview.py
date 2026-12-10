import json
import time

from rulz_model_library import civitai
from rulz_model_library.index import Index

# The shape of a real model-versions/by-hash answer, cut down: a video first, then pictures.
ANSWER = {
    'id': 77, 'modelId': 5, 'name': 'v1.0', 'baseModel': 'Flux.1 D', 'trainedWords': ['ohwx'],
    'model': {'name': 'Cool LoRA', 'type': 'LORA'},
    'images': [
        {'url': 'https://image.civitai.com/x/vid-1/width=450/clip.mp4', 'type': 'video', 'nsfwLevel': 1,
         'width': 512, 'height': 512},
        {'url': 'https://image.civitai.com/x/pic-1/width=450/one.jpeg', 'type': 'image', 'nsfwLevel': 4,
         'nsfw': 'Mature', 'width': 832, 'height': 1216},
        {'url': 'https://image.civitai.com/x/pic-2/width=450/two.jpeg', 'type': 'image', 'nsfwLevel': 1},
    ],
}


def test_parse_takes_first_picture_skipping_video():
    r = civitai.parse(ANSWER, now=5.0)
    assert r['preview_url'] == 'https://image.civitai.com/x/pic-1/width=450/one.jpeg'
    assert r['preview_nsfw'] == 4
    # the rest of the answer is as before
    assert r['model'] == 'Cool LoRA' and r['version'] == 'v1.0' and r['trained_words'] == ['ohwx']
    assert r['url'] == 'https://civitai.com/models/5?modelVersionId=77' and r['checked_at'] == 5.0


def test_parse_no_type_counts_as_picture_and_nsfw_bool():
    r = civitai.parse({'images': [{'url': 'https://image.civitai.com/a.png', 'nsfw': False}]})
    assert r['preview_url'] == 'https://image.civitai.com/a.png' and r['preview_nsfw'] is False


def test_parse_no_picture_gives_empty():
    for images in (None, [], 'x', [{'type': 'video', 'url': 'https://a/b.mp4'}], [{'type': 'image'}],
                   [{'type': 'image', 'url': ''}], ['junk', 5]):
        r = civitai.parse({'images': images} if images is not None else {})
        assert r['preview_url'] == '' and r['preview_nsfw'] is None


def test_parse_picture_without_level_keeps_url():
    r = civitai.parse({'images': [{'url': 'https://image.civitai.com/a.png', 'type': 'image'}]})
    assert r['preview_url'] and r['preview_nsfw'] is None


def test_old_cached_answer_without_preview_stays_valid(tmp_path):
    ix = Index(tmp_path / 'index.sqlite')
    sha = 'd' * 64
    old = {'model': 'M', 'version': 'v', 'base_model': '', 'url': '', 'type': 'LORA', 'trained_words': [],
           'checked_at': time.time()}
    ix.put_civitai(sha, old)
    got = civitai.lookup(sha, index=ix)  # fresh: served from the cache, no network
    assert got['model'] == 'M' and 'preview_url' not in got
    assert civitai.fresh(got)


def test_lookup_still_sends_only_the_hash(monkeypatch):
    seen = []

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(ANSWER).encode()

    def fake_urlopen(req, timeout=None):
        seen.append((req.full_url, dict(req.header_items()), req.data))
        return FakeResp()

    monkeypatch.setattr(civitai.urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(civitai, 'MIN_INTERVAL', 0)
    sha = 'E' * 64
    r = civitai.fetch(sha)
    assert len(seen) == 1 and seen[0][0].endswith('/by-hash/' + sha.lower()) and seen[0][2] is None
    assert not any(k.lower() in ('authorization', 'cookie') for k in seen[0][1])
    assert r['preview_url'].endswith('one.jpeg')
