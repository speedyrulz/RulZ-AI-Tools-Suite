import io
import os
import time
import urllib.error

import pytest

from rulz_model_library import previews
from rulz_model_library.previews import PreviewError

PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 40
JPG = b'\xff\xd8\xff\xe0' + b'\x00' * 40
WEBP = b'RIFF\x00\x00\x00\x00WEBPVP8 ' + b'\x00' * 20
GIF = b'GIF89a' + b'\x00' * 20
SHA = 'c' * 64


def names(paths):
    return [os.path.basename(p) for p in paths]


# ---- local pictures

def test_local_candidates_order_and_filter(tmp_path):
    m = tmp_path / 'my.lora.safetensors'
    m.write_bytes(b'x')
    for n in ('my.lora.gif', 'my.lora.webp', 'my.lora.png', 'my.lora.preview.jpeg', 'my.lora.preview.png',
              'other.png', 'my.lora.jpg'):
        (tmp_path / n).write_bytes(PNG)
    (tmp_path / 'my.lora.jpeg').mkdir()  # a folder is not a picture
    assert names(previews.local_candidates(str(m))) == [
        'my.lora.preview.png', 'my.lora.preview.jpeg', 'my.lora.png', 'my.lora.jpg', 'my.lora.webp', 'my.lora.gif']


def test_local_candidates_none_and_missing_folder(tmp_path):
    m = tmp_path / 'a.safetensors'
    m.write_bytes(b'x')
    assert previews.local_candidates(str(m)) == []
    assert previews.local_candidates(str(tmp_path / 'gone' / 'a.safetensors')) == []


@pytest.mark.skipif(os.name != 'nt', reason='case-insensitive names are a Windows rule')
def test_local_candidates_case_insensitive_on_windows(tmp_path):
    m = tmp_path / 'Model.safetensors'
    m.write_bytes(b'x')
    (tmp_path / 'MODEL.PREVIEW.PNG').write_bytes(PNG)
    assert names(previews.local_candidates(str(m))) == ['MODEL.PREVIEW.PNG']


def test_local_candidates_case_sensitive_elsewhere(tmp_path, monkeypatch):
    monkeypatch.setattr(previews, 'FOLD_CASE', False)
    m = tmp_path / 'a.safetensors'
    m.write_bytes(b'x')
    (tmp_path / 'A.png').write_bytes(PNG)
    if (tmp_path / 'a.png').exists():  # a case-insensitive file system lists it under its real name only
        assert names(previews.local_candidates(str(m))) == []
    else:
        assert previews.local_candidates(str(m)) == []


# ---- image check

@pytest.mark.parametrize('data,media', [(PNG, 'image/png'), (JPG, 'image/jpeg'), (WEBP, 'image/webp'),
                                        (GIF, 'image/gif'), (b'<svg></svg>', None), (b'', None),
                                        (b'RIFF\x00\x00\x00\x00WAVEfmt ', None), (b'MZ\x90\x00', None)])
def test_is_image(tmp_path, data, media):
    p = tmp_path / 'f.png'  # the name always says picture
    p.write_bytes(data)
    assert previews.is_image(p) == media


def test_is_image_unreadable(tmp_path):
    assert previews.is_image(tmp_path / 'nope.png') is None
    assert previews.is_image(tmp_path) is None


def test_servable_size_cap(tmp_path, monkeypatch):
    p = tmp_path / 'a.png'
    p.write_bytes(PNG)
    assert previews.servable(p) == 'image/png'
    monkeypatch.setattr(previews, 'MAX_SERVE', 10)
    assert previews.servable(p) is None
    assert previews.servable(tmp_path / 'missing.png') is None


# ---- run samples

def make_run(tmp_path):
    job = tmp_path / 'job1'
    (job / 'samples').mkdir(parents=True)
    (job / 'probes' / 'step-100').mkdir(parents=True)
    return job


def test_run_samples_newest_first_and_checked(tmp_path):
    job = make_run(tmp_path)
    now = time.time()
    files = {job / 'samples' / 'a.png': now - 300, job / 'samples' / 'b.png': now - 100,
             job / 'probes' / 'p1.jpg': now - 200, job / 'probes' / 'step-100' / 'deep.webp': now - 50}
    for f, t in files.items():
        f.write_bytes(PNG if f.suffix == '.png' else JPG if f.suffix == '.jpg' else WEBP)
        os.utime(f, (t, t))
    fake = job / 'samples' / 'fake.png'
    fake.write_bytes(b'not a picture')
    os.utime(fake, (now, now))  # newest, but not a picture
    (job / 'samples' / 'notes.txt').write_bytes(PNG)
    (job / 'samples' / 'anim.gif').write_bytes(GIF)  # gifs are not trainer samples
    got = previews.run_samples({'job_dir': str(job)})
    assert names(got) == ['deep.webp', 'b.png', 'p1.jpg', 'a.png']


def test_run_samples_limit_12(tmp_path):
    job = make_run(tmp_path)
    for i in range(20):
        f = job / 'samples' / ('s%02d.png' % i)
        f.write_bytes(PNG)
        os.utime(f, (1000 + i, 1000 + i))
    got = previews.run_samples({'job_dir': str(job)})
    assert len(got) == 12 and names(got)[0] == 's19.png'
    assert len(previews.run_samples({'job_dir': str(job)}, limit=3)) == 3
    assert len(previews.run_samples({'job_dir': str(job)}, limit=99)) == 12


def test_run_samples_missing_or_bad_record(tmp_path):
    assert previews.run_samples({'job_dir': str(tmp_path / 'gone')}) == []
    assert previews.run_samples({'job_dir': ''}) == []
    assert previews.run_samples({}) == []
    assert previews.run_samples(None) == []


# ---- Civitai download

class Resp:
    def __init__(self, status=200, body=b'', headers=None):
        self.status = status
        self._buf = io.BytesIO(body)
        self.headers = headers or {}
        self.closed = False
        self.reads = 0

    def read(self, n=-1):
        self.reads += 1
        return self._buf.read(n)

    def getcode(self):
        return self.status

    def close(self):
        self.closed = True


class Opener:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.urls = []
        self.timeouts = []
        self.agents = []

    def open(self, req, timeout=None):
        self.urls.append(req.full_url)
        self.timeouts.append(timeout)
        self.agents.append(req.get_header('User-agent'))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


URL = 'https://image.civitai.com/abc123/uuid-1/width=1024/pic.jpeg'


def test_download_ok_small_size_and_cache(tmp_path):
    op = Opener(Resp(200, JPG))
    p = previews.download_civitai_preview(URL, tmp_path, SHA, opener=op)
    assert p == tmp_path / 'previews' / (SHA + '.jpg') and p.read_bytes() == JPG
    assert op.urls == ['https://image.civitai.com/abc123/uuid-1/width=450/pic.jpeg']
    assert op.timeouts == [20] and op.agents[0].startswith('RulZ-Model-Library/')
    assert previews.civitai_preview_path(tmp_path, SHA) == p
    # second call: from the cache, no request
    op2 = Opener()
    assert previews.download_civitai_preview(URL, tmp_path, SHA, opener=op2) == p and op2.urls == []
    assert [x.name for x in (tmp_path / 'previews').iterdir()] == [SHA + '.jpg']  # no temp files left


def test_extension_from_bytes_not_url(tmp_path):
    p = previews.download_civitai_preview('https://civitai.com/x/pic.jpg', tmp_path, SHA, opener=Opener(Resp(200, PNG)))
    assert p.suffix == '.png'


def test_width_segment_only_when_present():
    assert previews.small_url('https://image.civitai.com/a/b/c.png') == 'https://image.civitai.com/a/b/c.png'
    assert previews.small_url('https://image.civitai.com/a/anim=false,width=900,optimized=true/c.png') == \
        'https://image.civitai.com/a/anim=false,width=450,optimized=true/c.png'
    assert previews.small_url('https://image.civitai.com/a/width=450/c.png') == \
        'https://image.civitai.com/a/width=450/c.png'


def test_civitai_preview_path_default_and_bad_sha(tmp_path):
    assert previews.civitai_preview_path(tmp_path, SHA) == tmp_path / 'previews' / (SHA + '.jpg')
    for bad in ('', 'abc', '../' + 'a' * 61, None):
        with pytest.raises(ValueError):
            previews.civitai_preview_path(tmp_path, bad)
        with pytest.raises(ValueError):
            previews.download_civitai_preview(URL, tmp_path, bad, opener=Opener())


@pytest.mark.parametrize('url', [
    'http://image.civitai.com/a.png', 'https://evil.com/a.png', 'https://civitai.com.evil.com/a.png',
    'https://evilcivitai.com/a.png', 'https://user@image.civitai.com/a.png', 'https://image.civitai.com:8443/a.png',
    'ftp://image.civitai.com/a.png', 'file:///C:/a.png', '', 'not a url', None, 5,
])
def test_download_rejects_bad_urls_without_a_request(tmp_path, url):
    op = Opener()
    with pytest.raises(ValueError):
        previews.download_civitai_preview(url, tmp_path, SHA, opener=op)
    assert op.urls == [] and not (tmp_path / 'previews').exists()


def test_redirect_followed_and_checked(tmp_path):
    op = Opener(Resp(302, headers={'Location': '/other/width=450/p.png'}),
                Resp(301, headers={'Location': 'https://cdn.civitai.com/p.png'}),
                Resp(200, PNG))
    p = previews.download_civitai_preview(URL, tmp_path, SHA, opener=op)
    assert p.read_bytes() == PNG
    assert op.urls[1] == 'https://image.civitai.com/other/width=450/p.png'
    assert op.urls[2] == 'https://cdn.civitai.com/p.png'


def test_redirect_to_other_host_refused(tmp_path):
    op = Opener(Resp(302, headers={'Location': 'https://evil.example.com/p.png'}))
    with pytest.raises(PreviewError):
        previews.download_civitai_preview(URL, tmp_path, SHA, opener=op)
    assert len(op.urls) == 1 and not (tmp_path / 'previews').exists()


def test_redirect_to_http_refused(tmp_path):
    op = Opener(Resp(302, headers={'Location': 'http://image.civitai.com/p.png'}))
    with pytest.raises(PreviewError):
        previews.download_civitai_preview(URL, tmp_path, SHA, opener=op)


def test_too_many_redirects(tmp_path):
    op = Opener(*[Resp(302, headers={'Location': '/p%d.png' % i}) for i in range(5)])
    with pytest.raises(PreviewError, match='too many'):
        previews.download_civitai_preview(URL, tmp_path, SHA, opener=op)
    assert len(op.urls) == 4  # the first request and three redirects


def test_httperror_redirect_from_real_opener_style(tmp_path):
    hdrs = {'Location': 'https://image.civitai.com/q.png'}
    err = urllib.error.HTTPError(URL, 302, 'Found', hdrs, io.BytesIO(b''))
    op = Opener(err, Resp(200, PNG))
    assert previews.download_civitai_preview(URL, tmp_path, SHA, opener=op).read_bytes() == PNG


def test_too_large_keeps_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(previews, 'MAX_DOWNLOAD', 100)
    big = Resp(200, PNG + b'\x00' * 500)  # no Content-Length: stopped while reading
    with pytest.raises(PreviewError, match='larger'):
        previews.download_civitai_preview(URL, tmp_path, SHA, opener=Opener(big))
    assert big.closed
    told = Resp(200, PNG, headers={'Content-Length': '5000'})  # told in advance: nothing read at all
    with pytest.raises(PreviewError, match='larger'):
        previews.download_civitai_preview(URL, tmp_path, SHA, opener=Opener(told))
    assert told.reads == 0
    assert not (tmp_path / 'previews').exists() or not list((tmp_path / 'previews').iterdir())


def test_reading_stops_past_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(previews, 'MAX_DOWNLOAD', 200)
    r = Resp(200, PNG + b'\x00' * 100000)
    with pytest.raises(PreviewError):
        previews.download_civitai_preview(URL, tmp_path, SHA, opener=Opener(r))
    assert r._buf.tell() <= 201


def test_not_a_picture_refused(tmp_path):
    with pytest.raises(PreviewError, match='not a picture'):
        previews.download_civitai_preview(URL, tmp_path, SHA, opener=Opener(Resp(200, b'<html>login</html>')))
    assert not (tmp_path / 'previews').exists() or not list((tmp_path / 'previews').iterdir())


@pytest.mark.parametrize('failure', [
    urllib.error.HTTPError(URL, 404, 'Not Found', {}, io.BytesIO(b'')),
    urllib.error.URLError('no route'), OSError('boom'), TimeoutError('slow'), Resp(500, b''),
])
def test_network_failures_are_preview_errors(tmp_path, failure):
    with pytest.raises(PreviewError):
        previews.download_civitai_preview(URL, tmp_path, SHA, opener=Opener(failure))


def test_save_failure_is_preview_error(tmp_path, monkeypatch):
    def boom(path, raw):
        raise PermissionError(13, 'no write')

    monkeypatch.setattr(previews.config, '_write_atomic', boom)
    with pytest.raises(PreviewError, match='could not be saved'):
        previews.download_civitai_preview(URL, tmp_path, SHA, opener=Opener(Resp(200, PNG)))


def test_default_opener_does_not_follow_redirects():
    op = previews.urllib.request.build_opener(previews._NoRedirect)
    handler = [h for h in op.handlers if isinstance(h, previews._NoRedirect)][0]
    assert handler.redirect_request(None, None, 302, 'Found', {}, 'https://x') is None
