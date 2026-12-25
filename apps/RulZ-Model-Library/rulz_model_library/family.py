"""One clean family name ("Base model") from the many texts that say what a model file was made for. Pure, standard
library only.

    FAMILIES                  the known labels, in display order.
    match(text) -> str        the label a free text names (a header value, a file name, a repo id), or ''.
    from_civitai(text), from_modelspec(text), from_arch(name) -> str
                              the same for Civitai's base model names, modelspec.architecture values and the names of
                              the models in RulZ AI Trainer, which use some short names in their own sense.
    spelling(text) -> str     the text, or the known label it equals but for its case.
    derive(...) -> (label, source)

A label never says more than its text: "Wan 2.2" stays "Wan 2.2" when the size is not named, and a text that names two
different families gives ''. Nothing here raises on odd input, and only the first 500 characters of a text count.
"""
from __future__ import annotations

import re
from functools import lru_cache

FAMILIES = (
    'SD 1.4', 'SD 1.5', 'SD 2.x', 'SD 3', 'SD 3.x', 'SD 3.5', 'SD 3.5 Medium', 'SD 3.5 Large',
    'SDXL', 'SDXL Refiner', 'Pony', 'Pony V7', 'Illustrious', 'NoobAI', 'Stable Cascade', 'SVD',
    'FLUX.1', 'FLUX.1 dev', 'FLUX.1 schnell', 'FLUX.1 Kontext', 'FLUX.1 Krea', 'FLUX.1 Fill',
    'FLUX.2', 'FLUX.2 dev', 'FLUX.2 Klein', 'FLUX.2 Klein 9B', 'FLUX.2 Klein 4B',
    'FLUX 3', 'FLUX 3 Klein', 'FLUX 3 Video',
    'Qwen-Image', 'Qwen-Image Layered', 'Qwen-Image 2', 'Qwen-Image 2.1', 'Qwen-Image 3',
    'Z-Image', 'Lumina 2', 'Chroma', 'HiDream', 'HiDream-O1', 'Krea 2', 'MOSS-Image', 'FIBO 2.0', 'PAN 2',
    'Ostris MGIT', 'Anima', 'Cosmos Predict2', 'Ideogram 4', 'Ideogram 4.5', 'Ideogram 4.6',
    'MiniMax H3', 'MiniMax-H3-Image', 'P-H3-Image',
    'Wan', 'Wan 2.1', 'Wan 2.1 1.3B', 'Wan 2.1 14B', 'Wan 2.1 14B T2V', 'Wan 2.1 14B I2V',
    'Wan 2.2', 'Wan 2.2 5B', 'Wan 2.2 14B', 'Wan 2.2 14B T2V', 'Wan 2.2 14B I2V',
    'Wan 14B', 'Wan 14B T2V', 'Wan 14B I2V', 'Wan 2.5', 'Wan 2.7', 'Wan Image 2.7', 'Wan 3.0',
    'LTX-Video', 'LTX-Video 2B', 'LTX-Video 13B', 'LTX-2', 'LTX-2.x', 'LTX-2.3', 'LTX-2.5',
    'Hunyuan Video', 'Hunyuan Video 1.5', 'FramePack', 'HunyuanImage 2.1', 'Hunyuan-DiT 1',
    'AuraFlow', 'PixArt-alpha', 'PixArt-Sigma', 'Kolors', 'Kandinsky 5', 'OmniGen2', 'CogVideoX', 'Mochi',
    'Playground v2', 'ODOR',
)
_KNOWN = frozenset(FAMILIES)
_BY_FOLD = {f.casefold(): f for f in FAMILIES}

TEXT_LIMIT = 500

# What a text can say, written without separators in lower case. A key counts only where it covers whole words and
# numbers ("wan21" is in "Wan2.1", not in "wan2114"), and a key inside a longer one that also counts is not looked at.
# A value that is no label ('FLUX') only shows that the family is named, so a second one makes the text unclear.
_KEYS = {
    'sdv1': 'SD 1.5', 'sd1': 'SD 1.5', 'sdv15': 'SD 1.5', 'sd15': 'SD 1.5', 'sd14': 'SD 1.4', 'sdv14': 'SD 1.4',
    'stablediffusionv1': 'SD 1.5', 'stablediffusionv15': 'SD 1.5', 'stablediffusion15': 'SD 1.5',
    'stablediffusionv14': 'SD 1.4', 'stablediffusion14': 'SD 1.4', 'v15pruned': 'SD 1.5', 'v14pruned': 'SD 1.4',
    'sd2': 'SD 2.x', 'sdv2': 'SD 2.x', 'sd20': 'SD 2.x', 'sd21': 'SD 2.x', 'sdv20': 'SD 2.x', 'sdv21': 'SD 2.x',
    'stablediffusionv2': 'SD 2.x', 'stablediffusion2': 'SD 2.x', 'stablediffusion20': 'SD 2.x',
    'stablediffusion21': 'SD 2.x', 'stablediffusionv20': 'SD 2.x', 'stablediffusionv21': 'SD 2.x',
    # 'sd3' alone is written into SD 3.5 files too
    'sd3': 'SD 3.x', 'stablediffusion3': 'SD 3.x', 'stablediffusionv3': 'SD 3.x',
    'sd3medium': 'SD 3', 'stablediffusion3medium': 'SD 3', 'stablediffusionv3medium': 'SD 3',
    'sd35': 'SD 3.5', 'stablediffusion35': 'SD 3.5', 'stablediffusionv35': 'SD 3.5',
    'sd35medium': 'SD 3.5 Medium', 'stablediffusion35medium': 'SD 3.5 Medium',
    'stablediffusionv35medium': 'SD 3.5 Medium',
    'sd35large': 'SD 3.5 Large', 'stablediffusion35large': 'SD 3.5 Large', 'stablediffusionv35large': 'SD 3.5 Large',
    'sdxl': 'SDXL', 'stablediffusionxl': 'SDXL', 'sdxl09': 'SDXL', 'sdxl10': 'SDXL',
    'sdxlrefiner': 'SDXL Refiner', 'stablediffusionxlrefiner': 'SDXL Refiner',
    'stablediffusionxlv1refiner': 'SDXL Refiner',
    'pony': 'Pony', 'ponyxl': 'Pony', 'ponydiffusion': 'Pony', 'ponyv6': 'Pony', 'ponydiffusionv6': 'Pony',
    'ponydiffusionv6xl': 'Pony', 'ponyv7': 'Pony V7', 'pony7': 'Pony V7', 'ponydiffusionv7': 'Pony V7',
    'illustrious': 'Illustrious', 'illustriousxl': 'Illustrious', 'noobai': 'NoobAI', 'noobaixl': 'NoobAI',
    'stablecascade': 'Stable Cascade', 'svd': 'SVD', 'stablevideodiffusion': 'SVD',
    'flux': 'FLUX', 'flux1': 'FLUX.1', 'flux1dev': 'FLUX.1 dev', 'fluxdev': 'FLUX.1 dev',
    'flux1schnell': 'FLUX.1 schnell', 'fluxschnell': 'FLUX.1 schnell',
    'flux1kontext': 'FLUX.1 Kontext', 'flux1devkontext': 'FLUX.1 Kontext', 'flux1kontextdev': 'FLUX.1 Kontext',
    'fluxkontext': 'FLUX.1 Kontext', 'flux1krea': 'FLUX.1 Krea', 'flux1kreadev': 'FLUX.1 Krea',
    'flux1fill': 'FLUX.1 Fill', 'flux1filldev': 'FLUX.1 Fill',
    'flux2': 'FLUX.2', 'flux2dev': 'FLUX.2 dev', 'flux2klein': 'FLUX.2 Klein',
    'flux2klein9b': 'FLUX.2 Klein 9B', 'flux2kleinbase9b': 'FLUX.2 Klein 9B',
    'flux2klein4b': 'FLUX.2 Klein 4B', 'flux2kleinbase4b': 'FLUX.2 Klein 4B',
    'flux3': 'FLUX 3', 'flux3klein': 'FLUX 3 Klein', 'flux3imageklein': 'FLUX 3 Klein', 'flux3video': 'FLUX 3 Video',
    'qwen': 'Qwen', 'qwenimage': 'Qwen-Image', 'qwenimagelayered': 'Qwen-Image Layered',
    'qwenimage2': 'Qwen-Image 2', 'qwenimage20': 'Qwen-Image 2', 'qwenimage21': 'Qwen-Image 2.1',
    'qwenimage3': 'Qwen-Image 3', 'qwenimage30': 'Qwen-Image 3',
    'zimage': 'Z-Image', 'zimageturbo': 'Z-Image', 'zimagebase': 'Z-Image',
    'lumina': 'Lumina', 'lumina2': 'Lumina 2', 'luminaimage2': 'Lumina 2', 'luminaimage20': 'Lumina 2',
    'chroma': 'Chroma', 'chroma1': 'Chroma', 'hidream': 'HiDream', 'hidreami1': 'HiDream', 'hidreame1': 'HiDream',
    'hidreamo1': 'HiDream-O1', 'hidreamo1image': 'HiDream-O1',
    'krea': 'Krea', 'krea2': 'Krea 2', 'mossimage': 'MOSS-Image', 'fibo': 'FIBO', 'fibo2': 'FIBO 2.0',
    'fibo20': 'FIBO 2.0', 'pan2': 'PAN 2', 'ostrismgit': 'Ostris MGIT', 'anima': 'Anima',
    'cosmospredict2': 'Cosmos Predict2',
    'ideogram': 'Ideogram', 'ideogram4': 'Ideogram 4', 'ideogram40': 'Ideogram 4', 'ideogram45': 'Ideogram 4.5',
    'ideogram46': 'Ideogram 4.6',
    'minimaxh3': 'MiniMax H3', 'minimaxh3image': 'MiniMax-H3-Image', 'ph3image': 'P-H3-Image',
    'wanimage27': 'Wan Image 2.7',
    'ltx': 'LTX', 'ltxv': 'LTX-Video', 'ltxvideo': 'LTX-Video', 'ltxv2b': 'LTX-Video 2B', 'ltxvideo2b': 'LTX-Video 2B',
    'ltxv13b': 'LTX-Video 13B', 'ltxvideo13b': 'LTX-Video 13B',
    'ltx2': 'LTX-2', 'ltx23': 'LTX-2.3', 'ltx25': 'LTX-2.5',
    'hunyuan': 'Hunyuan', 'hunyuanvideo': 'Hunyuan Video', 'hunyuanvideo15': 'Hunyuan Video 1.5',
    'hunyuanimage21': 'HunyuanImage 2.1', 'framepack': 'FramePack',
    'auraflow': 'AuraFlow', 'pixart': 'PixArt', 'pixartalpha': 'PixArt-alpha', 'pixartsigma': 'PixArt-Sigma',
    'kolors': 'Kolors', 'kandinsky5': 'Kandinsky 5', 'omnigen2': 'OmniGen2', 'cogvideox': 'CogVideoX',
}
_LONGEST = max(map(len, _KEYS))
_WAN_VERSIONS = {'2': '', '21': '2.1', '22': '2.2', '25': '2.5', '27': '2.7', '3': '3.0', '30': '3.0'}

# label -> the more general names a text may also hold without being unclear ("Pony ... SDXL")
_GENERAL = {
    'SD 3': 'SD 3.x', 'SD 3.5': 'SD 3.x', 'SD 3.5 Medium': 'SD 3.5', 'SD 3.5 Large': 'SD 3.5',
    'SDXL Refiner': 'SDXL', 'Pony': 'SDXL', 'Illustrious': 'SDXL', 'NoobAI': 'SDXL', 'Pony V7': 'AuraFlow',
    'FLUX.1': 'FLUX', 'FLUX.1 dev': 'FLUX.1', 'FLUX.1 schnell': 'FLUX.1', 'FLUX.1 Kontext': 'FLUX.1',
    'FLUX.1 Krea': 'FLUX.1', 'FLUX.1 Fill': 'FLUX.1',
    'FLUX.2': 'FLUX', 'FLUX.2 dev': 'FLUX.2', 'FLUX.2 Klein': 'FLUX.2', 'FLUX.2 Klein 9B': 'FLUX.2 Klein',
    'FLUX.2 Klein 4B': 'FLUX.2 Klein', 'FLUX 3': 'FLUX', 'FLUX 3 Klein': 'FLUX 3', 'FLUX 3 Video': 'FLUX 3',
    'Qwen-Image': 'Qwen', 'Qwen-Image Layered': 'Qwen-Image', 'Qwen-Image 2': 'Qwen', 'Qwen-Image 2.1': 'Qwen',
    'Qwen-Image 3': 'Qwen', 'Lumina 2': 'Lumina', 'Krea 2': 'Krea', 'FIBO 2.0': 'FIBO',
    'Ideogram 4': 'Ideogram', 'Ideogram 4.5': 'Ideogram', 'Ideogram 4.6': 'Ideogram',
    'LTX-Video': 'LTX', 'LTX-Video 2B': 'LTX-Video', 'LTX-Video 13B': 'LTX-Video',
    'LTX-2.x': 'LTX', 'LTX-2': 'LTX-2.x', 'LTX-2.3': 'LTX-2.x', 'LTX-2.5': 'LTX-2.x',
    'Hunyuan Video': 'Hunyuan', 'Hunyuan Video 1.5': 'Hunyuan Video', 'HunyuanImage 2.1': 'Hunyuan',
    'PixArt-alpha': 'PixArt', 'PixArt-Sigma': 'PixArt', 'Wan Image 2.7': 'Wan',
}

# RulZ AI Trainer (rulztrainer/archs.py): the arch names of its runs ...
ARCHS = {
    'moss_image': 'MOSS-Image', 'fibo2': 'FIBO 2.0', 'krea2': 'Krea 2', 'qwen_image21': 'Qwen-Image 2.1',
    'flux3_klein': 'FLUX 3 Klein', 'flux2_klein': 'FLUX.2 Klein 9B', 'flux2_klein4b': 'FLUX.2 Klein 4B',
    'ideogram4': 'Ideogram 4', 'ideogram46': 'Ideogram 4.6', 'minimax_h3': 'MiniMax H3', 'p_h3_image': 'P-H3-Image',
    'minimax_h3_image': 'MiniMax-H3-Image', 'pan2': 'PAN 2', 'wan22_5b': 'Wan 2.2 5B',
    'wan22_14b': 'Wan 2.2 14B T2V', 'wan22_14b_i2v': 'Wan 2.2 14B I2V', 'ltx2': 'LTX-2.3', 'ltx25': 'LTX-2.5',
    'sdxl': 'SDXL', 'zimage': 'Z-Image', 'anima': 'Anima', 'ostris_mgit': 'Ostris MGIT',
}
# ... and the modelspec values it writes that mean more there than in a free text; 'wan2.1' is what one common trainer
# writes for every Wan model, 2.2 included
_MODELSPECS = {'wan22_14b': 'Wan 2.2 14B T2V', 'ltx2': 'LTX-2.3', 'wan2.1': 'Wan'}

# Civitai's own short names (the others match by their text)
_CIVITAI = {
    'sd 2.0 768': 'SD 2.x', 'sd 2.1 768': 'SD 2.x', 'sd 3': 'SD 3', 'flux.1 d': 'FLUX.1 dev',
    'flux.1 s': 'FLUX.1 schnell', 'flux.2 d': 'FLUX.2 dev', 'hunyuan 1': 'Hunyuan-DiT 1', 'qwen': 'Qwen-Image',
    'qwen 2': 'Qwen-Image 2', 'qwen 2.1': 'Qwen-Image 2.1', 'qwen 2.1 turbo': 'Qwen-Image 2.1',
    'qwen 3': 'Qwen-Image 3', 'ltxv2': 'LTX-2', 'ltxv 2.3': 'LTX-2.3', 'ltxv 2.5': 'LTX-2.5', 'lumina': 'Lumina 2',
    'mochi': 'Mochi', 'pixart a': 'PixArt-alpha', 'pixart e': 'PixArt-Sigma', 'playground v2': 'Playground v2',
    'odor': 'ODOR',
    # Civitai has names of their own for the Wan 2.2 ones
    'wan video 14b t2v': 'Wan 2.1 14B T2V', 'wan video 14b i2v 480p': 'Wan 2.1 14B I2V',
    'wan video 14b i2v 720p': 'Wan 2.1 14B I2V',
}
_NO_ANSWER = ('', 'other', 'unknown')

# ss_base_model_version values that are only clear in that key
_SS_VERSIONS = {'medium': 'SD 3', '5-medium': 'SD 3.5 Medium', '5-large': 'SD 3.5 Large', 'ltx2': 'LTX-2.x'}
# general.architecture values that are written into files of more than one family
_GGUF_SHARED = ('flux', 'lumina2')

# the header keys, in the order of index base_model (headers.BASE_KEYS), for the raw text
_RAW_KEYS = ('ss_base_model_version', 'ss_base_model', 'modelspec.architecture', 'general.name',
             'general.architecture')
_HEADER_KEYS = ('ss_base_model_version', 'ss_base_model', 'general.architecture', 'general.name')

_IMPLEMENTATION = re.compile(r'/(?:lora|locon|lokr|loha|dora|lycoris|textual[-_]?inversion|control[-_]?net'
                             r'|control[-_]?lora|hypernetwork)\s*$', re.I)
_FOLDER = re.compile(r'(?<!\s)[\\/](?!\s)')
_WORDS = re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+')  # also cuts camelCase


def _clip(text) -> str:
    """The text that is looked at, '' for anything that is no text. A name cut off by the limit is left out."""
    if not isinstance(text, str):
        return ''
    if len(text) > TEXT_LIMIT:
        text = re.sub(r'[A-Za-z0-9]+$', '', text[:TEXT_LIMIT])
    return text.strip()


def _other_version(text: str, words: list, last: int, key: str) -> bool:
    """The key is followed by a number that makes it another version than the one it names ("Krea 2.5", "Chroma 2"):
    no counter of a file name, no size ("19B") and no step count."""
    if last + 1 >= len(words):
        return False
    word, start, _end = words[last + 1]
    if not word.isdigit() or len(word) > 2 or word.startswith('0'):
        return False
    between = text[words[last][2]:start]
    if between not in ('', ' ', '.'):
        return False
    if last + 2 < len(words) and words[last + 2][0].lower() in ('b', 'step', 'steps') \
            and text[words[last + 1][2]:words[last + 2][1]] in ('', ' '):
        return False
    return key[-1].isdigit() and between == '.' or not key[-1].isdigit() and word != '1'


def _wan(text: str, words: list, first: int) -> tuple:
    """(last word used, label) of the Wan model named from words[first] ('wan') on; '' for an unknown version."""
    at = first + 1
    if at < len(words) and words[at][0].lower() == 'video':
        at += 1
    digits, last = '', at - 1
    while at < len(words) and words[at][0].isdigit() and len(digits) < 2:
        nxt = words[at + 1][0].lower() if at + 1 < len(words) else ''
        if nxt == 'b' or (digits == '' and words[at][0] == '1' and nxt == '3'):
            break  # a size, not a version: 14B, 1.3B
        digits += words[at][0]
        last = at
        at += 1
    version = ''
    if digits:
        version = _WAN_VERSIONS.get(digits, '')
        if not version:
            return last, 'Wan?'
    rest = [w[0].lower() for w in words[last + 1:]]
    joined = '-' + '-'.join(rest) + '-'
    small, five = '-1-3-b-' in joined, '-5-b-' in joined
    big = '-14-b-' in joined or '-a-14-b-' in joined
    text_to, image_to = '-t-2-v-' in joined, '-i-2-v-' in joined
    if small + five + big > 1:
        return last, ('Wan ' + version).strip()
    if small and version in ('', '2.1'):
        return last, 'Wan 2.1 1.3B'
    if five and version in ('', '2.2'):
        return last, 'Wan 2.2 5B'
    label = ('Wan ' + version).strip()
    if big and version in ('', '2.1', '2.2'):
        label += ' 14B'
        if text_to != image_to:
            label += ' T2V' if text_to else ' I2V'
    return last, label


def _generals(label: str) -> set:
    out = set()
    while label in _GENERAL:
        label = _GENERAL[label]
        out.add(label)
    return out


@lru_cache(maxsize=4096)
def _match(text: str) -> str:
    label = _BY_FOLD.get(text.casefold())
    if label:
        return label
    text = _IMPLEMENTATION.sub('', text).rstrip('/\\ ')
    text = _FOLDER.split(text)[-1]  # of a path or repo id, only its own name
    words = [(m.group(), m.start(), m.end()) for m in _WORDS.finditer(text)]
    found = []  # (first word, last word, label), the longest key at each start
    for i in range(len(words)):
        key, best = '', None
        for j in range(i, len(words)):
            key += words[j][0].lower()
            if len(key) > _LONGEST:
                break
            if key in _KEYS:
                best = (i, j, '?' if _other_version(text, words, j, key) else _KEYS[key])
            elif key == 'wan':
                best = (i, *_wan(text, words, i))
        if best:
            found.append(best)
    labels = {label for i, j, label in found
              if not any((a, b) != (i, j) and a <= i and j <= b for a, b, _l in found)}
    for label in list(labels):
        labels -= _generals(label)
    label = labels.pop() if len(labels) == 1 else ''
    return label if label in _KNOWN else ''


def match(text) -> str:
    return _match(_clip(text))


def from_civitai(text) -> str:
    text = _clip(text)
    return _CIVITAI.get(' '.join(text.lower().split())) or _match(text)


def from_modelspec(text) -> str:
    text = _clip(text)
    return _MODELSPECS.get(_IMPLEMENTATION.sub('', text).strip().lower()) or _match(text)


def from_arch(name) -> str:
    text = _clip(name)
    return ARCHS.get(text.lower()) or _match(text)


def spelling(text: str) -> str:
    return _BY_FOLD.get(text.casefold(), text)


# Labels the layer rules tell from every other family (headers.layer_family, for whole models and for LoRAs), so layers
# that show something else prove a header wrong that says one of these. Any other label stands: the rules may take a file
# of a family they do not know for one they do (Kolors has the layers of SDXL).
_PROVABLE = ('SD 1.5', 'SDXL', 'SD 3.5 Large', 'FLUX.1', 'FLUX.2 dev', 'FLUX.2 Klein 9B', 'FLUX.2 Klein 4B', 'HiDream',
             'Wan 2.1 1.3B', 'Wan 2.1 14B', 'Wan 2.2 5B', 'Wan 2.2 14B', 'Qwen-Image', 'Z-Image', 'Krea 2')
_WAN_LABEL = re.compile(r'Wan(?: (2\.\d|3\.0))?(?: (1\.3B|5B|14B))?(?: (T2V|I2V))?')


def _joined(a: str, b: str) -> str:
    """The label that says what both say: the more specific of two of one family ("SDXL", "Pony"), for Wan the parts of
    both ("Wan 2.2", "Wan 14B": "Wan 2.2 14B"). '' when they contradict each other."""
    if a == b or b in _generals(a):
        return a
    if a in _generals(b):
        return b
    one, two = _WAN_LABEL.fullmatch(a), _WAN_LABEL.fullmatch(b)
    if not one or not two or any(x and y and x != y for x, y in zip(one.groups(), two.groups())):
        return ''
    label = ' '.join(['Wan'] + [x or y for x, y in zip(one.groups(), two.groups()) if x or y])
    return label if label in _KNOWN else ''


def _disproved(label: str, layers: str) -> bool:
    if not layers or _joined(label, layers):
        return False
    wan = _WAN_LABEL.fullmatch(label)
    return bool({label, *_generals(label)} & set(_PROVABLE) or wan and (wan.group(2) or wan.group(1) in ('2.1', '2.2')))


def _text(d, key: str) -> str:
    value = d.get(key) if isinstance(d, dict) else None
    return value.strip() if isinstance(value, str) else ''


def raw_text(meta) -> str:
    """What the file itself says, as written (the same choice as headers.classify), or ''."""
    return next((v for v in (_text(meta, k) for k in _RAW_KEYS) if v), '')


def derive(row_kind, meta, civ, run, override, raw=None) -> tuple:
    """(base model, source) of a file. row_kind: its final kind; meta: the stored header metadata; civ: Civitai's
    answer, only for a file whose hash is current; run: the linked Trainer run; override: the name the user set ('' =
    none); raw: the stored raw text (default: raw_text(meta)).

    The user's name and Civitai's answer stand alone. Of the rest, the first that names a family decides (modelspec, the
    run, the layers, the other header texts); one the layers prove wrong is passed over, and a later one of the same
    family only makes it more specific. source: 'you', 'civitai', 'modelspec', 'run', 'layers',
    'header', 'raw' (no rule knows the text: it is shown as it is) or '' (nothing says anything). An llm keeps its raw
    text unless the user set a name."""
    if isinstance(override, str) and override:
        return override, 'you'
    raw = raw if isinstance(raw, str) else raw_text(meta)
    if row_kind != 'llm':
        text = _text(civ, 'base_model')
        if text.lower() not in _NO_ANSWER:
            return from_civitai(text) or text, 'civitai'
        layers = _text(meta, 'rz_family')
        layers = layers if layers in _KNOWN else ''
        said = [(from_modelspec(_text(meta, 'modelspec.architecture')), 'modelspec'),
                (from_arch(_text(run, 'arch')), 'run'), (layers, 'layers')]
        for key in _HEADER_KEYS:
            text = _text(meta, key)
            if key == 'general.architecture' and text.lower() in _GGUF_SHARED:
                continue
            said.append(((_SS_VERSIONS.get(text.lower()) if key == 'ss_base_model_version' else '') or match(text),
                         'header'))
        best, source = '', ''
        for label, where in said:
            if not label or _disproved(label, layers):
                continue
            better = _joined(best, label) if best else label
            if better and better != best:
                best, source = better, where
        if best:
            return best, source
    return raw, 'raw' if raw else ''
