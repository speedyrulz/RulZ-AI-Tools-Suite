"""posematch.gpu on the CPU: parsing, finding a card, use_only and the driver call (all stand-ins)."""

import os
import subprocess

import pytest

from posematch import gpu  # noqa: E402
from posematch.gpu import Card, GpuError  # noqa: E402

_REAL_SMI = gpu._nvidia_smi_csv  # the conftest guard replaces it in every test

UUID_A = "GPU-00000000-0000-0000-0000-00000000000a"
UUID_B = "GPU-00000000-0000-0000-0000-00000000000b"
SAMPLE = (
    f"0, NVIDIA GeForce RTX 5060 Ti, {UUID_A}, 7477, 16311\n"
    f"1, NVIDIA GeForce RTX 4060 Ti, {UUID_B}, 13513, 16380\n"
)
CARD_A = Card(0, "NVIDIA GeForce RTX 5060 Ti", UUID_A, 7477, 16311)
CARD_B = Card(1, "NVIDIA GeForce RTX 4060 Ti", UUID_B, 13513, 16380)
CARDS = [CARD_A, CARD_B]


# -- parsing ------------------------------------------------------------------------------


def test_list_cards_parses_two_lines(monkeypatch):
    monkeypatch.setattr(gpu, "_nvidia_smi_csv", lambda: SAMPLE)
    assert gpu.list_cards() == CARDS


@pytest.mark.parametrize("text", ["0, only name\n", "x, NVIDIA, GPU-1, 1, 2\n",
                                  "0, NVIDIA, GPU-1, [N/A], 2\n"])
def test_list_cards_broken_line(monkeypatch, text):
    monkeypatch.setattr(gpu, "_nvidia_smi_csv", lambda: text)
    with pytest.raises(GpuError):
        gpu.list_cards()


def test_nvidia_smi_missing_nonzero_and_timeout(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(GpuError, match="not found"):
        _REAL_SMI()

    def timeout(*a, **k):
        raise subprocess.TimeoutExpired("nvidia-smi", 30)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(GpuError, match="30 seconds"):
        _REAL_SMI()

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 9, "", "boom")
    )
    with pytest.raises(GpuError, match="boom"):
        _REAL_SMI()

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, SAMPLE, "")
    )
    assert _REAL_SMI() == SAMPLE


def test_nvidia_smi_opens_no_console_window(monkeypatch):
    seen = {}

    def run(*a, **k):
        seen.update(k)
        return subprocess.CompletedProcess(a, 0, SAMPLE, "")

    monkeypatch.setattr(subprocess, "run", run)
    _REAL_SMI()
    if os.name == "nt":
        assert seen["creationflags"] & subprocess.CREATE_NO_WINDOW
    else:
        assert seen.get("creationflags", 0) == 0


# -- find_card ----------------------------------------------------------------------------


@pytest.mark.parametrize("value, expected", [
    ("NVIDIA GeForce RTX 4060 Ti", CARD_B),
    ("RTX 4060 Ti", CARD_B),
    ("rtx 4060 ti", CARD_B),
    (UUID_A, CARD_A),
    (UUID_A.lower().replace("gpu-", "GPU-"), CARD_A),
    ("5060", CARD_A),
])
def test_find_card_matches(value, expected):
    assert gpu.find_card(value, CARDS) == expected


def test_find_card_uses_list_cards_by_default(monkeypatch):
    monkeypatch.setattr(gpu, "_nvidia_smi_csv", lambda: SAMPLE)
    assert gpu.find_card("4060") == CARD_B


@pytest.mark.parametrize("value", ["RTX", "RTX 3090", "GPU-00000000-0000-0000-0000-0000000000ff"])
def test_find_card_no_or_several_matches_list_all_names(value):
    with pytest.raises(GpuError) as e:
        gpu.find_card(value, CARDS)
    assert CARD_A.name in str(e.value) and CARD_B.name in str(e.value)


@pytest.mark.parametrize("value", ["cpu", "CPU", "", "-1"])
def test_find_card_refuses_non_cards(value):
    with pytest.raises(GpuError, match="not an NVIDIA card"):
        gpu.find_card(value, CARDS)


def test_auto_picks_the_preferred_card_else_the_first():
    assert gpu.find_card("auto", CARDS) == CARD_B  # the RTX 4060 Ti is there
    other = [CARD_A, Card(1, "NVIDIA GeForce RTX 3090", UUID_B, 1, 2)]
    assert gpu.find_card("auto", other) == CARD_A  # no 4060 Ti: the first NVIDIA card
    assert gpu.find_card("AUTO", other) == CARD_A
    assert gpu.default_card([CARD_B]) == CARD_B


def test_auto_without_a_card_says_what_to_do(monkeypatch):
    with pytest.raises(GpuError, match="RTMW3D-x"):
        gpu.find_card("auto", [])
    monkeypatch.setattr(gpu, "_nvidia_smi_csv", lambda: (_ for _ in ()).throw(GpuError("nvidia-smi was not found")))
    with pytest.raises(GpuError, match="nvidia-smi was not found.*RTMW3D-x"):
        gpu.find_card("auto")
    with pytest.raises(GpuError) as e:  # an explicit name keeps the plain error
        gpu.find_card("RTX 4060 Ti")
    assert "RTMW3D-x" not in str(e.value)


def test_a_named_card_is_never_replaced_by_another():
    with pytest.raises(GpuError, match="no card matches"):
        gpu.find_card("RTX 3090", CARDS)


def test_full_name_beats_substring():
    cards = [Card(0, "A Ti", UUID_A, 1, 2), Card(1, "A", UUID_B, 1, 2)]
    assert gpu.find_card("A", cards).index == 1


# -- use_only -----------------------------------------------------------------------------


def _driver(monkeypatch, result):
    """Stand-in for _driver_card_uuids: returns `result` (or raises it); logs every call."""
    calls = []

    def fake():
        calls.append(1)
        if isinstance(result, BaseException):
            raise result
        return list(result)

    monkeypatch.setattr(gpu, "_driver_card_uuids", fake)
    return calls


def _env(monkeypatch, visible=None, order=None):
    for name, value in (("CUDA_VISIBLE_DEVICES", visible), ("CUDA_DEVICE_ORDER", order)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def test_use_only_sets_the_variables(monkeypatch):
    _env(monkeypatch)
    _driver(monkeypatch, [UUID_B])
    gpu.use_only(CARD_B)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == UUID_B
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_use_only_twice_with_the_same_card(monkeypatch):
    _env(monkeypatch)
    _driver(monkeypatch, [UUID_B])
    gpu.use_only(CARD_B)
    gpu.use_only(CARD_B)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == UUID_B


@pytest.mark.parametrize("shown", [[UUID_A, UUID_B], [], [UUID_A]])
def test_use_only_wrong_list_restores_the_variables(monkeypatch, shown):
    _env(monkeypatch)
    _driver(monkeypatch, shown)
    with pytest.raises(GpuError, match=f"{len(shown)} card"):
        gpu.use_only(CARD_B)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert "CUDA_DEVICE_ORDER" not in os.environ


def test_use_only_wrong_list_restores_an_earlier_device_order(monkeypatch):
    _env(monkeypatch, order="FASTEST_FIRST")
    _driver(monkeypatch, [UUID_A])
    with pytest.raises(GpuError):
        gpu.use_only(CARD_B)
    assert os.environ["CUDA_DEVICE_ORDER"] == "FASTEST_FIRST"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_use_only_driver_error_restores_the_variables(monkeypatch):
    _env(monkeypatch, order="FASTEST_FIRST")
    _driver(monkeypatch, GpuError("driver broke"))
    with pytest.raises(GpuError, match="driver broke"):
        gpu.use_only(CARD_B)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert os.environ["CUDA_DEVICE_ORDER"] == "FASTEST_FIRST"


@pytest.mark.parametrize("value", [UUID_B, UUID_B.lower(), f"  {UUID_B} "])
def test_use_only_variable_already_the_uuid(monkeypatch, value):
    _env(monkeypatch, visible=value, order="PCI_BUS_ID")
    _driver(monkeypatch, [UUID_B])
    gpu.use_only(CARD_B)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == value


def test_use_only_driver_uuid_in_another_letter_case(monkeypatch):
    _env(monkeypatch)
    _driver(monkeypatch, [UUID_B.lower()])
    gpu.use_only(CARD_B)


def test_use_only_variable_the_uuid_but_no_card_seen(monkeypatch):
    _env(monkeypatch, visible=UUID_B)
    _driver(monkeypatch, [])
    with pytest.raises(GpuError) as e:
        gpu.use_only(CARD_B)
    assert UUID_B in str(e.value)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == UUID_B


def test_use_only_variable_the_uuid_but_another_card_seen(monkeypatch):
    _env(monkeypatch, visible=UUID_B)
    _driver(monkeypatch, [UUID_A])
    with pytest.raises(GpuError):
        gpu.use_only(CARD_B)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == UUID_B


@pytest.mark.parametrize("value", ["0", "1", UUID_A, "-1", "", f"{UUID_A},{UUID_B}"])
def test_use_only_variable_set_to_anything_else(monkeypatch, value):
    _env(monkeypatch, visible=value)
    calls = _driver(monkeypatch, [UUID_B])
    with pytest.raises(GpuError) as e:
        gpu.use_only(CARD_B)
    assert UUID_B in str(e.value)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == value
    assert calls == []


# -- _driver_card_uuids with a fake driver library -------------------------------------------

_REAL_LOAD = gpu._load_cuda_driver  # the conftest guard replaces both in every test
_REAL_UUIDS = gpu._driver_card_uuids  # only ever run here with a fake library
RAW_A = bytes(range(16))
RAW_B = bytes(range(16, 32))
STR_A = "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f"
STR_B = "GPU-10111213-1415-1617-1819-1a1b1c1d1e1f"


class FakeDriver:
    """Plain object with the calls of the CUDA driver; fills the ctypes arguments it is given."""

    def __init__(self, cards=(RAW_A, RAW_B), init=0, count=0, get=0, uuid=0, v2=True):
        self.cards = list(cards)
        self.codes = {"init": init, "count": count, "get": get, "uuid": uuid}
        self.log = []
        self.get_uuid_name = "cuDeviceGetUuid_v2" if v2 else "cuDeviceGetUuid"
        setattr(self, self.get_uuid_name, self._uuid)
        self.devices = {}

    def cuInit(self, flags):
        self.log.append("cuInit")
        return self.codes["init"]

    def cuDeviceGetCount(self, ref):
        self.log.append("cuDeviceGetCount")
        ref._obj.value = len(self.cards)
        return self.codes["count"]

    def cuDeviceGet(self, ref, ordinal):
        self.log.append("cuDeviceGet")
        ref._obj.value = 100 + ordinal  # a device handle that differs from the ordinal
        return self.codes["get"]

    def _uuid(self, ref, dev):
        self.log.append(self.get_uuid_name)
        ordinal = dev.value - 100
        for i, b in enumerate(self.cards[ordinal]):
            ref._obj[i] = b
        return self.codes["uuid"]


def _lib(monkeypatch, **kw):
    lib = FakeDriver(**kw)
    monkeypatch.setattr(gpu, "_load_cuda_driver", lambda: lib)
    return lib


def test_driver_card_uuids_two_cards_in_order(monkeypatch):
    lib = _lib(monkeypatch)
    assert _REAL_UUIDS() == [STR_A, STR_B]
    assert lib.log[:2] == ["cuInit", "cuDeviceGetCount"]


def test_driver_card_uuids_no_device_is_an_empty_list(monkeypatch):
    lib = _lib(monkeypatch, init=100)
    assert _REAL_UUIDS() == []
    assert lib.log == ["cuInit"]


def test_driver_card_uuids_other_init_error(monkeypatch):
    _lib(monkeypatch, init=3)
    with pytest.raises(GpuError, match="3"):
        _REAL_UUIDS()


@pytest.mark.parametrize("which", ["count", "get", "uuid"])
def test_driver_card_uuids_call_errors(monkeypatch, which):
    _lib(monkeypatch, **{which: 201})
    with pytest.raises(GpuError, match="201"):
        _REAL_UUIDS()


def test_driver_card_uuids_falls_back_to_the_old_uuid_call(monkeypatch):
    lib = _lib(monkeypatch, v2=False)
    assert _REAL_UUIDS() == [STR_A, STR_B]
    assert "cuDeviceGetUuid" in lib.log and "cuDeviceGetUuid_v2" not in lib.log


def test_driver_card_uuids_propagates_a_load_error(monkeypatch):
    def broken():
        raise GpuError("no driver")

    monkeypatch.setattr(gpu, "_load_cuda_driver", broken)
    with pytest.raises(GpuError, match="no driver"):
        _REAL_UUIDS()


def test_load_cuda_driver_maps_os_error(monkeypatch):
    import ctypes

    def fail(name):
        raise OSError("cannot open")

    monkeypatch.setattr(ctypes, "WinDLL", fail, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", fail)
    with pytest.raises(GpuError, match="cannot open"):
        _REAL_LOAD()
