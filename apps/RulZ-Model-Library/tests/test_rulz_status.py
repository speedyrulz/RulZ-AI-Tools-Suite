"""main.rulz_status, the answer to the tray supervisor's /_rulz/status ask: {"busy", "what", "urls"}."""
from rulz_model_library import main as app_main


class Fake:
    def __init__(self, act=None, scan=False, hashing=None):
        self._act = act or {'running': False, 'op': ''}
        self._scan = scan
        self._hash = hashing or {'running': False, 'paused': False}

    def action_status(self):
        return self._act

    def scan_status(self):
        return {'running': self._scan}

    def hash_status(self):
        return self._hash


def test_strict_port_message_only_with_the_variable():
    assert app_main.strict_port_message(8785, {}) is None
    assert app_main.strict_port_message(8785, {'RULZ_STRICT_PORT': '0'}) is None
    assert app_main.strict_port_message(8785, {'RULZ_STRICT_PORT': '1'}) == 'Port 8785 is in use by another program.'


def test_idle_is_not_busy():
    assert app_main.rulz_status(Fake()) == {'busy': False, 'what': '', 'urls': []}


def test_a_file_action_is_busy():
    st = app_main.rulz_status(Fake(act={'running': True, 'op': 'move'}))
    assert st['busy'] is True and st['what'] == 'A file action'


def test_the_auto_empty_of_holding_folders_is_not_busy():
    assert app_main.rulz_status(Fake(act={'running': True, 'op': 'auto-empty'}))['busy'] is False


def test_scan_and_hashing_are_not_busy():
    # read-only and redone next start (the automatic rescan runs on every start): cutting them short does no harm
    st = app_main.rulz_status(Fake(scan=True, hashing={'running': True, 'paused': False}))
    assert st == {'busy': False, 'what': '', 'urls': []}


def test_a_file_action_during_a_scan_names_only_the_action():
    st = app_main.rulz_status(Fake(act={'running': True, 'op': 'rename'}, scan=True,
                                   hashing={'running': True, 'paused': False}))
    assert st == {'busy': True, 'what': 'A file action', 'urls': []}


def test_a_failing_probe_counts_as_not_busy():
    class Broken(Fake):
        def action_status(self):
            raise RuntimeError('closed')

        def scan_status(self):
            raise RuntimeError('closed')

        def hash_status(self):
            raise RuntimeError('closed')

    assert app_main.rulz_status(Broken())['busy'] is False
