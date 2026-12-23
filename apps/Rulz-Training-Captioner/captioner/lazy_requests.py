"""`requests`, loaded at its first use. With urllib3 and ssl it is a sixth of the app's start (about 65 ms), and nothing
needs it before a server, a caption or vast.ai does.

    from .lazy_requests import requests
"""


class _Requests:
    def __getattr__(self, name):
        import requests as real
        return getattr(real, name)


requests = _Requests()
