"""The server side of the new web UI (web/): job state, run addresses, safety checks, the JSON API and the live
connection. Nothing in this package imports webui (under ``python webui.py`` that would load a second copy of it with
its own globals); webui.py imports from here and hands over what lives in it as hooks (api.Hooks)."""
