"""Main file for NiceGUI's user simulation: the WebUI's pages and routes, as `webui.py` registers them."""
from nicegui import app, ui

from rulzmusic.webui import app as webapp
from rulzmusic.webui import theme

theme.setup()
webapp.register_pages()
ui.run(storage_secret="test")
if not hasattr(app.config, "reconnect_timeout"):  # NiceGUI 3.18 leaves it unset in the user simulation
    app.config.reconnect_timeout = 3.0
