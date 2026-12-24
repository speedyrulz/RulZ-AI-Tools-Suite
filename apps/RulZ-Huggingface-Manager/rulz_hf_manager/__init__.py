"""RulZ Huggingface Manager - a friendly local web UI for managing Hugging Face repos and buckets."""

import os as _os

# NiceGUI keeps the last 1,000 Markdown texts and their HTML for good (up to ~0.5 MB for each README looked at). A few
# are enough. It reads this when it is imported, so it is set here, before anything else.
_os.environ.setdefault('MARKDOWN_CONTENT_CACHE_SIZE', '8')

__version__ = '1.19.0'
APP_NAME = 'RulZ Huggingface Manager'
