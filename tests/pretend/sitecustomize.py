"""Runs when Python starts, only for a test program that has this folder on PYTHONPATH and PRETEND_SAM_LOG set."""
import os

if os.environ.get("PRETEND_SAM_LOG"):
    import pretend_sam

    pretend_sam.install()
