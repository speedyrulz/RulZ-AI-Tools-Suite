"""What can go wrong, as sentences for the person who uses the app."""
import errno


class UserError(Exception):
    """A plain sentence that says what is wrong and, where it can, what to do."""

    kind = "user"


class CardFull(UserError):
    """The graphics card ran out of memory."""


class Busy(UserError):
    kind = "busy"


class Stopped(Exception):
    """The person pressed Stop."""


NO_SPACE = "The drive is full. Free some space, or pick folders on another drive, and start again. Finished parts are kept."


def sentence(error):
    """The sentence of an unexpected error from the disk, or None when it is something else."""
    if isinstance(error, OSError):
        if error.errno == errno.ENOSPC or getattr(error, "winerror", None) in (39, 112):
            return NO_SPACE
        if isinstance(error, PermissionError) and error.filename:
            return f"Windows does not let the app write to {error.filename}. Close programs that use it, or pick another folder."
    return None
