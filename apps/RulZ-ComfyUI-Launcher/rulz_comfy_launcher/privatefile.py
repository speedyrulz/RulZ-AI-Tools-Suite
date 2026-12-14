"""Make a file readable by the current user only (the control service's token file).

With ``--config`` in a shared folder the token file would inherit that folder's permissions, and another
Windows user could read the token and drive the control service on 127.0.0.1. So the file gets a protected
access list (nothing inherited) with one entry: full control for the current user. The owner is set to the
current user too, so nobody else keeps the owner's right to change the list back. The result is read back
and checked; anything unexpected raises ``PrivateFileError`` and the caller does not use the file.

Windows only uses the Win32 security API through ctypes (no pywin32, no subprocess, nothing that can hang).
Elsewhere the file mode becomes 0600.
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path


class PrivateFileError(OSError):
    """The file could not be made (or shown to be) readable by the current user only."""


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _PSID = ctypes.c_void_p
    _PACL = ctypes.c_void_p
    _PSD = ctypes.c_void_p

    _TOKEN_QUERY = 0x0008
    _TOKEN_USER_CLASS = 1
    _ACL_REVISION = 2
    _ACCESS_ALLOWED_ACE_TYPE = 0
    _FILE_ALL_ACCESS = 0x001F01FF
    _SE_FILE_OBJECT = 1
    _OWNER_SECURITY_INFORMATION = 0x00000001
    _DACL_SECURITY_INFORMATION = 0x00000004
    _PROTECTED_DACL_SECURITY_INFORMATION = 0x80000000
    _SE_DACL_PROTECTED = 0x1000

    class _AclHeader(ctypes.Structure):
        _fields_ = [("AclRevision", ctypes.c_ubyte), ("Sbz1", ctypes.c_ubyte), ("AclSize", wintypes.WORD),
                    ("AceCount", wintypes.WORD), ("Sbz2", wintypes.WORD)]

    class _AceHeader(ctypes.Structure):
        _fields_ = [("AceType", ctypes.c_ubyte), ("AceFlags", ctypes.c_ubyte), ("AceSize", wintypes.WORD)]

    def _fn(dll, name, restype, *argtypes):
        func = getattr(dll, name)
        func.restype = restype
        func.argtypes = list(argtypes)
        return func

    _GetCurrentProcess = _fn(_kernel32, "GetCurrentProcess", wintypes.HANDLE)
    _CloseHandle = _fn(_kernel32, "CloseHandle", wintypes.BOOL, wintypes.HANDLE)
    _LocalFree = _fn(_kernel32, "LocalFree", ctypes.c_void_p, ctypes.c_void_p)
    _OpenProcessToken = _fn(_advapi32, "OpenProcessToken", wintypes.BOOL, wintypes.HANDLE, wintypes.DWORD,
                            ctypes.POINTER(wintypes.HANDLE))
    _GetTokenInformation = _fn(_advapi32, "GetTokenInformation", wintypes.BOOL, wintypes.HANDLE, ctypes.c_int,
                               ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
    _GetLengthSid = _fn(_advapi32, "GetLengthSid", wintypes.DWORD, _PSID)
    _IsValidSid = _fn(_advapi32, "IsValidSid", wintypes.BOOL, _PSID)
    _EqualSid = _fn(_advapi32, "EqualSid", wintypes.BOOL, _PSID, _PSID)
    _InitializeAcl = _fn(_advapi32, "InitializeAcl", wintypes.BOOL, _PACL, wintypes.DWORD, wintypes.DWORD)
    _AddAccessAllowedAce = _fn(_advapi32, "AddAccessAllowedAce", wintypes.BOOL, _PACL, wintypes.DWORD,
                               wintypes.DWORD, _PSID)
    _GetAce = _fn(_advapi32, "GetAce", wintypes.BOOL, _PACL, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p))
    _SetNamedSecurityInfoW = _fn(_advapi32, "SetNamedSecurityInfoW", wintypes.DWORD, wintypes.LPWSTR,
                                 ctypes.c_int, wintypes.DWORD, _PSID, _PSID, _PACL, _PACL)
    _GetNamedSecurityInfoW = _fn(_advapi32, "GetNamedSecurityInfoW", wintypes.DWORD, wintypes.LPCWSTR,
                                 ctypes.c_int, wintypes.DWORD, ctypes.POINTER(_PSID), ctypes.POINTER(_PSID),
                                 ctypes.POINTER(_PACL), ctypes.POINTER(_PACL), ctypes.POINTER(_PSD))
    _GetSecurityDescriptorControl = _fn(_advapi32, "GetSecurityDescriptorControl", wintypes.BOOL, _PSD,
                                        ctypes.POINTER(wintypes.WORD), ctypes.POINTER(wintypes.DWORD))

    def _fail(what: str, code: int | None = None) -> PrivateFileError:
        code = ctypes.get_last_error() if code is None else code
        return PrivateFileError(f"{what} failed: {ctypes.FormatError(code).strip()} (error {code})")

    def _user_sid() -> ctypes.Array:
        """The current user's SID, copied into a buffer of its own."""
        token = wintypes.HANDLE()
        if not _OpenProcessToken(_GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)):
            raise _fail("OpenProcessToken")
        try:
            size = wintypes.DWORD(0)
            _GetTokenInformation(token, _TOKEN_USER_CLASS, None, 0, ctypes.byref(size))
            if not size.value:
                raise _fail("GetTokenInformation")
            info = ctypes.create_string_buffer(size.value)
            if not _GetTokenInformation(token, _TOKEN_USER_CLASS, info, size, ctypes.byref(size)):
                raise _fail("GetTokenInformation")
            sid_pointer = ctypes.cast(info, ctypes.POINTER(ctypes.c_void_p))[0]   # TOKEN_USER.User.Sid
            if not sid_pointer or not _IsValidSid(sid_pointer):
                raise PrivateFileError("The current user's SID could not be read.")
            length = _GetLengthSid(sid_pointer)
            return ctypes.create_string_buffer(ctypes.string_at(sid_pointer, length), length)
        finally:
            _CloseHandle(token)

    def _restrict(path: str) -> None:
        sid = _user_sid()
        sid_pointer = ctypes.cast(sid, ctypes.c_void_p)
        # ACL header (8) + one ACCESS_ALLOWED_ACE (header 4 + mask 4) + the SID, with room to spare.
        size = (8 + 8 + len(sid) + 16 + 3) & ~3
        acl = ctypes.create_string_buffer(size)
        acl_pointer = ctypes.cast(acl, ctypes.c_void_p)
        if not _InitializeAcl(acl_pointer, size, _ACL_REVISION):
            raise _fail("InitializeAcl")
        if not _AddAccessAllowedAce(acl_pointer, _ACL_REVISION, _FILE_ALL_ACCESS, sid_pointer):
            raise _fail("AddAccessAllowedAce")
        # Protected: the folder's entries are not inherited (they are what lets other users read it).
        code = _SetNamedSecurityInfoW(path, _SE_FILE_OBJECT,
                                      _DACL_SECURITY_INFORMATION | _PROTECTED_DACL_SECURITY_INFORMATION,
                                      None, None, acl_pointer, None)
        if code:
            raise _fail("Setting the access list", code)
        owner = _owner_is(path, sid_pointer)
        if not owner:
            # Another owner (an elevated launcher makes files owned by Administrators, or someone else
            # made the file) could change the list back; the current user takes the file over.
            code = _SetNamedSecurityInfoW(path, _SE_FILE_OBJECT, _OWNER_SECURITY_INFORMATION, sid_pointer,
                                          None, None, None)
            if code:
                raise _fail("Setting the owner", code)

    def _owner_is(path: str, sid_pointer) -> bool:
        owner = _PSID()
        sd = _PSD()
        code = _GetNamedSecurityInfoW(path, _SE_FILE_OBJECT, _OWNER_SECURITY_INFORMATION, ctypes.byref(owner),
                                      None, None, None, ctypes.byref(sd))
        if code:
            raise _fail("Reading the owner", code)
        try:
            return bool(owner) and bool(_EqualSid(owner, sid_pointer))
        finally:
            _LocalFree(sd)

    def _user_only(path: str) -> bool:
        sid = _user_sid()
        sid_pointer = ctypes.cast(sid, ctypes.c_void_p)
        owner = _PSID()
        dacl = _PACL()
        sd = _PSD()
        code = _GetNamedSecurityInfoW(path, _SE_FILE_OBJECT,
                                      _OWNER_SECURITY_INFORMATION | _DACL_SECURITY_INFORMATION,
                                      ctypes.byref(owner), None, ctypes.byref(dacl), None, ctypes.byref(sd))
        if code:
            raise _fail("Reading the access list", code)
        try:
            if not dacl.value:
                return False          # a NULL access list lets everyone in
            control = wintypes.WORD()
            revision = wintypes.DWORD()
            if not _GetSecurityDescriptorControl(sd, ctypes.byref(control), ctypes.byref(revision)):
                raise _fail("GetSecurityDescriptorControl")
            if not control.value & _SE_DACL_PROTECTED:
                return False
            if not owner.value or not _EqualSid(owner, sid_pointer):
                return False
            header = _AclHeader.from_address(dacl.value)
            if header.AceCount < 1:
                return False          # nobody at all; not what was asked for
            for index in range(header.AceCount):
                ace = ctypes.c_void_p()
                if not _GetAce(dacl, index, ctypes.byref(ace)):
                    raise _fail("GetAce")
                if _AceHeader.from_address(ace.value).AceType != _ACCESS_ALLOWED_ACE_TYPE:
                    return False
                # ACCESS_ALLOWED_ACE: header (4), mask (4), then the SID.
                if not _EqualSid(ctypes.c_void_p(ace.value + 8), sid_pointer):
                    return False
            return True
        finally:
            _LocalFree(sd)


def restrict_to_user(path: Path) -> None:
    """Let only the current user read or change ``path``, then check that it is so. Raises
    PrivateFileError when either step fails; the file must not be used then."""
    path = Path(path)
    if sys.platform == "win32":
        try:
            _restrict(str(path))
            ok = _user_only(str(path))
        except PrivateFileError:
            raise
        except (OSError, ValueError, AttributeError) as exc:
            raise PrivateFileError(str(exc)) from None
    else:
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError as exc:
            raise PrivateFileError(str(exc)) from None
        ok = is_user_only(path)
    if not ok:
        raise PrivateFileError(f"{path.name} could still be read by other users.")


def is_user_only(path: Path) -> bool:
    """True when only the current user can read or change ``path`` (and owns it)."""
    if sys.platform == "win32":
        try:
            return _user_only(str(path))
        except (OSError, ValueError):
            return False
    try:
        info = os.stat(path)
    except OSError:
        return False
    return info.st_uid == os.getuid() and not info.st_mode & (stat.S_IRWXG | stat.S_IRWXO)
