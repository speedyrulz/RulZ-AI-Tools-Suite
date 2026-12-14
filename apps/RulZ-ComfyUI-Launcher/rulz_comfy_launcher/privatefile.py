"""Make a file readable by the current user only (the control service's token file).

With ``--config`` in a shared folder the token file would inherit that folder's permissions, and another
Windows user could read the token and drive the control service on 127.0.0.1. So the file gets a protected
access list (nothing inherited) with one entry: full control for the current user. The owner is set to the
current user too, so nobody else keeps the owner's right to change the list back. The result is read back
and checked; anything unexpected raises ``PrivateFileError`` and the caller does not use the file.

Windows only uses the Win32 security API through ctypes (no pywin32, no subprocess, nothing that can hang).
Elsewhere the file mode becomes 0600.

``write_private_file`` writes a new file that is private from the moment it exists: it is created with its
access list, checked, written and renamed into place through one handle that nobody else can open, so
another user who can write to the folder cannot swap it at any step.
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
    _GetSecurityInfo = _fn(_advapi32, "GetSecurityInfo", wintypes.DWORD, wintypes.HANDLE, ctypes.c_int,
                           wintypes.DWORD, ctypes.POINTER(_PSID), ctypes.POINTER(_PSID), ctypes.POINTER(_PACL),
                           ctypes.POINTER(_PACL), ctypes.POINTER(_PSD))
    _InitializeSecurityDescriptor = _fn(_advapi32, "InitializeSecurityDescriptor", wintypes.BOOL, _PSD,
                                        wintypes.DWORD)
    _SetSecurityDescriptorDacl = _fn(_advapi32, "SetSecurityDescriptorDacl", wintypes.BOOL, _PSD, wintypes.BOOL,
                                     _PACL, wintypes.BOOL)
    _SetSecurityDescriptorOwner = _fn(_advapi32, "SetSecurityDescriptorOwner", wintypes.BOOL, _PSD, _PSID,
                                      wintypes.BOOL)
    _SetSecurityDescriptorControl = _fn(_advapi32, "SetSecurityDescriptorControl", wintypes.BOOL, _PSD,
                                        wintypes.WORD, wintypes.WORD)
    _CreateFileW = _fn(_kernel32, "CreateFileW", wintypes.HANDLE, wintypes.LPCWSTR, wintypes.DWORD,
                       wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _WriteFile = _fn(_kernel32, "WriteFile", wintypes.BOOL, wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                     ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
    _FlushFileBuffers = _fn(_kernel32, "FlushFileBuffers", wintypes.BOOL, wintypes.HANDLE)
    _SetFileInformationByHandle = _fn(_kernel32, "SetFileInformationByHandle", wintypes.BOOL, wintypes.HANDLE,
                                      ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)

    class _SecurityAttributes(ctypes.Structure):
        _fields_ = [("nLength", wintypes.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p),
                    ("bInheritHandle", wintypes.BOOL)]

    _INVALID_HANDLE = ctypes.c_void_p(-1).value
    _GENERIC_WRITE = 0x40000000
    _DELETE = 0x00010000
    _READ_CONTROL = 0x00020000
    _CREATE_NEW = 1
    _FILE_ATTRIBUTE_NORMAL = 0x80
    _FILE_RENAME_INFO_CLASS = 3
    _FILE_DISPOSITION_INFO_CLASS = 4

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

    def _user_acl(sid) -> ctypes.Array:
        """An access list with one entry: full control for ``sid``."""
        sid_pointer = ctypes.cast(sid, ctypes.c_void_p)
        # ACL header (8) + one ACCESS_ALLOWED_ACE (header 4 + mask 4) + the SID, with room to spare.
        size = (8 + 8 + len(sid) + 16 + 3) & ~3
        acl = ctypes.create_string_buffer(size)
        acl_pointer = ctypes.cast(acl, ctypes.c_void_p)
        if not _InitializeAcl(acl_pointer, size, _ACL_REVISION):
            raise _fail("InitializeAcl")
        if not _AddAccessAllowedAce(acl_pointer, _ACL_REVISION, _FILE_ALL_ACCESS, sid_pointer):
            raise _fail("AddAccessAllowedAce")
        return acl

    def _restrict(path: str) -> None:
        sid = _user_sid()
        sid_pointer = ctypes.cast(sid, ctypes.c_void_p)
        acl = _user_acl(sid)
        acl_pointer = ctypes.cast(acl, ctypes.c_void_p)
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
        return _user_only_by(lambda owner, dacl, sd: _GetNamedSecurityInfoW(
            path, _SE_FILE_OBJECT, _OWNER_SECURITY_INFORMATION | _DACL_SECURITY_INFORMATION,
            owner, None, dacl, None, sd))

    def _handle_user_only(handle) -> bool:
        return _user_only_by(lambda owner, dacl, sd: _GetSecurityInfo(
            handle, _SE_FILE_OBJECT, _OWNER_SECURITY_INFORMATION | _DACL_SECURITY_INFORMATION,
            owner, None, dacl, None, sd))

    def _user_only_by(read) -> bool:
        sid = _user_sid()
        sid_pointer = ctypes.cast(sid, ctypes.c_void_p)
        owner = _PSID()
        dacl = _PACL()
        sd = _PSD()
        code = read(ctypes.byref(owner), ctypes.byref(dacl), ctypes.byref(sd))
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

    def _write_private_windows(path: str, tmp: str, data: bytes) -> None:
        sid = _user_sid()
        sid_pointer = ctypes.cast(sid, ctypes.c_void_p)
        acl = _user_acl(sid)
        sd = ctypes.create_string_buffer(64)   # SECURITY_DESCRIPTOR_MIN_LENGTH is 40 on 64-bit Windows
        if not _InitializeSecurityDescriptor(sd, 1):
            raise _fail("InitializeSecurityDescriptor")
        if not _SetSecurityDescriptorOwner(sd, sid_pointer, False):
            raise _fail("SetSecurityDescriptorOwner")
        if not _SetSecurityDescriptorDacl(sd, True, ctypes.cast(acl, ctypes.c_void_p), False):
            raise _fail("SetSecurityDescriptorDacl")
        if not _SetSecurityDescriptorControl(sd, _SE_DACL_PROTECTED, _SE_DACL_PROTECTED):
            raise _fail("SetSecurityDescriptorControl")
        attributes = _SecurityAttributes(ctypes.sizeof(_SecurityAttributes), ctypes.addressof(sd), False)
        # CREATE_NEW: never an existing file. Share mode 0: nobody else can open, delete or rename it while
        # this handle is open. DELETE: so it can be renamed into place (or removed) through the handle.
        handle = _CreateFileW(tmp, _GENERIC_WRITE | _DELETE | _READ_CONTROL, 0, ctypes.byref(attributes),
                              _CREATE_NEW, _FILE_ATTRIBUTE_NORMAL, None)
        if handle is None or handle == _INVALID_HANDLE:
            raise _fail("Creating the file")
        placed = False
        try:
            if not _handle_user_only(handle):
                raise PrivateFileError(f"{Path(tmp).name} could still be read by other users.")
            buffer = ctypes.create_string_buffer(data, len(data))
            written = wintypes.DWORD(0)
            if not _WriteFile(handle, buffer, len(data), ctypes.byref(written), None) or written.value != len(data):
                raise _fail("Writing the file")
            if not _FlushFileBuffers(handle):
                raise _fail("FlushFileBuffers")
            # FILE_RENAME_INFO (x64): ReplaceIfExists/Flags at 0, RootDirectory at 8, FileNameLength at 16,
            # FileName at 20.
            name = path.encode("utf-16-le")
            info = ctypes.create_string_buffer(20 + len(name) + 2)
            info[0] = b"\x01"                          # ReplaceIfExists
            ctypes.c_uint32.from_buffer(info, 16).value = len(name)
            ctypes.memmove(ctypes.addressof(info) + 20, name, len(name))
            if ctypes.sizeof(ctypes.c_void_p) != 8:
                raise PrivateFileError("Only 64-bit Windows is supported.")
            if not _SetFileInformationByHandle(handle, _FILE_RENAME_INFO_CLASS, info, len(info)):
                raise _fail("Moving the file into place")
            placed = True
        finally:
            if not placed:
                # Removed through the handle when it closes: never a file someone else put in its place.
                flag = ctypes.c_ubyte(1)
                _SetFileInformationByHandle(handle, _FILE_DISPOSITION_INFO_CLASS, ctypes.byref(flag), 1)
            _CloseHandle(handle)


def write_private_file(path: Path, data: bytes) -> None:
    """Write ``data`` as ``path`` (replacing it) in a file only the current user can read. The file is born
    private (its access list is given when it is made), checked through its own handle, written, and moved
    into place through that same handle. When anything fails, PrivateFileError (or OSError) is raised, the
    temporary file is gone and ``path`` is left as it was."""
    path = Path(os.path.abspath(path))     # the rename by handle needs a full path
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.unlink()            # a left-over (or someone else's) file is never written into
    except FileNotFoundError:
        pass
    if sys.platform == "win32":
        try:
            _write_private_windows(str(path), str(tmp), data)
        except PrivateFileError:
            raise
        except (OSError, ValueError, AttributeError) as exc:
            raise PrivateFileError(str(exc)) from None
        return
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(fd, 0o600)
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise PrivateFileError(f"{tmp.name} could still be read by other users.")
        os.write(fd, data)
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    os.close(fd)
    try:
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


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
