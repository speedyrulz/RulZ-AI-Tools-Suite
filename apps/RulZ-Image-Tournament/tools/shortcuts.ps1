# Adds or removes the Start Menu, Desktop and "Send to" shortcuts, for install.bat and uninstall.bat.
# The folders stay inside PowerShell, and the shortcuts are written with the Unicode interface: read back into a .bat file, or
# with WScript.Shell, a user folder with letters outside the PC's code page (such as a Polish or Japanese name on an English PC) was lost.
# RULZ_START_MENU, RULZ_DESKTOP and RULZ_SENDTO name other folders (used for testing).
param([Parameter(Mandatory = $true)][ValidateSet('Add', 'Remove')][string]$Do)
$ErrorActionPreference = 'Stop'
$app = 'RulZ Image Tournament'

function Get-LinkPath($preset, $known) {
    $folder = [Environment]::GetEnvironmentVariable($preset)
    if (-not $folder) { $folder = [Environment]::GetFolderPath($known) }
    if (-not $folder) { throw "Windows has no $known folder for this account." }
    return [IO.Path]::Combine($folder, "$app.lnk")
}

$places = @(@('RULZ_START_MENU', 'Programs', 'Start Menu'), @('RULZ_DESKTOP', 'Desktop', 'Desktop'), @('RULZ_SENDTO', 'SendTo', 'Send to'))

if ($Do -eq 'Remove') {
    $left = 0
    foreach ($p in $places) {
        try {
            $link = Get-LinkPath $p[0] $p[1]
            if ([IO.File]::Exists($link)) { [IO.File]::Delete($link) }
        }
        catch { Write-Host "Couldn't remove the $($p[2]) shortcut: $($_.Exception.Message)"; $left++ }
    }
    exit [int]($left -gt 0)
}

$place = 'Start Menu'
try {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

public static class RulzShortcut
{
    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    class ShellLink { }

    // The order of the methods is COM's; the ones not used here are only placeholders.
    [ComImport, Guid("000214F9-0000-0000-C000-000000000046"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IShellLinkW
    {
        void GetPath(IntPtr file, int size, IntPtr data, uint flags);
        void GetIDList(out IntPtr list);
        void SetIDList(IntPtr list);
        void GetDescription(IntPtr text, int size);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string text);
        void GetWorkingDirectory(IntPtr folder, int size);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string folder);
        void GetArguments(IntPtr arguments, int size);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string arguments);
        void GetHotkey(out short key);
        void SetHotkey(short key);
        void GetShowCmd(out int command);
        void SetShowCmd(int command);
        void GetIconLocation(IntPtr file, int size, out int index);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string file, int index);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string path, uint reserved);
        void Resolve(IntPtr window, uint flags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string file);
    }

    public static void Save(string link, string target, string folder, string description)
    {
        var shortcut = (IShellLinkW)new ShellLink();
        shortcut.SetPath(target);
        shortcut.SetWorkingDirectory(folder);
        shortcut.SetDescription(description);
        ((IPersistFile)shortcut).Save(link, true);
    }
}
'@
    $dir = $env:RULZ_INSTALL_DIR
    if (-not $dir) { throw 'RULZ_INSTALL_DIR is not set: run install.bat.' }
    foreach ($p in $places) {
        $place = $p[2]
        $link = Get-LinkPath $p[0] $p[1]
        [RulzShortcut]::Save($link, [IO.Path]::Combine($dir, "$app.exe"), $dir, 'Pick your favorite image, two at a time')
        Write-Host "Added the $place shortcut: $link"
    }
}
catch {
    Write-Host "Couldn't add the $place shortcut: $($_.Exception.Message)"
    exit 1
}
