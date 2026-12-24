using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;

namespace RulZImageGrid
{
    /// <summary>
    /// Windows' own dialog for picking folders, several at once. WPF in .NET Framework has none, so this talks to the
    /// one in the shell (IFileOpenDialog) directly.
    /// </summary>
    static class FolderPicker
    {
        /// <summary>The picked folders, or null when it was cancelled.</summary>
        public static string[] Ask(Window owner) => Ask(owner, AllowMultiSelect, "Pick the folders, or the folder they are in", "Use folders");

        /// <summary>The one folder that was picked, or null when it was cancelled.</summary>
        public static string AskOne(Window owner, string title) => Ask(owner, 0, title, "Use folder")?.FirstOrDefault();

        static string[] Ask(Window owner, uint several, string title, string okLabel)
        {
            var dialog = (IFileOpenDialog)new FileOpenDialogClass();
            try
            {
                dialog.GetOptions(out uint options);
                dialog.SetOptions(options | PickFolders | ForceFileSystem | several | PathMustExist | NoChangeDir);
                dialog.SetTitle(title);
                dialog.SetOkButtonLabel(okLabel);
                int result;
                ComponentDispatcher.PushModal();
                try { result = dialog.Show(new WindowInteropHelper(owner).Handle); }
                finally { ComponentDispatcher.PopModal(); }
                if (result == Cancelled) return null;
                Marshal.ThrowExceptionForHR(result);

                dialog.GetResults(out IShellItemArray items);
                items.GetCount(out uint count);
                var paths = new List<string>();
                for (uint i = 0; i < count; i++)
                {
                    items.GetItemAt(i, out IShellItem item);
                    item.GetDisplayName(FileSystemPath, out string path);
                    paths.Add(path);
                }
                return paths.ToArray();
            }
            finally { Marshal.FinalReleaseComObject(dialog); }
        }

        /// <summary>Makes the dialog and sets it up without showing it (for a test: a wrong interface fails here).</summary>
        internal static uint Options()
        {
            var dialog = (IFileOpenDialog)new FileOpenDialogClass();
            try
            {
                dialog.SetOptions(PickFolders | ForceFileSystem | AllowMultiSelect);
                dialog.SetTitle("x");
                dialog.GetOptions(out uint options);
                return options;
            }
            finally { Marshal.FinalReleaseComObject(dialog); }
        }

        internal const uint PickFolders = 0x20, AllowMultiSelect = 0x200;
        const uint NoChangeDir = 0x8, ForceFileSystem = 0x40, PathMustExist = 0x800;
        const uint FileSystemPath = 0x80058000; // SIGDN_FILESYSPATH
        const int Cancelled = unchecked((int)0x800704C7);

        [ComImport, Guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7")]
        class FileOpenDialogClass { }

        // The methods are called by their place in the list, so the ones not used are here too. Those of IModalWindow and
        // IFileDialog come first, as they do in ShObjIdl.h.
        [ComImport, Guid("D57C7288-D4AD-4768-BE02-9D969532D960"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        interface IFileOpenDialog
        {
            [PreserveSig] int Show(IntPtr owner);
            void SetFileTypes(uint count, IntPtr types);
            void SetFileTypeIndex(uint index);
            void GetFileTypeIndex(out uint index);
            void Advise(IntPtr events, out uint cookie);
            void Unadvise(uint cookie);
            void SetOptions(uint options);
            void GetOptions(out uint options);
            void SetDefaultFolder(IShellItem folder);
            void SetFolder(IShellItem folder);
            void GetFolder(out IShellItem folder);
            void GetCurrentSelection(out IShellItem item);
            void SetFileName([MarshalAs(UnmanagedType.LPWStr)] string name);
            void GetFileName([MarshalAs(UnmanagedType.LPWStr)] out string name);
            void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string title);
            void SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
            void SetFileNameLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
            void GetResult(out IShellItem item);
            void AddPlace(IShellItem item, int place);
            void SetDefaultExtension([MarshalAs(UnmanagedType.LPWStr)] string extension);
            void Close(int result);
            void SetClientGuid(ref Guid guid);
            void ClearClientData();
            void SetFilter(IntPtr filter);
            void GetResults(out IShellItemArray items);
            void GetSelectedItems(out IShellItemArray items);
        }

        [ComImport, Guid("43826D1E-E718-42EE-BC55-A1E261C37BFE"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        interface IShellItem
        {
            void BindToHandler(IntPtr context, ref Guid handler, ref Guid type, out IntPtr result);
            void GetParent(out IShellItem parent);
            void GetDisplayName(uint form, [MarshalAs(UnmanagedType.LPWStr)] out string name);
            void GetAttributes(uint mask, out uint attributes);
            void Compare(IShellItem other, uint hint, out int order);
        }

        [ComImport, Guid("B63EA76D-1F85-456F-A19C-48159EFA858B"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        interface IShellItemArray
        {
            void BindToHandler(IntPtr context, ref Guid handler, ref Guid type, out IntPtr result);
            void GetPropertyStore(int flags, ref Guid type, out IntPtr store);
            void GetPropertyDescriptionList(IntPtr key, ref Guid type, out IntPtr list);
            void GetAttributes(int flags, uint mask, out uint attributes);
            void GetCount(out uint count);
            void GetItemAt(uint index, out IShellItem item);
            void EnumItems(out IntPtr items);
        }
    }
}
