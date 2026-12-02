// The launcher: one window for everything a player sets before the title starts.
//
//  - asks once for the folder of the player's own copy of the title (a folder is enough: the
//    executable in it is found);
//  - settings: resolution and console profile, DLSS, frame generation, display mode, the card's
//    memory limit, texture loading, frame-rate target, priority, log, further switches;
//  - before the title starts, behind a loading screen: the title's shaders are translated (once
//    per build of the layer and set of switches) and the pipelines earlier runs asked for are
//    compiled, with the very switches of the run;
//  - starts the title, makes its window what "Display" says, and stays in the background:
//    F1 while playing opens the settings (each marked "at once" or "after restart"), with
//    "Restart the game" and "Quit the game";
//  - makes a desktop shortcut on the first start.
//
// It only starts victory.exe (beside it) with environment switches; nothing of the title is in
// it. Settings: %LOCALAPPDATA%\foxhound\launcher.ini. Logs: %LOCALAPPDATA%\foxhound\logs.
//
// Built by scripts\build-launcher.ps1 with the C# compiler of the .NET Framework that every
// Windows 10/11 has (C# 5: no newer syntax here).
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Foxhound launcher")]
[assembly: AssemblyProduct("Foxhound")]
[assembly: AssemblyDescription("Settings and start for the foxhound layer")]
[assembly: AssemblyCompany("readmet3xt-lab")]
[assembly: AssemblyCopyright("GPL-3.0-or-later")]
[assembly: AssemblyVersion("0.8.3.3")]
[assembly: AssemblyFileVersion("0.8.3.3")]

namespace Foxhound
{
    // The launcher reads no keys, changes no other program's window and starts no system tools: the
    // game's own window tells it of F1 and F2 (VICTORY_LAUNCHER_KEYS) and takes its display mode itself
    // (VICTORY_DISPLAY). Those things, done from outside the game, made antivirus programs flag it.
    // Authenticode, as the layer checks AMD's and NVIDIA's DLLs before loading them: the file's
    // signature valid (no revocation lookup), and here also its signer named.
    static class Trust
    {
        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct FileInfo { public uint Size; public string Path; public IntPtr Handle; public IntPtr Subject; }
        [StructLayout(LayoutKind.Sequential)]
        struct Data
        {
            public uint Size; public IntPtr Policy, Sip; public uint Ui, Revocation, Choice; public IntPtr File;
            public uint StateAction; public IntPtr State, Url; public uint ProvFlags, UiContext; public IntPtr Settings;
        }
        [DllImport("wintrust.dll", CharSet = CharSet.Unicode)]
        static extern int WinVerifyTrust(IntPtr hwnd, [MarshalAs(UnmanagedType.LPStruct)] Guid action, ref Data data);
        static readonly Guid GenericVerifyV2 = new Guid("00AAC56B-CD44-11d0-8CC2-00C04FC295EE");
        static readonly Dictionary<string, bool> seen = new Dictionary<string, bool>(StringComparer.OrdinalIgnoreCase);

        // Whether `path` carries a valid signature whose signer's name holds `signer` (kept per file and time).
        public static bool SignedBy(string path, string signer)
        {
            string key;
            try { key = path + "|" + File.GetLastWriteTimeUtc(path).Ticks; }
            catch (IOException) { return false; }
            catch (UnauthorizedAccessException) { return false; }
            bool ok;
            if (seen.TryGetValue(key, out ok)) return ok;
            FileInfo file = new FileInfo { Size = (uint)Marshal.SizeOf(typeof(FileInfo)), Path = path };
            IntPtr filePtr = Marshal.AllocHGlobal(Marshal.SizeOf(typeof(FileInfo)));
            try
            {
                Marshal.StructureToPtr(file, filePtr, false);
                // WTD_UI_NONE, WTD_REVOKE_NONE, WTD_CHOICE_FILE, WTD_STATEACTION_VERIFY then CLOSE,
                // WTD_REVOCATION_CHECK_NONE | WTD_CACHE_ONLY_URL_RETRIEVAL.
                Data data = new Data { Size = (uint)Marshal.SizeOf(typeof(Data)), Ui = 2, Revocation = 0, Choice = 1, File = filePtr, StateAction = 1, ProvFlags = 0x10 | 0x1000 };
                ok = WinVerifyTrust(IntPtr.Zero, GenericVerifyV2, ref data) == 0;
                data.StateAction = 2;
                WinVerifyTrust(IntPtr.Zero, GenericVerifyV2, ref data);
                Marshal.DestroyStructure(filePtr, typeof(FileInfo));
            }
            finally { Marshal.FreeHGlobal(filePtr); }
            if (ok)
            {
                try { ok = System.Security.Cryptography.X509Certificates.X509Certificate.CreateFromSignedFile(path).Subject.IndexOf(signer, StringComparison.OrdinalIgnoreCase) >= 0; }
                catch (System.Security.Cryptography.CryptographicException) { ok = false; }
            }
            seen[key] = ok;
            return ok;
        }
    }

    static class Native
    {
        [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
        [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
        [DllImport("dxgi.dll")] public static extern int CreateDXGIFactory1([In] ref Guid iid, out IDxgiFactory1 factory);
    }

    // DXGI's list of graphics adapters (only the calls the card choice makes; the others hold their
    // places in the interfaces' tables).
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct DxgiAdapterDesc1
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string Description;
        public uint VendorId, DeviceId, SubSysId, Revision;
        public UIntPtr DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
        public uint LuidLow;
        public int LuidHigh;
        public uint Flags;
    }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("29038f61-3839-4626-91fd-086879011a05")]
    interface IDxgiAdapter1
    {
        void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
        void EnumOutputs(); void GetDesc(); void CheckInterfaceSupport();
        [PreserveSig] int GetDesc1(out DxgiAdapterDesc1 desc);
    }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("770aae78-f26f-4dba-a829-253c83d1b387")]
    interface IDxgiFactory1
    {
        void SetPrivateData(); void SetPrivateDataInterface(); void GetPrivateData(); void GetParent();
        void EnumAdapters(); void MakeWindowAssociation(); void GetWindowAssociation(); void CreateSwapChain(); void CreateSoftwareAdapter();
        [PreserveSig] int EnumAdapters1(uint index, out IDxgiAdapter1 adapter);
    }

    [ComImport, Guid("00021401-0000-0000-C000-000000000046")] class ShellLinkObject { }

    [ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("000214F9-0000-0000-C000-000000000046")]
    interface IShellLinkW
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder file, int max, IntPtr data, uint flags);
        void GetIDList(out IntPtr list);
        void SetIDList(IntPtr list);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder name, int max);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string name);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder dir, int max);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string dir);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder args, int max);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string args);
        void GetHotkey(out short key);
        void SetHotkey(short key);
        void GetShowCmd(out int cmd);
        void SetShowCmd(int cmd);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int max, out int index);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string path, int index);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string path, uint reserved);
        void Resolve(IntPtr window, uint flags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string file);
    }

    // launcher.ini: key=value lines; in a value a line break is written as \n, a backslash as two.
    class Store
    {
        public static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "foxhound");
        public static readonly string LogDir = Path.Combine(Dir, "logs");
        readonly Dictionary<string, string> values = new Dictionary<string, string>();
        static string File_ { get { return Path.Combine(Dir, "launcher.ini"); } }

        public static Store Load()
        {
            Store s = new Store();
            try
            {
                foreach (string line in File.ReadAllLines(File_, Encoding.UTF8))
                {
                    int eq = line.IndexOf('=');
                    if (eq > 0) s.values[line.Substring(0, eq)] = Unescape(line.Substring(eq + 1));
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            return s;
        }

        // \\ is a backslash, \n a line break (a path may hold "\n" itself).
        static string Unescape(string v)
        {
            StringBuilder b = new StringBuilder(v.Length);
            for (int i = 0; i < v.Length; i++)
            {
                if (v[i] == '\\' && i + 1 < v.Length) { i++; b.Append(v[i] == 'n' ? '\n' : v[i]); }
                else b.Append(v[i]);
            }
            return b.ToString();
        }

        public string Get(string key, string otherwise)
        {
            string v;
            return values.TryGetValue(key, out v) ? v : otherwise;
        }

        public bool Has(string key) { return values.ContainsKey(key); }

        public void Set(string key, string value) { values[key] = value ?? ""; }

        public void Save()
        {
            try
            {
                Directory.CreateDirectory(Dir);
                List<string> lines = new List<string>();
                foreach (KeyValuePair<string, string> p in values) lines.Add(p.Key + "=" + p.Value.Replace("\r", "").Replace("\\", "\\\\").Replace("\n", "\\n"));
                lines.Sort(StringComparer.Ordinal);
                File.WriteAllLines(File_, lines.ToArray(), new UTF8Encoding(false));
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }

    // Whether Windows can give programs the memory the game needs: RAM and page file together (the
    // commit limit). While the game runs the test PC commits about 48 GB in all (31 GB of RAM, the rest
    // in its page file); past the limit allocations fail and the title stops ("Failed to allocate ...").
    // A page file whose size Windows manages grows as needed: no warning then.
    // Windows 10's own Direct3D 12 refuses the root signatures every translated shader uses (descriptor
    // heaps indexed directly); victory.exe then loads Microsoft's newer runtime (the D3D12 Agility SDK)
    // from a D3D12 folder beside it (apps\victory\src\agility.rs). `victory get-d3d12` fetches it.
    static class D3d12Check
    {
        static bool Windows10()
        {
            try
            {
                using (RegistryKey k = Registry.LocalMachine.OpenSubKey(@"SOFTWARE\Microsoft\Windows NT\CurrentVersion"))
                {
                    int build;
                    return k != null && int.TryParse(Convert.ToString(k.GetValue("CurrentBuildNumber", "")), out build) && build < 22000;
                }
            }
            catch (Exception) { return false; }
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr GetModuleHandleW(string name);
        [DllImport("kernel32.dll", CharSet = CharSet.Ansi)] static extern IntPtr GetProcAddress(IntPtr module, string name);

        // Under Wine or Proton (its ntdll exports wine_get_version, as xmem.rs asks). Proton
        // says it is Windows 10, but its Direct3D 12 (vkd3d-proton) takes the root signatures
        // and reads no D3D12 folder, and the fetch needs Windows PowerShell and Microsoft's
        // signature check, which Wine has not: asking for it only stopped the start (#79).
        static bool Wine()
        {
            try
            {
                IntPtr ntdll = GetModuleHandleW("ntdll.dll");
                if (ntdll != IntPtr.Zero && GetProcAddress(ntdll, "wine_get_version") != IntPtr.Zero) return true;
                using (RegistryKey k = Registry.CurrentUser.OpenSubKey(@"Software\Wine")) { return k != null; }
            }
            catch (Exception) { return false; }
        }

        // True on Windows 10 (not Wine) while D3D12\D3D12Core.dll is not beside victory.exe.
        // VICTORY_D3D12_CHECK=0 skips the question (victory.exe then starts with Windows' own).
        public static bool Missing(string here)
        {
            if (Environment.GetEnvironmentVariable("VICTORY_D3D12_CHECK") == "0") return false;
            return Windows10() && !Wine() && !File.Exists(Path.Combine(Path.Combine(here, "D3D12"), "D3D12Core.dll"));
        }

        // The launcher started on its own, away from its folder (opened from inside the zip,
        // which Windows unpacks one file at a time into a temporary folder): victory.exe is
        // not beside it, and neither is the D3D12 folder (#79, "victory.exe from the same
        // folder works").
        public static string Away(string here)
        {
            if (File.Exists(Path.Combine(here, "victory.exe"))) return null;
            return Locale.Text("gui.d3d.release_folder", here);
        }

        public static string Question { get { return Locale.Text("gui.d3d.question"); } }
    }

    static class MemoryCheck
    {
        [StructLayout(LayoutKind.Sequential)]
        class Status
        {
            public uint Length = 64;
            public uint Load;
            public ulong TotalPhys, AvailPhys, TotalPageFile, AvailPageFile, TotalVirtual, AvailVirtual, AvailExtended;
        }

        [DllImport("kernel32.dll")] static extern bool GlobalMemoryStatusEx([In, Out] Status s);

        // RAM and page file at least, in GB.
        const double Needed = 52;

        // The PC's RAM in GB (0: not known).
        public static double RamGb()
        {
            Status s = new Status();
            return GlobalMemoryStatusEx(s) ? s.TotalPhys / 1073741824.0 : 0;
        }

        // Null when there is enough, else the warning's text.
        public static string Warning()
        {
            Status s = new Status();
            if (!GlobalMemoryStatusEx(s)) return null;
            double ram = s.TotalPhys / 1073741824.0;
            double most = MostPageFileGb();
            if (most < 0) return ManagedWarning(s, ram);
            if (ram + most >= Needed) return null;
            string file = most == 0 ? Locale.Text("gui.memory.no_page") : Locale.Text("gui.memory.page_size", most);
            return Locale.Text("gui.memory.warning", ram + most, ram, file, Math.Ceiling(Needed - ram) * 1024);
        }

        // For a page file whose size Windows manages: null when it can grow far enough, else the
        // warning's text. Windows grows such a file only as far as the drive's free space and its own
        // cap (three times the RAM or 4 GB, at most an eighth of the drive) let it. Issue #9: a PC with
        // 32 GB of RAM stood at a limit of 35 GB, 3.3 GB of it left, when the title stopped with
        // "Failed to allocate upload buffer" as its world loaded.
        static string ManagedWarning(Status s, double ram)
        {
            // (The commit limit less the RAM: the page files' present size.)
            return ManagedWarning(PagingFiles(), ram, Math.Max(0, (s.TotalPageFile - s.TotalPhys) / 1073741824.0), DriveGb);
        }

        // A drive's free space and size in GB, null when they cannot be read.
        static double[] DriveGb(string drive)
        {
            try
            {
                DriveInfo info = new DriveInfo(drive);
                return new double[] { info.AvailableFreeSpace / 1073741824.0, info.TotalSize / 1073741824.0 };
            }
            catch (Exception) { return null; }
        }

        // ManagedWarning for the page file entries `files`, `ram` and `now` GB of RAM and page files,
        // and drives as `readDrive` reads them (free space, size).
        static string ManagedWarning(string[] files, double ram, double now, Func<string, double[]> readDrive)
        {
            if (files == null) return null;
            List<string> drives = new List<string>();
            foreach (string f in files)
            {
                string[] p = f.Trim().Split(new char[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
                if (p.Length == 0) continue;
                long min = 0, max = 0;
                bool managed = p[0].StartsWith("?") || p.Length < 3
                    || (long.TryParse(p[1], out min) && long.TryParse(p[2], out max) && min == 0 && max == 0);
                if (!managed) return null;                                  // fixed and managed together: not judged
                if (!p[0].StartsWith("?") && (p[0].Length < 2 || p[0][1] != ':')) return null;
                string drive = p[0].StartsWith("?") ? (Environment.GetEnvironmentVariable("SystemDrive") ?? "C:") : p[0].Substring(0, 2);
                if (!drives.Contains(drive.ToUpperInvariant())) drives.Add(drive.ToUpperInvariant());
            }
            if (drives.Count == 0) return null;
            double free = 0, cap = 0;
            foreach (string d in drives)
            {
                double[] gb = readDrive(d);
                if (gb == null) return null;
                free += gb[0];
                cap += Math.Min(Math.Max(3 * ram, 4), gb[1] / 8);
            }
            double reach = ram + Math.Min(now + free, cap);
            if (reach >= Needed) return null;
            string where = string.Join(", ", drives.ToArray());
            // (Space freed helps only while Windows' own cap is far enough off.)
            bool byDisk = now + free < cap && ram + cap >= Needed;
            return Locale.Text("gui.memory.managed",
                reach, ram, now, where,
                byDisk ? Locale.Text("gui.memory.disk_free", free) : Locale.Text("gui.memory.disk_cap", cap),
                byDisk
                    ? Locale.Text("gui.memory.free_space", Math.Ceiling(Needed - reach), where)
                    : Locale.Text("gui.memory.fixed_size", Math.Ceiling(Needed - ram) * 1024));
        }

        // The registry's page file entries ("path min max" in MB), null when they cannot be read.
        static string[] PagingFiles()
        {
            try
            {
                using (RegistryKey k = Registry.LocalMachine.OpenSubKey(@"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management"))
                {
                    return k == null ? null : k.GetValue("PagingFiles") as string[];
                }
            }
            catch (Exception) { return null; }
        }

        // The most the page files may grow to, in GB: -1 when Windows manages a size (it grows as
        // needed, ManagedWarning) or the setting cannot be read.
        static double MostPageFileGb()
        {
            string[] files = PagingFiles();
            if (files == null) return -1;
            double sum = 0;
            foreach (string f in files)
            {
                string[] p = f.Trim().Split(new char[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
                if (p.Length == 0) continue;
                if (p[0].StartsWith("?") || p.Length < 3) return -1;    // managed by Windows
                long min, max;
                if (!long.TryParse(p[1], out min) || !long.TryParse(p[2], out max)) return -1;
                if (min == 0 && max == 0) return -1;                    // "System managed size"
                sum += max / 1024.0;
            }
            return sum;                                                 // 0: no page file
        }
    }

    // The graphics card a run uses, by the layer's rule: the first hardware adapter whose name holds
    // VICTORY_ADAPTER (a further switch or the environment), else the one with the most memory of its own.
    // The choice is DXGI's: the registry's figure for an integrated GPU can be larger than a graphics
    // card's (issue #14). The size is the registry's for the chosen card where it has one.
    class Card
    {
        public string Name = "";
        public double Gb;   // 0: not found
        public bool Nvidia { get { return Name.IndexOf("NVIDIA", StringComparison.OrdinalIgnoreCase) >= 0; } }
        // DLSS Multi Frame Generation (3x to 6x): GeForce RTX 50 cards.
        public bool Rtx50 { get { return Nvidia && System.Text.RegularExpressions.Regex.IsMatch(Name, @"RTX\s*50\d\d"); } }
        public bool Amd { get { return Name.IndexOf("AMD", StringComparison.OrdinalIgnoreCase) >= 0 || Name.IndexOf("Radeon", StringComparison.OrdinalIgnoreCase) >= 0; } }

        public static Card Detect()
        {
            string named = Environment.GetEnvironmentVariable("VICTORY_ADAPTER") ?? "";
            foreach (string raw in Store.Load().Get("extra", "").Split('\n'))
            {
                string line = raw.Trim();
                int eq = line.IndexOf('=');
                if (eq <= 0 || line.StartsWith("#")) continue;
                string key = line.Substring(0, eq).Trim().ToUpperInvariant();
                if (key == "VICTORY_ADAPTER" || key == "ADAPTER") named = line.Substring(eq + 1).Trim();
            }
            named = named.Trim();
            Card best = new Card();
            try
            {
                Guid iid = typeof(IDxgiFactory1).GUID;
                IDxgiFactory1 factory;
                if (Native.CreateDXGIFactory1(ref iid, out factory) == 0 && factory != null)
                {
                    long most = -1;
                    for (uint i = 0; i < 64; i++)
                    {
                        IDxgiAdapter1 a;
                        if (factory.EnumAdapters1(i, out a) != 0 || a == null) break;
                        DxgiAdapterDesc1 d;
                        int hr = a.GetDesc1(out d);
                        Marshal.ReleaseComObject(a);
                        if (hr != 0 || (d.Flags & 2) != 0) continue;   // 2: the software adapter
                        long own = (long)d.DedicatedVideoMemory.ToUInt64();
                        string name = (d.Description ?? "").Trim();
                        if (named.Length > 0 && name.IndexOf(named, StringComparison.OrdinalIgnoreCase) >= 0) { best.Name = name; best.Gb = own / 1073741824.0; break; }
                        if (own > most) { most = own; best.Name = name; best.Gb = own / 1073741824.0; }
                    }
                    Marshal.ReleaseComObject(factory);
                }
            }
            catch (Exception) { }
            if (best.Name.Length == 0) return FromRegistry(null);
            Card listed = FromRegistry(best.Name);
            if (listed.Gb > 0) best.Gb = listed.Gb;
            return best;
        }

        // The registry's cards: the one named (null: the one with the most memory).
        static Card FromRegistry(string only)
        {
            Card best = new Card();
            try
            {
                using (RegistryKey cls = Registry.LocalMachine.OpenSubKey(@"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"))
                {
                    if (cls == null) return best;
                    foreach (string sub in cls.GetSubKeyNames())
                    {
                        try
                        {
                            using (RegistryKey k = cls.OpenSubKey(sub))
                            {
                                if (k == null) continue;
                                object size = k.GetValue("HardwareInformation.qwMemorySize");
                                object name = k.GetValue("DriverDesc");
                                if (size == null || name == null) continue;
                                if (only != null && !string.Equals(name.ToString().Trim(), only, StringComparison.OrdinalIgnoreCase)) continue;
                                double gb = Convert.ToInt64(size) / 1073741824.0;
                                if (gb > best.Gb) { best.Gb = gb; best.Name = name.ToString(); }
                            }
                        }
                        catch (Exception) { }   // subkeys this user may not open
                    }
                }
            }
            catch (Exception) { }
            return best;
        }
    }

    class Opt
    {
        public readonly string Key, Otherwise;
        public readonly string[] Values;
        public readonly bool Live;   // takes effect at once, in a running game
        public string LabelKey { get { return "gui.option." + Key + ".label"; } }
        public string Hint
        {
            get
            {
                string text = Locale.Text("gui.option." + Key + ".hint");
                return Key == "rt" && Settings.HwRtShown ? text + Locale.Text("gui.option.rt.hint_hardware") : text;
            }
        }

        public Opt(string key, bool live, string otherwise, params string[] values)
        {
            Key = key; Live = live; Otherwise = otherwise; Values = values;
        }

        public string[] Names(Card card, string[] values = null)
        {
            values = values ?? Values;
            string[] names = new string[values.Length];
            for (int i = 0; i < values.Length; i++)
            {
                string value = values[i];
                string key = "gui.option." + Key + "." + value;
                if (Key == "language") names[i] = Locale.ChoiceName(value);
                else if (Key == "precompile_jobs" && value != Otherwise) names[i] = value;
                else if (Key == "vram" && value == "auto")
                    names[i] = Locale.Text(key, card.Gb > 0
                        ? Locale.Text("gui.hardware.card", card.Name, card.Gb) : Locale.Text("gui.hardware.not_found"));
                else names[i] = Locale.Text(Key == "framegen" && card.Rtx50 && (value == "1" || value == "fsr") ? key + "_rtx50" : key);
            }
            return names;
        }
    }

    static class Settings
    {
        // Hardware ray tracing: the "Ray tracing" row's third choice, hidden (and not passed on) until its release.
        // (static readonly, not const: a const false here makes the compiler warn of unreachable choices.)
        public static readonly bool HwRtShown = false;

        public static Opt[] Options(Card card)
        {
            return new Opt[] {
                new Opt("language", true, "auto", Locale.Choices),
                new Opt("resolution", false, "1440", "1080", "1440", "3440", "4k"),
                new Opt("dlss", false, "balanced", "off", "dlaa", "quality", "balanced", "performance", "ultraperformance"),
                new Opt("fsr", false, "off", "off", "auto", "3"),
                new Opt("framegen", false, "0", card.Rtx50
                    ? new string[] { "0", "1", "3", "4", "5", "6", "fsr", "lossless" } : new string[] { "0", "1", "fsr", "lossless" }),
                new Opt("fg_min", false, "on", "on", "30"),
                new Opt("display", false, "fullscreen", "fullscreen", "borderless", "windowed"),
                new Opt("vram", false, "auto", "auto", "6", "8", "10", "12", "16", "20", "24"),
                new Opt("textures", false, "auto", "auto", "sharp", "ondemand"),
                new Opt("water", false, "light", "light", "nopatches"),
                new Opt("ambient", false, "0.8", "0.6", "0.8", "1.0", "1.3", "1.6"),
                new Opt("rt", false, "off", HwRtShown ? new string[] { "off", "software", "hardware" } : new string[] { "off", "software" }),
                new Opt("fps", false, "title", "title", "40", "60", "none"),
                new Opt("profile", false, "1", "1", "2", "3", "4"),
                new Opt("priority", true, "normal", "normal", "above", "high"),
                new Opt("precompile_jobs", false, "auto", "auto", "4", "8", "12", "16", "24", "32"),
                new Opt("pads", false, "direct", "direct", "windows"),
                new Opt("stats", false, "off", "off", "on"),
                new Opt("build", false, "release", "release", "diag"),
                new Opt("log", false, "full", "full", "warn"),
            };
        }

        public static bool TryPrecompileJobs(string value, out int jobs)
        {
            return int.TryParse(value.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out jobs) && jobs > 0;
        }

        // The switch set tested on a 12 GB RTX card (see scripts\play-foxhound.ps1 for what each is).
        static readonly string[] Base = {
            "VICTORY_THIN=1", "VICTORY_JOIN_PARTS=8", "VICTORY_RELAY=2", "VICTORY_RELAY_COPY=1", "VICTORY_WIDE_BACK=1",
            "VICTORY_CARD_REHASH_RUNS=1", "VICTORY_JOIN_COPIES=1", "VICTORY_CARD_STEPS=2", "VICTORY_CARD_AWAKE=1",
            "VICTORY_CARD_BUFFERS_MIN_KB=64", "VICTORY_INDIRECT_WINDOW=1", "VICTORY_INDIRECT_BATCH=2", "VICTORY_UPLOAD_AHEAD=1",
            "VICTORY_SHOW_AFTER=1", "VICTORY_MAP_THREADS=1", "VICTORY_WC_NO_BACK=1", "VICTORY_WC_NO_BACK_MIN_KB=1024",
            "VICTORY_SOFT_VIEWS=copies", "VICTORY_TEXTURE_POOL=1", "VICTORY_RIPE_BLOCKS=0", "VICTORY_TEXTURE_NO_WAIT=1",
            "VICTORY_TEXTURE_CATCHUP=0", "VICTORY_TEXTURE_STAGE_MS=24", "VICTORY_LEVELS_ON_DEMAND=0", "VICTORY_PRELUDE_UPLOADS=1",
            "VICTORY_SHOW_NEW_LATER=1", "VICTORY_POOL_SMALL=0", "VICTORY_TABLED_REREAD=1", "VICTORY_QUEUE_HOST_TEXTURES=0",
            // A frame's texture passes within 8 ms together; helpers woken at each submission's start (PR #13).
            "VICTORY_TEXSPK_PASS_MS=8", "VICTORY_PASSES_HOT=1",
            // Submissions prepared while the one before is sent, the write watch asked beside the first steps,
            // card steps' slots on the sender (v0.8.2; measured with DLSS Balanced and 60 fps on a 12 GB RTX card).
            "VICTORY_SUBMIT_SPLIT=1", "VICTORY_ASK_FIRST=1", "VICTORY_OFF_LINE=1",
            // Write faults open guarded blocks without the guards' lock (issue #8): the title's threads
            // waited 13-17 ms a frame for it; frame time 2-3 % lower (runs mem5/mem6).
            "VICTORY_FAULT_UNLOCKED=1",
            // Stores of the title's into guarded memory done beside the guard, and blocks written again and again
            // left open for 50 ms (session opt1, 2026-11-28, 34 A/B phases: waits for the guards 8.7 -> 2.5 ms a
            // frame, changes of protection 14.3 -> 8.7 ms; on in every short launch after it, no fault seen).
            "VICTORY_STORE_BESIDE=1", "VICTORY_GUARD_HOT=50",
            "VICTORY_HEAP_SYNC_FIRST=1", "VICTORY_SYNC_IN_PLACE=1", "VICTORY_SPANS_QUICK=1", "VICTORY_SYNC_FINE=1",
            "VICTORY_HEAP_SYNC_AT_SUBMIT=1", "VICTORY_HELPER_PRIORITY=1", "VICTORY_AMBIENT=0.8", "VICTORY_AMBIENT_AIR=1.5",
            "VICTORY_AMBIENT_SPECULAR=1", "VICTORY_EARLY_DEPTH=1",
            "VICTORY_PIPELINE_BOOK=1",
            // A slot written with another texture keeps showing the one it showed (any of the same dimension)
            // until the new one is up; the texture queue taken as a snapshot; texture passes of 24 ms (and,
            // with more than 16 GB of RAM, memory pressure by the PC's own size: below). Short drives at
            // Recommended on a 12 GB RTX card, median / slowest tenth fps: 19.9 / 17.1 without them, 25.1 / 18.9
            // with all four. Each is turned back in "Further switches" (KEEP_SHOWN=1, QUEUE_SNAPSHOT=0,
            // TEXTURE_STAGE_MS=16, PRESSURE_RELATIVE=0).
            "VICTORY_KEEP_SHOWN=2", "VICTORY_QUEUE_SNAPSHOT=1",
        };

        // Switches that do not change a shader's translation: left out of the stamp that decides
        // whether the shaders are gone through again. (VICTORY_BVH_BUILDER is not among them: the
        // shadow rays are translated by it, and the shader cache keys on it. Nor is VICTORY_HW_RT: its ray
        // queries are to be translated in. So a change of the "Ray tracing" row goes through the shaders again.)
        public static readonly string[] NotOfShaders = {
            "VICTORY_DLSS", "VICTORY_DLSS_MODE", "VICTORY_DLSS_PRESET", "VICTORY_FRAMEGEN", "VICTORY_STREAMLINE_DIR", "VICTORY_FIDELITYFX_DIR", "VICTORY_VRAM_BUDGET_MB",
            "VICTORY_FRAME_INTERVAL_MS", "VICTORY_RECORD", "VICTORY_LOG", "VICTORY_GAME_DIR", "VICTORY_LEVELS_ON_DEMAND", "VICTORY_RIPE_BLOCKS",
            "VICTORY_AMBIENT", "VICTORY_AMBIENT_AIR", "VICTORY_AMBIENT_SPECULAR", "VICTORY_AMBIENT_FLOOR", "VICTORY_AMBIENT_SPECULAR_LAYERS", "VICTORY_DISPLAY", "VICTORY_LAUNCHER_KEYS", "VICTORY_CONTROLS_FILE",
            "VICTORY_PLACED_ORDER", "VICTORY_FRAMEGEN_FRAMES", "VICTORY_DATA_DIR", "VICTORY_GAMERTAG", "VICTORY_TEARING", "VICTORY_FSR_FRAMEGEN", "VICTORY_LEAVE_OUT", "VICTORY_LEAVE_OUT_PROFILE", "VICTORY_MAP_ONCE", "VICTORY_HELPER_PRIORITY", "VICTORY_FG_RECT", "VICTORY_FG_BARS_CLEAR", "VICTORY_BCPACK_SAMPLES", "VICTORY_WATER_LEAVE_OUT", "VICTORY_TITLE_EXE", "VICTORY_BCPACK_TABLES",
            "VICTORY_COMMIT_GROWTH",
            "VICTORY_MESH_ONE_DIM",
            "VICTORY_HID_PADS", "VICTORY_FRAMEGEN_RESERVE_MB", "VICTORY_PANEL", "VICTORY_MEMORY_MAP", "VICTORY_DLSS_SHED",
            "VICTORY_SPARE_WARM_MB", "VICTORY_LOW_SPARE_MB", "VICTORY_TITLE_SPARE_MB",
            "VICTORY_NEUTRAL_PENDING",
            "VICTORY_AMBIENT_FILTER",
            "VICTORY_FSR_UPSCALE", "VICTORY_FSR_SHARPNESS", "VICTORY_FSR_VERSION", "VICTORY_FSR_FRAMEGEN_VERSION", "VICTORY_FRAMEGEN_MIN_FPS",
            "VICTORY_DSTORAGE_LOG", "VICTORY_DSTORAGE_LOG_MEM_KB", "VICTORY_DSTORAGE_TRACE", "VICTORY_DSTORAGE_WORKERS", "VICTORY_DSTORAGE_PRIORITY",
            "VICTORY_DSTORAGE_IO", "VICTORY_DSTORAGE_HALF", "VICTORY_DSTORAGE_RETRIES", "VICTORY_DSTORAGE_STAGING_MB", "VICTORY_CARD_ROOM_FOR_TARGETS_MADE_MB", "VICTORY_CARD_ROOM_FOR_TARGETS_AFTER_MB", "VICTORY_WINDOW_KB", "VICTORY_WINDOW_TAILS", "VICTORY_ASK_NEAR", "VICTORY_LIST_UPLOAD_FLOOR", "VICTORY_FILE_BUFFERED", "VICTORY_FIT_BARS", "VICTORY_FIT_AS", "VICTORY_QUERY_COUNT", "VICTORY_WARM_BAD_SKIP", "VICTORY_MARK_KEY",
            "VICTORY_STALE_TEXTURES", "VICTORY_FLIP_REQUEUE", "VICTORY_TEXTURE_LOOK_MS", "VICTORY_NEUTRAL_ALPHA", "VICTORY_QUERIES",
            "VICTORY_CARD_STEPS_ASIDE",
            "VICTORY_KEEP_SHOWN", "VICTORY_PRESSURE_RELATIVE", "VICTORY_QUEUE_SNAPSHOT", "VICTORY_TEXTURE_STAGE_MS", "VICTORY_MENU_LANGUAGE",
        };

        public static bool SeriesS(Store s) { return s.Get("resolution", "1440") == "1080"; }

        public static readonly string CaptureDir = Path.Combine(Store.Dir, "captures");

        public static bool DiagThere() { return File.Exists(Path.Combine(Path.GetDirectoryName(Application.ExecutablePath), "victory-diag.exe")); }

        public static bool Diag(Store s) { return s.Get("build", "release") == "diag" && DiagThere(); }

        public static string StreamlineDir(Store s)
        {
            string dir = s.Get("streamline_dir", "");
            return dir.Length > 0 && File.Exists(Path.Combine(dir, "sl.interposer.dll")) ? dir : "";
        }

        // AMD's FidelityFX DLLs FSR needs (the player's own copy of the SDK: never shipped here).
        public static readonly string[] FfxDlls = { "amd_fidelityfx_upscaler_dx12.dll", "amd_fidelityfx_loader_dx12.dll", "amd_fidelityfx_framegeneration_dx12.dll" };

        // Why `dir` cannot serve FSR, or null: each DLL there and signed by AMD.
        public static string FfxProblem(string dir)
        {
            if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) return Locale.Text("gui.fidelityfx.path_unset");
            foreach (string dll in FfxDlls)
            {
                string path = Path.Combine(dir, dll);
                if (!File.Exists(path)) return Locale.Text("gui.fidelityfx.missing_file", dll);
                if (!Trust.SignedBy(path, "Advanced Micro Devices")) return Locale.Text("gui.fidelityfx.invalid_signature", dll);
            }
            return null;
        }

        // The folder at or below `folder` (at most `depth` down) holding AMD's upscaler DLL.
        public static string FfxFolder(string folder, int depth)
        {
            try
            {
                if (File.Exists(Path.Combine(folder, FfxDlls[0]))) return folder;
                if (depth == 0) return null;
                foreach (string sub in Directory.GetDirectories(folder))
                {
                    string found = FfxFolder(sub, depth - 1);
                    if (found != null) return found;
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            return null;
        }

        // The FidelityFX folder chosen, if it still serves FSR ("": none).
        public static string FidelityFxDir(Store s)
        {
            string dir = s.Get("fidelityfx_dir", "");
            return FfxProblem(dir) == null ? dir : "";
        }

        // Where the layer keeps its caches unless told otherwise (victory-core's default).
        public static readonly string DefaultCacheDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "victory", "cache");

        // The cache folder chosen in the launcher, if it is still there ("": the default).
        public static string CacheDir(Store s)
        {
            string dir = s.Get("cache_dir", "");
            return dir.Length > 0 && Directory.Exists(dir) ? dir : "";
        }

        public static bool DlssUsable(Store s, Card card)
        {
            return StreamlineDir(s).Length > 0 && (card.Nvidia || card.Gb == 0);
        }

        // The title profile for the chosen game (victory.exe title-profile status): "loaded <folder>",
        // "other-version <folder>", "refused <folder>: <why>", "not-loaded", or why it could not be asked.
        public static string ProfileState = "not-loaded";
        public static bool ProfileLoaded { get { return ProfileState.StartsWith("loaded "); } }

        // Series S calls FidelityFX at its stock render size. Series X needs the profile's upscaler path.
        public static bool HasUpscalerRoute(Store s) { return ProfileLoaded || SeriesS(s); }

        public static Dictionary<string, string> Environment_(Store s, Card card)
        {
            Dictionary<string, string> env = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (string kv in Base) { int eq = kv.IndexOf('='); env[kv.Substring(0, eq)] = kv.Substring(eq + 1); }
            string res = s.Get("resolution", "1440");
            if (res == "3440" && ProfileLoaded) env["VICTORY_NATIVE_ULTRAWIDE"] = "1";
            else if (res == "1200" && ProfileLoaded) env["VICTORY_NATIVE_OUTPUT"] = "1920x1200";
            else if (res == "1440" && ProfileLoaded) env["VICTORY_NATIVE_1440P"] = "1";
            bool upscalerRoute = HasUpscalerRoute(s);
            string dlss = upscalerRoute ? s.Get("dlss", "balanced") : "off";
            // Frame generation held off under 30 fps only when the player asks for it.
            if (s.Get("fg_min", "on") == "30") env["VICTORY_FRAMEGEN_MIN_FPS"] = "30";
            // FSR on the PC: the title's upscaling, when DLSS is not on (the layer takes one or the other).
            string fsr = upscalerRoute ? s.Get("fsr", "off") : "off";
            string ffx = FidelityFxDir(s);
            if (ffx.Length > 0) env["VICTORY_FIDELITYFX_DIR"] = ffx;
            if (fsr != "off" && ffx.Length > 0 && !(dlss != "off" && DlssUsable(s, card)))
            {
                // AMD's PC upscaler in DLSS's place: the scene at the DLSS mode's scale (Quality unless set).
                env["VICTORY_FSR_UPSCALE"] = "1";
                if (fsr == "3") env["VICTORY_FSR_VERSION"] = "3";
            }
            if (dlss != "off" && DlssUsable(s, card))
            {
                env["VICTORY_DLSS"] = "1";
                env["VICTORY_DLSS_MODE"] = dlss;
                env["VICTORY_STREAMLINE_DIR"] = StreamlineDir(s);
                string fg = s.Get("framegen", "0");
                if (fg == "1" || fg == "3" || fg == "4" || fg == "5" || fg == "6")
                {
                    env["VICTORY_FRAMEGEN"] = "1";
                    // 3x to 6x: Multi Frame Generation, RTX 50 only (the layer asks no more than the card can).
                    if (fg != "1" && card.Rtx50) env["VICTORY_FRAMEGEN_FRAMES"] = fg;
                }
            }
            double limit;
            if (double.TryParse(s.Get("vram", "auto"), out limit)) env["VICTORY_VRAM_BUDGET_MB"] = ((int)(limit * 1024)).ToString();
            string textures = s.Get("textures", "auto");
            // (auto was "on demand under 11 GB" until 2026-11-28: on a 6 GB card it left a first scene's textures and
            // models missing, ~19,600 waiting; off, as the layer's default, they load)
            if (textures == "ondemand") env["VICTORY_LEVELS_ON_DEMAND"] = "1";
            env["VICTORY_AMBIENT"] = s.Get("ambient", "0.8");
            // Software ray tracing: the program's structure builder and its traces run as translated shaders
            // (the stand-in light turns itself off while the builder runs: ambient.rs on()).
            string rt = s.Get("rt", "off");
            if (rt == "software") env["VICTORY_BVH_BUILDER"] = "1";
            // Hardware ray tracing, only while the choice is shown (a value kept from a build that showed it does
            // nothing otherwise). No budget is set here: the layer sizes the structures' memory to each card itself.
            else if (rt == "hardware" && HwRtShown) env["VICTORY_HW_RT"] = "1";
            env["VICTORY_DISPLAY"] = s.Get("display", "fullscreen");
            if (s.Get("pads", "direct") == "windows") env["VICTORY_HID_PADS"] = "0";
            if (s.Get("stats", "off") == "on") env["VICTORY_PANEL"] = "1";
            // PCs with 16 GB of RAM (Windows reports a little less): the layer's windows on title memory 1 MiB
            // apart instead of 4 MiB, with their tails trimmed. On a 16 GB laptop (a tester's measurement) the
            // windows went from 3,400 to 2,598 MB and the memory shared with the card from 6.0 to 5.2 GB. Extra
            // switches set below still override these.
            double ramGb = MemoryCheck.RamGb();
            if (ramGb > 0 && ramGb <= 16.5) { env["VICTORY_WINDOW_KB"] = "1024"; env["VICTORY_WINDOW_TAILS"] = "1"; }
            // More than 16 GB: memory pressure judged by the PC's own size (measured with 32 GB; a PC with 16 GB
            // keeps the old rule, as it was not measured there).
            if (ramGb > 16.5) env["VICTORY_PRESSURE_RELATIVE"] = "1";
            // Water without its tiled light (the two programs that leave black tiles on NVIDIA).
            if (s.Get("water", "light") == "nopatches") env["VICTORY_WATER_LEAVE_OUT"] = "1";
            // Lossless Scaling (an app the player starts): DLSS Frame Generation off (the DLSS block above sets it only
            // for 1, 3 and 4), borderless full screen, and frames shown at the next refresh, so its capture of the
            // window gets whole frames.
            // AMD FSR 3 frame generation (the layer checks AMD's signatures; without the files it stays off and says so).
            if (s.Get("framegen", "0") == "fsr" && ffx.Length > 0 && upscalerRoute)
            {
                env["VICTORY_FSR_FRAMEGEN"] = "1";
                // Generation kept inside the picture, the letterbox bars cleared (VIctory-NVIDIA 12e9a1c9).
                env["VICTORY_FG_RECT"] = "auto";
                env["VICTORY_FG_BARS_CLEAR"] = "1";
            }
            if (s.Get("framegen", "0") == "lossless")
            {
                // As in the one Lossless Scaling session that did not freeze the development PC (2026-11-30): a window
                // (the app scales it), our helper threads at normal priority, frames at the next refresh, and 2.5 GB of
                // the card left to the app when the card's memory is set to automatic.
                env["VICTORY_DISPLAY"] = "windowed";
                env["VICTORY_TEARING"] = "0";
                env["VICTORY_HELPER_PRIORITY"] = "0";
                if (!env.ContainsKey("VICTORY_VRAM_BUDGET_MB") && card.Gb > 4) env["VICTORY_VRAM_BUDGET_MB"] = ((int)((card.Gb - 2.5) * 1024)).ToString();
            }
            env["VICTORY_LAUNCHER_KEYS"] = "1";
            if (!File.Exists(ControlSet.FilePath)) new ControlSet().Save();
            env["VICTORY_CONTROLS_FILE"] = ControlSet.FilePath;
            if (CacheDir(s).Length > 0) env["VICTORY_CACHE_DIR"] = CacheDir(s);
            string fps = s.Get("fps", "title");
            if (fps == "40") env["VICTORY_FRAME_INTERVAL_MS"] = "25";
            else if (fps == "60") env["VICTORY_FRAME_INTERVAL_MS"] = "16.667";
            // No limit: our clock does not wait, and with the profile's frame_rate group the program gets rate 0, its own
            // "no limit" (victory_loader::frame_rate::title_rate).
            else if (fps == "none") env["VICTORY_FRAME_INTERVAL_MS"] = "0";
            // Profiles 2-4: saves and settings in a data folder of their own (issue #11).
            string profile = s.Get("profile", "1");
            if (profile == "2" || profile == "3" || profile == "4")
            {
                env["VICTORY_DATA_DIR"] = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "victory", "data-profile" + profile);
                env["VICTORY_GAMERTAG"] = "Player " + profile;
            }
            env["VICTORY_LOG"] = s.Get("log", "full") == "warn" ? "warn" : "info";
            if (Diag(s)) env["VICTORY_RECORD"] = CaptureDir;
            foreach (string raw in s.Get("extra", "").Split('\n'))
            {
                string line = raw.Trim();
                int eq = line.IndexOf('=');
                if (eq <= 0 || line.StartsWith("#")) continue;
                string name = line.Substring(0, eq).Trim();
                if (!name.StartsWith("VICTORY_", StringComparison.OrdinalIgnoreCase)) name = "VICTORY_" + name;
                env[name.ToUpperInvariant()] = line.Substring(eq + 1).Trim();
            }
            return env;
        }

        // The title's executable in a folder (or one folder below it); null: none or several.
        public static string FindExecutable(string folder)
        {
            try
            {
                string found = OneExecutable(folder);
                if (found != null) return found;
                foreach (string sub in Directory.GetDirectories(folder))
                {
                    found = OneExecutable(sub);
                    if (found != null) return found;
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            return null;
        }

        static string OneExecutable(string folder)
        {
            string[] exes;
            try { exes = Directory.GetFiles(folder, "*.exe"); }
            catch (IOException) { return null; }
            catch (UnauthorizedAccessException) { return null; }
            if (exes.Length == 1) return exes[0];
            string game = null;
            int games = 0;
            foreach (string e in exes)
                if (Path.GetFileName(e).StartsWith("game", StringComparison.OrdinalIgnoreCase)) { game = e; games++; }
            return games == 1 ? game : null;
        }
    }

    // The "Recommended settings" button: looks at the graphics card (model, memory), the monitor (pixels, refresh
    // rate), the RAM, the processor's threads and Windows' GPU scheduling, and picks the lists' values for the
    // highest frame rate that keeps the picture. Measured on one PC only (a 12 GB RTX card, 1440p, 32 GB,
    // 16 threads): what is chosen for other hardware follows the rules below, not tests, and the window says so.
    static class Recommended
    {
        // 6 GB and under: DLSS Ultra Performance once the small-card profile shows the scene's size limits such cards.
        static readonly bool SmallUltra = false;

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct DevMode
        {
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string DeviceName;
            public short SpecVersion, DriverVersion, Size, DriverExtra;
            public int Fields, PositionX, PositionY, DisplayOrientation, DisplayFixedOutput;
            public short Color, Duplex, YResolution, TTOption, Collate;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string FormName;
            public short LogPixels;
            public int BitsPerPel, PelsWidth, PelsHeight, DisplayFlags, DisplayFrequency;
            public int ICMMethod, ICMIntent, MediaType, DitherType, Reserved1, Reserved2, PanningWidth, PanningHeight;
        }

        [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern bool EnumDisplaySettingsW(string device, int mode, ref DevMode dm);

        // The primary monitor's mode in real pixels (whatever Windows' scaling is) and its refresh rate; zeros: not known.
        public static void Monitor(out int width, out int height, out int hz)
        {
            width = height = hz = 0;
            try
            {
                DevMode dm = new DevMode();
                dm.Size = (short)Marshal.SizeOf(typeof(DevMode));
                if (EnumDisplaySettingsW(null, -1, ref dm)) { width = dm.PelsWidth; height = dm.PelsHeight; hz = dm.DisplayFrequency; }
            }
            catch (Exception) { }
        }

        // 20, 30, 40, 50 for a GeForce RTX card of that series; 0: another card.
        static int RtxSeries(Card card)
        {
            if (!card.Nvidia) return 0;
            System.Text.RegularExpressions.Match m = System.Text.RegularExpressions.Regex.Match(card.Name, @"RTX\s*(\d\d)\d\d");
            return m.Success ? int.Parse(m.Groups[1].Value) : 0;
        }

        // Windows' hardware-accelerated GPU scheduling, which DLSS Frame Generation needs: 1 on, 0 off, -1 not known.
        static int GpuScheduling()
        {
            try
            {
                using (RegistryKey k = Registry.LocalMachine.OpenSubKey(@"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"))
                {
                    object v = k == null ? null : k.GetValue("HwSchMode");
                    if (v == null) return -1;
                    return Convert.ToInt32(v) == 2 ? 1 : 0;
                }
            }
            catch (Exception) { return -1; }
        }

        // What was found, the values to set (list key, value) in the lists' order, and what the user should know.
        public static List<KeyValuePair<string, string>> For(Store store, Card card, out string found, List<string> notes)
        {
            int width, height, hz;
            Monitor(out width, out height, out hz);
            double ram = MemoryCheck.RamGb();
            int threads = Environment.ProcessorCount;
            string missing = Locale.Text("gui.hardware.not_found");
            string monitor = width > 0 ? (hz > 1 ? Locale.Text("gui.hardware.monitor_hz", width, height, hz) : Locale.Text("gui.hardware.monitor", width, height)) : missing;
            found = Locale.Text("gui.recommend.detected",
                card.Gb > 0 ? Locale.Text("gui.hardware.card", card.Name, card.Gb) : missing,
                monitor,
                // Windows reports a little less than is installed: 31.2 of 32 GB.
                ram > 0 ? Locale.Text("gui.hardware.memory", Math.Ceiling(ram)) : missing,
                threads);
            List<KeyValuePair<string, string>> picks = new List<KeyValuePair<string, string>>();
            // The console profile and the output: by the card's memory, then by the monitor (v0.8.2 tiers; measured on a
            // 12 GB card only, the others follow from memory use: the Series X profile takes about 11.6 GB at 1440p).
            bool profile = Settings.ProfileLoaded;
            string res = store.Get("resolution", "1440");
            if (card.Gb <= 0) notes.Add(Locale.Text("gui.recommend.gpu_missing"));
            else if (card.Gb < 10)
            {
                res = "1080";
                notes.Add(Locale.Text("gui.recommend.gpu_low", card.Gb));
            }
            // The PC's memory decides too: on the tested PC (32 GB, 2026-12-01) the game held 27 to 28 GB with the
            // Series X profile within two minutes, which a PC of the 16 GB class can only page (foxhound#285, #297).
            // Under 20 GB (Windows reports a little less than is installed, and 24 GB PCs are left alone): Series S,
            // whatever the card. Series S is lighter, not light: measured the same day it held 22 to 25 GB within
            // two minutes (card budgets of 6, 8 and 12 GB) and 27.5 GB after five minutes of play, so a 16 GB PC
            // pages with either profile; the note says so.
            else if (ram > 0 && ram < 20)
            {
                res = "1080";
                notes.Add(Locale.Text("gui.recommend.ram_series_s", Math.Ceiling(ram)));
            }
            else if (card.Gb >= 15.5 && height >= 2160)
            {
                res = "4k";
                notes.Add(Locale.Text("gui.recommend.gpu_4k"));
            }
            else
            {
                res = "1440";
                if (profile && height > 0 && height < 1440) notes.Add(Locale.Text("gui.recommend.monitor_scale", width, height));
                else if (profile && height >= 2160) notes.Add(Locale.Text("gui.recommend.gpu_4k_upscale"));
            }
            if (profile || res == "1080" || res == "4k") picks.Add(new KeyValuePair<string, string>("resolution", res));
            // DLSS: the scene's size. The processor is the limit on the tested PC, so the sharper modes cost little.
            bool upscalerRoute = profile || res == "1080";
            bool usable = upscalerRoute && Settings.DlssUsable(store, card);
            int series = RtxSeries(card);
            bool generate = false;
            if (usable)
            {
                // Under 10 GB: Performance (memory); 10 to 19 GB: Balanced (4K: Performance); 20 GB and more: Quality (4K: Balanced).
                // (6 GB and under, `small`: Ultra Performance once the small-card profile shows the scene's size is
                // what limits such cards; until then Performance, as for every card under 10 GB.)
                bool small = card.Gb > 0 && card.Gb < 7;
                string mode = small && SmallUltra ? "ultraperformance"
                    : card.Gb > 0 && card.Gb < 10 ? "performance"
                    : card.Gb >= 19.5 ? (res == "4k" ? "balanced" : "quality")
                    : res == "4k" ? "performance" : "balanced";
                picks.Add(new KeyValuePair<string, string>("dlss", mode));
                // Frame Generation: left off. Until v0.8.2 it held the title at 14 fps on the tested PC (the present
                // call blocked about 67 ms a frame; foxhound#153); since v0.8.3 it shows 60 frames for 30 rendered
                // there (2026-12-01, 12 GB card), and the layer leaves a sixteenth of the card's budget (256 to
                // 512 MB) free for it. Still off here: it costs card memory, and it was tested on one card only.
                // The owner's rule (2026-12-02): frame generation only where a steady 30 frames are rendered without
                // it; generated frames over fewer feel worse than they look. Under 10 GB of card memory (the Series S
                // profile, DLSS Performance) the rendered rate was not shown to hold 30, so it stays off and the note
                // says to leave it off.
                if (series >= 40 && card.Gb > 0 && card.Gb < 10)
                    notes.Add(Locale.Text("gui.recommend.framegen_low"));
                else if (series >= 40)
                    notes.Add(Locale.Text("gui.recommend.framegen_off"));
                picks.Add(new KeyValuePair<string, string>("framegen", generate ? "1" : "0"));
            }
            else if (upscalerRoute && card.Nvidia && series >= 20 && Settings.StreamlineDir(store).Length == 0)
                notes.Add(Locale.Text("gui.recommend.dlss_unavailable"));
            // 60: the title's limit lifted. On the tested PC (2026-11-30, 300 s from the bench save) gameplay went from
            // 30.0 to 38.8 fps median (never under 33.5 there), busy scenes from 30.0 to 31.7, the picture the same.
            // The two stops with 60 (issue #9) were PCs short of memory for programs: 60 only with 30 GB of RAM or
            // more and 12 processor threads or more.
            // v0.8.2 (user's choice, 2026-11-30): a steady 30 is recommended for everyone; 60 raises light scenes
            // only and makes the rate swing between them and busy ones.
            picks.Add(new KeyValuePair<string, string>("fps", "title"));
            if (ram >= 30 && threads >= 12) notes.Add(Locale.Text("gui.recommend.fps_30_fast"));
            else notes.Add(Locale.Text("gui.recommend.fps_30"));
            picks.Add(new KeyValuePair<string, string>("vram", "auto"));
            picks.Add(new KeyValuePair<string, string>("textures", "auto"));
            picks.Add(new KeyValuePair<string, string>("ambient", "0.8"));
            // v0.8.2 fixed the water's dark blocks: its lighting is on again for everyone.
            picks.Add(new KeyValuePair<string, string>("water", "light"));
            if (profile && card.Amd) notes.Add(Locale.Text("gui.recommend.gpu_amd"));
            if (generate) notes.Add(Locale.Text("gui.recommend.framegen_on"));
            if (ram > 0 && ram < 30) notes.Add(Locale.Text("gui.recommend.ram_low", ram));
            if (threads < 12) notes.Add(Locale.Text("gui.recommend.threads_low", threads));
            return picks;
        }

        // Shows what was found and what would change, and sets it if the user agrees. Whether anything was set.
        // `quiet`: nothing is shown when the settings are the recommended ones already (the first start's look).
        public static bool Ask(IWin32Window owner, Store store, Card card, bool quiet)
        {
            string found;
            List<string> notes = new List<string>();
            List<KeyValuePair<string, string>> picks = For(store, card, out found, notes);
            Opt[] options = Settings.Options(card);
            StringBuilder text = new StringBuilder();
            text.Append(Locale.Text("gui.recommend.overview", found));
            int changes = 0;
            foreach (KeyValuePair<string, string> pick in picks)
            {
                Opt o = Array.Find(options, delegate(Opt x) { return x.Key == pick.Key; });
                if (o == null) continue;
                int to = Array.IndexOf(o.Values, pick.Value), from = Array.IndexOf(o.Values, store.Get(o.Key, o.Otherwise));
                if (to < 0) continue;
                string[] names = o.Names(card);
                text.Append(Locale.Text("gui.recommend.entry", Locale.Text(o.LabelKey), names[to]));
                if (from != to)
                {
                    changes++;
                    text.Append(Locale.Text("gui.recommend.previous", from < 0 ? "?" : names[from]));
                }
                text.Append("\n");
            }
            if (notes.Count > 0)
            {
                text.Append(Locale.Text("gui.recommend.notes"));
                foreach (string note in notes) text.Append("- ").Append(note).Append("\n");
            }
            text.Append(Locale.Text("gui.recommend.tested"));
            if (changes == 0)
            {
                if (quiet) return false;
                MessageBox.Show(owner, text + Locale.Text("gui.recommend.already"), Locale.Text("gui.recommend.title"), MessageBoxButtons.OK, MessageBoxIcon.Information);
                return false;
            }
            if (MessageBox.Show(owner, text + (changes == 1
                    ? Locale.Text("gui.recommend.confirm_one")
                    : Locale.Text("gui.recommend.confirm_many", changes)),
                    Locale.Text("gui.recommend.title"), MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
                return false;
            foreach (KeyValuePair<string, string> pick in picks) store.Set(pick.Key, pick.Value);
            store.Save();
            return true;
        }
    }

    // Display scaling (issue #38). The forms are laid out by hand in pixels of a 96-DPI screen, while their
    // fonts, given in points, grow with the display's scaling; at 150 % the text no longer fitted its places.
    // Each form's finished layout is scaled once by the display's DPI before it is shown (WinForms' own
    // automatic scaling is off, so nothing is scaled twice). FOXHOUND_TEST_DPI=<dpi> lays the windows out as
    // at that DPI on any screen (fonts made bigger to match), to check them without changing Windows.
    static class Scaling
    {
        static readonly float screen = ScreenDpi();
        public static readonly float Dpi = TestDpi() > 0 ? TestDpi() : screen;

        static float ScreenDpi()
        {
            try { using (Graphics g = Graphics.FromHwnd(IntPtr.Zero)) return g.DpiX > 0 ? g.DpiX : 96f; }
            catch (Exception) { return 96f; }
        }

        static float TestDpi()
        {
            float v;
            string t = Environment.GetEnvironmentVariable("FOXHOUND_TEST_DPI");
            return t != null && float.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out v) && v >= 72f && v <= 480f ? v : 0f;
        }

        // A font of `points` as it looks at Dpi (the screen's own unless testing).
        public static Font Font(string name, float points)
        {
            return new Font(name, points * Dpi / screen);
        }

        public static void Fit(Form f)
        {
            float k = Dpi / 96f;
            Point at = f.Location;
            Size before = f.ClientSize;
            if (Math.Abs(k - 1f) >= 0.01f)
            {
                f.Scale(new SizeF(k, k));
                f.Location = at;
            }
            // A window taller or wider than the screen's working area (a small screen, or large scaling) is
            // cut to it, and what does not fit is reached by scrolling, so the Play row can always be reached.
            Size full = new Size((int)Math.Round(before.Width * k), (int)Math.Round(before.Height * k));
            Rectangle work = Screen.FromPoint(at).WorkingArea;
            int chromeW = f.Width - f.ClientSize.Width, chromeH = f.Height - f.ClientSize.Height;
            bool tall = full.Height + chromeH > work.Height;
            bool wide = full.Width + chromeW > work.Width;
            if (tall || wide)
            {
                // Room for the vertical scroll bar, so a window that only lacks height scrolls up and down only.
                int bar = tall ? SystemInformation.VerticalScrollBarWidth : 0;
                f.Size = new Size(Math.Min(full.Width + chromeW + bar, work.Width), Math.Min(full.Height + chromeH, work.Height));
                f.AutoScroll = true;
                f.AutoScrollMinSize = full;
                f.Location = new Point(Math.Max(work.Left, Math.Min(f.Left, work.Right - f.Width)),
                                       Math.Max(work.Top, Math.Min(f.Top, work.Bottom - f.Height)));
            }
        }
    }

    class ScaledForm : Form
    {
        bool fitted;

        protected override void OnLoad(EventArgs e)
        {
            if (!fitted) { fitted = true; Scaling.Fit(this); }
            base.OnLoad(e);
        }
    }

    static class Theme
    {
        public static readonly Color Back = Color.FromArgb(24, 26, 31);
        public static readonly Color Panel = Color.FromArgb(34, 37, 44);
        public static readonly Color Text = Color.FromArgb(232, 234, 238);
        public static readonly Color Dim = Color.FromArgb(160, 166, 178);
        public static readonly Color Accent = Color.FromArgb(232, 142, 48);
        public static readonly Color Good = Color.FromArgb(120, 200, 130);
        public static readonly Font Body = Scaling.Font("Segoe UI", 9.5f);
        public static readonly Font Small = Scaling.Font("Segoe UI", 8.5f);
        public static readonly Font Head = Scaling.Font("Segoe UI Semibold", 17f);

        public static Button Button(string key, bool accent)
        {
            Button b = new Button();
            Locale.Bind(b, key);
            b.FlatStyle = FlatStyle.Flat;
            b.FlatAppearance.BorderColor = accent ? Accent : Color.FromArgb(70, 75, 88);
            b.BackColor = accent ? Accent : Panel;
            b.ForeColor = accent ? Color.Black : Text;
            b.Font = accent ? Scaling.Font("Segoe UI Semibold", 10.5f) : Body;
            b.Height = 34;
            return b;
        }

        public static Label Label(string key, Font font, Color color)
        {
            Label l = new Label();
            Locale.Bind(l, key); l.Font = font; l.ForeColor = color; l.BackColor = Color.Transparent; l.AutoSize = true;
            return l;
        }
    }

    // A folder asked for by its path (typed or pasted) or through the folder picker (Browse): foxhound#94, #162.
    class FolderForm : ScaledForm
    {
        readonly TextBox box = new TextBox();

        string Chosen { get { return box.Text.Trim().Trim('"').Trim(); } }

        FolderForm(string description, string start, bool newFolder)
        {
            Locale.Bind(this, "gui.brand");
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false; MinimizeBox = false; ShowInTaskbar = false;
            StartPosition = FormStartPosition.CenterParent;
            BackColor = Theme.Back;
            AutoScaleMode = AutoScaleMode.None;
            ClientSize = new Size(640, 210);
            Label what = Theme.Label("", Theme.Body, Theme.Text);
            what.Text = description;
            what.AutoSize = false; what.Location = new Point(20, 14); what.Size = new Size(600, 84);
            Label how = Theme.Label("gui.folder.hint", Theme.Small, Theme.Dim);
            how.Location = new Point(20, 102);
            box.Font = Theme.Body; box.Location = new Point(20, 124); box.Width = 490;
            box.BackColor = Theme.Panel; box.ForeColor = Theme.Text; box.BorderStyle = BorderStyle.FixedSingle;
            box.Text = start ?? "";
            Button browse = Theme.Button("gui.folder.browse", false);
            browse.Location = new Point(520, 120); browse.Width = 100;
            browse.Click += delegate
            {
                using (FolderBrowserDialog d = new FolderBrowserDialog())
                {
                    d.Description = description;
                    d.ShowNewFolderButton = newFolder;
                    if (Directory.Exists(Chosen)) d.SelectedPath = Chosen;
                    if (d.ShowDialog(this) == DialogResult.OK) box.Text = d.SelectedPath;
                }
            };
            Button ok = Theme.Button("gui.folder.ok", true);
            ok.Location = new Point(410, 162); ok.Width = 100; ok.DialogResult = DialogResult.OK;
            Button cancel = Theme.Button("gui.loading.cancel", false);
            cancel.Location = new Point(520, 162); cancel.Width = 100; cancel.DialogResult = DialogResult.Cancel;
            AcceptButton = ok; CancelButton = cancel;
            Controls.AddRange(new Control[] { what, how, box, browse, ok, cancel });
        }

        // The folder given, null when the dialog was left or nothing was entered.
        public static string Ask(IWin32Window owner, string description, string start, bool newFolder)
        {
            using (FolderForm f = new FolderForm(description, start, newFolder))
                return f.ShowDialog(owner) == DialogResult.OK && f.Chosen.Length > 0 ? f.Chosen : null;
        }
    }

    // The rows of options: a label, a list, and (in the F1 menu) when a change takes effect.
    class OptionsPanel : Panel
    {
        readonly Store store;
        readonly Card card;
        readonly Opt[] options;
        readonly Dictionary<string, ComboBox> boxes = new Dictionary<string, ComboBox>();
        readonly Dictionary<string, string[]> available = new Dictionary<string, string[]>();
        readonly Dictionary<string, string> atStart = new Dictionary<string, string>();
        bool filling;
        public readonly TextBox Hint;
        Opt shownOption;
        string shownHint;
        public event Action<Opt> Changed;

        public OptionsPanel(Store store, Card card, bool menu, int width)
        {
            this.store = store; this.card = card;
            options = Settings.Options(card);
            BackColor = Theme.Back;
            Width = width;
            int y = 0, labelWidth = menu ? 130 : 196, tagWidth = menu ? 96 : 0;
            foreach (Opt o in options)
            {
                Label l = Theme.Label(o.LabelKey, Theme.Body, Theme.Text);
                l.Location = new Point(0, y + 5);
                l.MouseEnter += delegate { ShowHint(o); };
                Controls.Add(l);
                ComboBox c = new ComboBox();
                c.DropDownStyle = o.Key == "precompile_jobs" ? ComboBoxStyle.DropDown : ComboBoxStyle.DropDownList;
                c.FlatStyle = FlatStyle.Flat;
                c.BackColor = Theme.Panel; c.ForeColor = Theme.Text; c.Font = Theme.Body;
                c.Location = new Point(labelWidth, y);
                c.Width = width - labelWidth - tagWidth - (menu ? 10 : 0);
                c.Tag = o;
                c.SelectedIndexChanged += OnPick;
                c.Enter += delegate(object sender, EventArgs e) { ShowHint((Opt)((ComboBox)sender).Tag); };
                c.MouseEnter += delegate { ShowHint(o); };
                if (o.Key == "precompile_jobs")
                {
                    c.Validated += delegate { SavePrecompileJobs(c); };
                    c.PreviewKeyDown += delegate(object sender, PreviewKeyDownEventArgs e)
                    {
                        if (e.KeyCode == Keys.Enter && !c.DroppedDown) e.IsInputKey = true;
                    };
                    c.KeyDown += delegate(object sender, KeyEventArgs e)
                    {
                        if (e.KeyCode != Keys.Enter || c.DroppedDown) return;
                        SavePrecompileJobs(c);
                        e.SuppressKeyPress = true;
                    };
                }
                Controls.Add(c);
                boxes[o.Key] = c;
                if (menu)
                {
                    Label tag = Theme.Label(o.Live ? "gui.option.live" : "gui.option.restart", Theme.Small, o.Live ? Theme.Good : Theme.Accent);
                    tag.Location = new Point(width - tagWidth, y + 6);
                    Controls.Add(tag);
                }
                y += 32;
            }
            Hint = new TextBox();
            Hint.Font = Theme.Small; Hint.ForeColor = Theme.Dim; Hint.BackColor = Theme.Back;
            Hint.Location = new Point(0, y + 4);
            Hint.Size = new Size(width, 64);
            Hint.ReadOnly = true; Hint.Multiline = true; Hint.ScrollBars = ScrollBars.Vertical;
            Hint.BorderStyle = BorderStyle.None; Hint.TabStop = false;
            Controls.Add(Hint);
            Height = y + 72;
            Translate();
            foreach (Opt o in options) atStart[o.Key] = store.Get(o.Key, o.Otherwise);
        }

        // Selections from the store; lists that cannot apply are greyed.
        public void Fill()
        {
            filling = true;
            bool profile = Settings.ProfileLoaded;
            boxes["fsr"].Enabled = Settings.HasUpscalerRoute(store) && Settings.FidelityFxDir(store).Length > 0;
            boxes["build"].Enabled = Settings.DiagThere();
            foreach (Opt o in options)
            {
                ComboBox c = boxes[o.Key];
                string[] values = o.Values;
                if (o.Key == "resolution" && !profile)
                    values = Array.FindAll(values, v => v == "1080" || v == "4k");
                string[] previous;
                if (!available.TryGetValue(o.Key, out previous) || !previous.SequenceEqual(values))
                {
                    available[o.Key] = values;
                    c.Items.Clear();
                    c.Items.AddRange(o.Names(card, values));
                }
                string value = store.Get(o.Key, o.Otherwise);
                int at = Array.IndexOf(values, o.Key == "language" ? Locale.Choice(value) : value);
                int jobs;
                if (o.Key == "precompile_jobs" && at < 0 && Settings.TryPrecompileJobs(value, out jobs))
                {
                    c.SelectedIndex = -1;
                    c.Text = jobs.ToString(CultureInfo.InvariantCulture);
                    continue;
                }
                if (at < 0 && Array.IndexOf(o.Values, value) < 0) at = Array.IndexOf(values, o.Otherwise);
                // The stored selection returns when its requirements are met again.
                c.SelectedIndex = at;
            }
            filling = false;
            TranslateHint();
        }

        // The options changed since this panel was made that need a restart.
        public int WaitingForRestart()
        {
            int n = 0;
            foreach (Opt o in options)
                if (!o.Live && atStart[o.Key] != store.Get(o.Key, o.Otherwise)) n++;
            return n;
        }

        public void Translate()
        {
            available.Clear();
            Fill();
        }

        public void ShowHint(string key)
        {
            shownOption = null;
            shownHint = key;
            TranslateHint();
        }

        void ShowHint(Opt o)
        {
            shownOption = o;
            TranslateHint();
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            // A disabled combo box sends mouse movements to its parent.
            foreach (ComboBox box in boxes.Values)
                if (!box.Enabled && box.Bounds.Contains(e.Location) && shownOption != box.Tag)
                {
                    ShowHint((Opt)box.Tag);
                    break;
                }
        }

        void TranslateHint()
        {
            Opt o = shownOption;
            string text;
            if (o == null) text = shownHint == null ? "" : Locale.Text(shownHint);
            else
            {
                List<string> reasons = new List<string>();
                string fg = o.Key == "framegen" ? store.Get("framegen", "0") : "0";
                bool dlssFg = fg != "0" && fg != "fsr" && fg != "lossless" && Array.IndexOf(o.Values, fg) >= 0;
                if (!Settings.ProfileLoaded)
                {
                    if (o.Key == "dlss" || o.Key == "fsr")
                        reasons.Add(Locale.Text(Settings.SeriesS(store) ? "gui.option.stock_upscaler" : "gui.option.unavailable_profile"));
                    if (o.Key == "fps") reasons.Add(Locale.Text("gui.option.stock_title_fps"));
                    if (o.Key == "resolution") reasons.Add(Locale.Text("gui.option.unavailable_resolution"));
                    if (!Settings.SeriesS(store) && (dlssFg || fg == "fsr")) reasons.Add(Locale.Text("gui.option.unavailable_framegen"));
                }
                if ((o.Key == "dlss" || dlssFg) && !Settings.DlssUsable(store, card))
                    reasons.Add(Locale.Text(!card.Nvidia && card.Gb > 0 ? "gui.option.unavailable_nvidia" : "gui.option.unavailable_streamline"));
                if (dlssFg && store.Get("dlss", "balanced") == "off")
                    reasons.Add(Locale.Text("gui.option.framegen.dlss_off"));
                if (o.Key == "fsr" || fg == "fsr")
                {
                    string ffxWhy = Settings.FfxProblem(store.Get("fidelityfx_dir", ""));
                    if (ffxWhy != null) reasons.Add(Locale.Text("gui.option.unavailable_fidelityfx", ffxWhy));
                }
                if (o.Key == "build" && !boxes["build"].Enabled) reasons.Add(Locale.Text("gui.option.unavailable_build"));
                reasons.Add(o.Hint);
                text = string.Join("\n\n", reasons.ToArray());
            }
            Hint.Text = text.Replace("\n", "\r\n");
        }

        void OnPick(object sender, EventArgs e)
        {
            if (filling) return;
            ComboBox c = (ComboBox)sender;
            Opt o = (Opt)c.Tag;
            if (c.SelectedIndex < 0) return;
            store.Set(o.Key, available[o.Key][c.SelectedIndex]);
            // Frame generation of AMD's or Lossless Scaling's with DLSS Quality froze the development PC; with Balanced not.
            // The player's DLSS choice is theirs: asked, never changed silently (owner, 2026-12-02).
            string fgNow = store.Get("framegen", "0"), dlssNow = store.Get("dlss", "balanced");
            bool dlssUsable = Settings.HasUpscalerRoute(store) && Settings.DlssUsable(store, card);
            if (o.Key == "framegen" && dlssUsable && (fgNow == "fsr" || fgNow == "lossless") && (dlssNow == "quality" || dlssNow == "dlaa")
                && MessageBox.Show(c.FindForm(),
                    Locale.Text("gui.option.framegen.balanced_confirm", dlssNow == "dlaa" ? "DLAA" : Locale.Text("gui.option.dlss.quality_name")),
                    Locale.Text("gui.brand"), MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button1) == DialogResult.Yes)
                store.Set("dlss", "balanced");
            // AMD FSR frame generation takes its inputs from an upscaling of ours: DLSS's or FSR's. Without
            // one the title runs its own upscaler beside it and can stop on its own check. Asked, never set
            // silently (owner, 2026-12-02); No keeps the choice, and the layer then leaves frame generation
            // off and says why.
            string fsrNow = store.Get("fsr", "off");
            dlssNow = store.Get("dlss", "balanced");
            bool dlssOn = dlssUsable && dlssNow != "off";
            bool upscalerOn = dlssOn ? dlssNow != "dlaa" : fsrNow != "off";
            if ((o.Key == "framegen" || o.Key == "fsr" || o.Key == "dlss") && fgNow == "fsr" && boxes["fsr"].Enabled && !upscalerOn
                && MessageBox.Show(c.FindForm(),
                    Locale.Text(dlssOn ? "gui.option.framegen.upscaler_dlaa_confirm" : "gui.option.framegen.upscaler_confirm"),
                    Locale.Text("gui.brand"), MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button1) == DialogResult.Yes)
            {
                store.Set("fsr", "auto");
                // (FSR upscaling runs only with DLSS off: the layer takes one or the other.)
                if (dlssOn) store.Set("dlss", "off");
            }
            store.Save();
            Fill();
            ShowHint(o);
            if (Changed != null) Changed(o);
        }

        void SavePrecompileJobs(ComboBox box)
        {
            if (filling || box.SelectedIndex >= 0 && box.Text == (string)box.SelectedItem) return;
            Opt option = (Opt)box.Tag;
            int jobs;
            if (!Settings.TryPrecompileJobs(box.Text, out jobs))
            {
                box.SelectedIndex = -1;
                Fill();
                ShowHint("gui.option.precompile_jobs.invalid");
                return;
            }
            string value = jobs.ToString(CultureInfo.InvariantCulture);
            if (store.Get(option.Key, option.Otherwise) == value) return;
            store.Set(option.Key, value);
            store.Save();
            Fill();
            ShowHint(option);
            if (Changed != null) Changed(option);
        }
    }

    class LoadingForm : ScaledForm
    {
        readonly Label stage, detail;
        readonly ProgressBar bar;
        readonly Button skip;
        public event Action Cancelled, Skipped;

        public LoadingForm()
        {
            Locale.Bind(this, "gui.brand");
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false; MinimizeBox = false; ControlBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Theme.Back;
            AutoScaleMode = AutoScaleMode.None;
            ClientSize = new Size(560, 236);
            Label head = Theme.Label("gui.loading.title", Theme.Head, Theme.Text);
            head.Location = new Point(24, 18);
            stage = Theme.Label("", Theme.Body, Theme.Text);
            stage.Location = new Point(26, 66);
            bar = new ProgressBar();
            bar.Location = new Point(26, 94); bar.Size = new Size(508, 14);
            bar.Style = ProgressBarStyle.Marquee; bar.MarqueeAnimationSpeed = 25;
            detail = new Label();
            detail.Font = Theme.Small; detail.ForeColor = Theme.Dim;
            detail.Location = new Point(26, 114); detail.Size = new Size(508, 66);
            Button cancel = Theme.Button("gui.loading.cancel", false);
            cancel.Location = new Point(444, 186); cancel.Width = 90;
            // Asked first, with No as the default: a stray click or key on this window ended a preparation
            // twice in one evening (2026-12-01), and what was compiled so far would have been kept either way.
            cancel.Click += delegate
            {
                if (MessageBox.Show(this, Locale.Text("gui.loading.cancel_confirm"),
                        Locale.Text("gui.brand"), MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) != DialogResult.Yes) return;
                if (Cancelled != null) Cancelled();
            };
            skip = Theme.Button("gui.loading.skip", false);
            skip.Location = new Point(236, 186); skip.Width = 198;
            skip.Visible = false;
            skip.Click += delegate { skip.Enabled = false; if (Skipped != null) Skipped(); };
            Controls.AddRange(new Control[] { head, stage, bar, detail, skip, cancel });
        }

        // done < 0 or total <= 0: no known end (the bar runs to and fro).
        // The pipelines can be left to the run (it compiles what is missing while playing).
        public void CanSkip(bool can) { skip.Visible = can; skip.Enabled = can; }

        public void Show_(string stageText, string detailText, int done, int total)
        {
            stage.Text = stageText;
            detail.Text = detailText;
            if (total > 0 && done >= 0)
            {
                bar.Style = ProgressBarStyle.Continuous;
                bar.Maximum = total; bar.Value = Math.Min(done, total);
            }
            else bar.Style = ProgressBarStyle.Marquee;
        }
    }

    // The settings while playing (F1).
    // The keyboard and mouse controls: %LOCALAPPDATA%\foxhound\controls.txt. The game reads it
    // (VICTORY_CONTROLS_FILE) when it starts and again within half a second of every change.
    // Lines "<function> <key> <key>" (virtual keys in hex, 0 for none), "mouse 0|1",
    // "sensitivity <x>", "invert_y 0|1", "deadzone <x>", "curve <x>", "full_at <n>". A gamepad works beside them.
    class ControlSet
    {
        public static readonly string FilePath = Path.Combine(Store.Dir, "controls.txt");
        public static readonly string[] Names = {
            "menu", "view", "a", "b", "x", "y", "up", "down", "left", "right", "lb", "rb",
            "ls", "rs", "lt", "rt", "move_up", "move_down", "move_left", "move_right",
            "look_up", "look_down", "look_left", "look_right",
        };
        // The same as the game's own defaults (gameinput.rs, FUNCTIONS).
        static readonly int[] Defaults = {
            0x1B, 0, 0x09, 0, 0x0D, 0x20, 0x08, 0, 0x58, 0, 0x59, 0, 0x26, 0, 0x28, 0, 0x25, 0, 0x27, 0,
            0x51, 0, 0x45, 0, 0x46, 0x10, 0x48, 0x04, 0x5A, 0x02, 0x43, 0x01,
            0x57, 0, 0x53, 0, 0x41, 0, 0x44, 0, 0x49, 0, 0x4B, 0, 0x4A, 0, 0x4C, 0,
        };
        public readonly int[] Keys = new int[48];
        public bool Mouse = true;
        public double Sensitivity = 1.0;
        public bool InvertY;
        public double Deadzone = 0.2;
        // The mouse's response: the curve's power (1: a straight line, as before) and the counts a
        // second that turn the camera at full speed (1200, as before) (gameinput.rs, mouse_stick).
        public double Curve = 1.0;
        public double FullAt = 1200;

        public ControlSet() { Reset(); }

        public void Reset()
        {
            Array.Copy(Defaults, Keys, Keys.Length);
            Mouse = true; Sensitivity = 1.0; InvertY = false; Deadzone = 0.2; Curve = 1.0; FullAt = 1200;
        }

        public static ControlSet Load()
        {
            ControlSet c = new ControlSet();
            if (!File.Exists(FilePath)) return c;
            try
            {
                foreach (string line in File.ReadAllLines(FilePath))
                {
                    string[] w = line.Split(new char[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
                    if (w.Length < 2) continue;
                    double v;
                    if (w[0] == "mouse") c.Mouse = w[1] != "0";
                    else if (w[0] == "invert_y") c.InvertY = w[1] == "1";
                    else if (w[0] == "sensitivity" && double.TryParse(w[1], NumberStyles.Float, CultureInfo.InvariantCulture, out v)) c.Sensitivity = v;
                    else if (w[0] == "deadzone" && double.TryParse(w[1], NumberStyles.Float, CultureInfo.InvariantCulture, out v)) c.Deadzone = v;
                    else if (w[0] == "curve" && double.TryParse(w[1], NumberStyles.Float, CultureInfo.InvariantCulture, out v)) c.Curve = v;
                    else if (w[0] == "full_at" && double.TryParse(w[1], NumberStyles.Float, CultureInfo.InvariantCulture, out v)) c.FullAt = v;
                    else
                    {
                        int i = Array.IndexOf(Names, w[0]);
                        if (i < 0) continue;
                        for (int k = 0; k < 2; k++)
                        {
                            int key = 0;
                            if (k + 1 < w.Length) int.TryParse(w[k + 1], NumberStyles.HexNumber, CultureInfo.InvariantCulture, out key);
                            c.Keys[2 * i + k] = key & 0xFF;
                        }
                    }
                }
            }
            catch (IOException) { }
            return c;
        }

        public void Save()
        {
            StringBuilder b = new StringBuilder();
            for (int i = 0; i < Names.Length; i++)
                b.AppendFormat(CultureInfo.InvariantCulture, "{0} {1:X2} {2:X2}\n", Names[i], Keys[2 * i], Keys[2 * i + 1]);
            b.AppendFormat(CultureInfo.InvariantCulture, "mouse {0}\nsensitivity {1:0.##}\ninvert_y {2}\ndeadzone {3:0.##}\ncurve {4:0.##}\nfull_at {5:0}\n",
                Mouse ? 1 : 0, Sensitivity, InvertY ? 1 : 0, Deadzone, Curve, FullAt);
            try { Directory.CreateDirectory(Store.Dir); File.WriteAllText(FilePath, b.ToString()); }
            catch (IOException) { }
        }

        public static string KeyName(int vk)
        {
            switch (vk)
            {
                case 0: return Locale.Text("gui.controls.key.none");
                case 0x01: return Locale.Text("gui.controls.key.mouse_left");
                case 0x02: return Locale.Text("gui.controls.key.mouse_right");
                case 0x04: return Locale.Text("gui.controls.key.mouse_middle");
                case 0x05: return Locale.Text("gui.controls.key.mouse_side_1");
                case 0x06: return Locale.Text("gui.controls.key.mouse_side_2");
                case 0x08: return Locale.Text("gui.controls.key.backspace");
                case 0x09: return Locale.Text("gui.controls.key.tab");
                case 0x0D: return Locale.Text("gui.controls.key.enter");
                case 0x10: return Locale.Text("gui.controls.key.shift");
                case 0x11: return Locale.Text("gui.controls.key.ctrl");
                case 0x12: return Locale.Text("gui.controls.key.alt");
                case 0x14: return Locale.Text("gui.controls.key.caps_lock");
                case 0x1B: return Locale.Text("gui.controls.key.esc");
                case 0x20: return Locale.Text("gui.controls.key.space");
                case 0x21: return Locale.Text("gui.controls.key.page_up");
                case 0x22: return Locale.Text("gui.controls.key.page_down");
                case 0x23: return Locale.Text("gui.controls.key.end");
                case 0x24: return Locale.Text("gui.controls.key.home");
                case 0x25: return Locale.Text("gui.controls.key.left");
                case 0x26: return Locale.Text("gui.controls.key.up");
                case 0x27: return Locale.Text("gui.controls.key.right");
                case 0x28: return Locale.Text("gui.controls.key.down");
                case 0x2D: return Locale.Text("gui.controls.key.insert");
                case 0x2E: return Locale.Text("gui.controls.key.delete");
            }
            if ((vk >= 0x30 && vk <= 0x39) || (vk >= 0x41 && vk <= 0x5A)) return ((char)vk).ToString();
            if (vk >= 0x60 && vk <= 0x69) return Locale.Text("gui.controls.key.num", vk - 0x60);
            if (vk >= 0x70 && vk <= 0x87) return "F" + (vk - 0x6F);
            return ((Keys)vk).ToString();
        }
    }

    // Keys and mouse buttons for each pad function, and the mouse's camera settings. Each change
    // is saved at once (a running game takes it within half a second).
    class ControlsForm : ScaledForm
    {
        readonly ControlSet set = ControlSet.Load();
        readonly Button[] cells = new Button[48];
        readonly Label hint;
        readonly CheckBox mouse, invert;
        readonly NumericUpDown sensitivity, curve, fullAt;
        Button listening;
        bool justBound;
        bool filling;   // (setting the boxes saves nothing)

        public ControlsForm(bool overGame)
        {
            Locale.Bind(this, "gui.controls.title");
            FormBorderStyle = FormBorderStyle.FixedDialog; MaximizeBox = false; MinimizeBox = false;
            ShowInTaskbar = false; TopMost = overGame; KeyPreview = true;
            StartPosition = FormStartPosition.CenterParent;
            BackColor = Theme.Back; ForeColor = Theme.Text; Font = Theme.Body;
            AutoScaleMode = AutoScaleMode.None;
            Label head = Theme.Label("gui.controls.header", Theme.Head, Theme.Text);
            head.Location = new Point(24, 16);
            hint = Theme.Label("gui.controls.hint", Theme.Small, Theme.Dim);
            hint.Location = new Point(26, 54);
            Controls.AddRange(new Control[] { head, hint });
            for (int i = 0; i < 24; i++)
            {
                int col = i / 12, row = i % 12;
                int x = 24 + col * 440, y = 84 + row * 32;
                Label l = Theme.Label("gui.controls.action." + ControlSet.Names[i], Theme.Body, Theme.Text);
                l.Location = new Point(x, y + 6);
                Controls.Add(l);
                for (int k = 0; k < 2; k++)
                {
                    Button b = Theme.Button("", false);
                    b.Height = 28; b.Width = 118;
                    b.Location = new Point(x + 170 + k * 126, y);
                    b.Tag = 2 * i + k;
                    b.Click += delegate(object sender, EventArgs e) { Clicked((Button)sender); };
                    b.MouseDown += delegate(object sender, MouseEventArgs e) { Pressed((Button)sender, e); };
                    cells[2 * i + k] = b;
                    Controls.Add(b);
                }
            }
            int my = 84 + 12 * 32 + 14;
            mouse = new CheckBox(); Locale.Bind(mouse, "gui.controls.mouse");
            mouse.AutoSize = true; mouse.ForeColor = Theme.Text; mouse.Location = new Point(26, my);
            mouse.CheckedChanged += delegate { if (filling) return; set.Mouse = mouse.Checked; set.Save(); };
            Label sl = Theme.Label("gui.controls.sensitivity", Theme.Body, Theme.Text);
            sl.Location = new Point(26, my + 34);
            sensitivity = new NumericUpDown();
            sensitivity.DecimalPlaces = 1; sensitivity.Increment = 0.1m; sensitivity.Minimum = 0.1m; sensitivity.Maximum = 5m;
            sensitivity.Width = 70; sensitivity.Location = new Point(110, my + 31);
            sensitivity.ValueChanged += delegate { if (filling) return; set.Sensitivity = (double)sensitivity.Value; set.Save(); };
            invert = new CheckBox(); Locale.Bind(invert, "gui.controls.invert"); invert.AutoSize = true; invert.ForeColor = Theme.Text;
            invert.Location = new Point(210, my + 33);
            invert.CheckedChanged += delegate { if (filling) return; set.InvertY = invert.Checked; set.Save(); };
            // The response: 1 and 1200 are the straight line as before; a curve above 1 aims finer when
            // the mouse moves slowly, a higher full-speed point spreads the curve over faster movement.
            Label cl = Theme.Label("gui.controls.curve", Theme.Body, Theme.Text);
            cl.Location = new Point(26, my + 70);
            curve = new NumericUpDown();
            curve.DecimalPlaces = 1; curve.Increment = 0.1m; curve.Minimum = 0.3m; curve.Maximum = 3m;
            curve.Width = 70; curve.Location = new Point(150, my + 67);
            curve.ValueChanged += delegate { if (filling) return; set.Curve = (double)curve.Value; set.Save(); };
            Label fl = Theme.Label("gui.controls.full_speed", Theme.Body, Theme.Text);
            fl.Location = new Point(250, my + 70);
            fullAt = new NumericUpDown();
            fullAt.DecimalPlaces = 0; fullAt.Increment = 100m; fullAt.Minimum = 200m; fullAt.Maximum = 20000m;
            fullAt.Width = 80; fullAt.Location = new Point(430, my + 67);
            fullAt.ValueChanged += delegate { if (filling) return; set.FullAt = (double)fullAt.Value; set.Save(); };
            Controls.AddRange(new Control[] { cl, curve, fl, fullAt });
            Button defaults = Theme.Button("gui.controls.defaults", false);
            defaults.Width = 120; defaults.Location = new Point(24 + 880 - 254, my + 26);
            defaults.Click += delegate { set.Reset(); set.Save(); Fill(); };
            Button done = Theme.Button("gui.controls.done", true);
            done.Width = 120; done.Location = new Point(24 + 880 - 120, my + 26);
            done.Click += delegate { Close(); };
            Controls.AddRange(new Control[] { mouse, sl, sensitivity, invert, defaults, done });
            ClientSize = new Size(24 + 880 + 24, my + 26 + 34 + 20 + 36);
            Fill();
        }

        void Fill()
        {
            filling = true;
            for (int n = 0; n < 48; n++) cells[n].Text = ControlSet.KeyName(set.Keys[n]);
            mouse.Checked = set.Mouse;
            sensitivity.Value = Math.Max(sensitivity.Minimum, Math.Min(sensitivity.Maximum, (decimal)set.Sensitivity));
            invert.Checked = set.InvertY;
            curve.Value = Math.Max(curve.Minimum, Math.Min(curve.Maximum, (decimal)set.Curve));
            fullAt.Value = Math.Max(fullAt.Minimum, Math.Min(fullAt.Maximum, (decimal)set.FullAt));
            filling = false;
        }

        void Clicked(Button b)
        {
            if (justBound) { justBound = false; return; }
            if (listening != null) listening.Text = ControlSet.KeyName(set.Keys[(int)listening.Tag]);
            listening = b;
            b.Text = Locale.Text("gui.controls.press");
        }

        // While a key is being chosen, a mouse button pressed over it is the choice.
        void Pressed(Button b, MouseEventArgs e)
        {
            if (listening == null) return;
            int vk = e.Button == MouseButtons.Left ? 0x01 : e.Button == MouseButtons.Right ? 0x02 : e.Button == MouseButtons.Middle ? 0x04
                : e.Button == MouseButtons.XButton1 ? 0x05 : e.Button == MouseButtons.XButton2 ? 0x06 : 0;
            if (vk == 0) return;
            justBound = e.Button == MouseButtons.Left;
            Bind(vk);
        }

        void Bind(int vk)
        {
            int n = (int)listening.Tag;
            set.Keys[n] = vk;
            set.Save();
            listening.Text = ControlSet.KeyName(vk);
            listening = null;
            string also = "";
            for (int m = 0; m < 48; m++)
                if (vk != 0 && m != n && set.Keys[m] == vk) also += (also.Length > 0 ? ", " : "") + Locale.Text("gui.controls.action." + ControlSet.Names[m / 2]);
            hint.Text = also.Length > 0 ? Locale.Text("gui.controls.duplicate", ControlSet.KeyName(vk), also) : Locale.Text("gui.controls.saved");
        }

        protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
        {
            if (listening != null)
            {
                Keys k = keyData & System.Windows.Forms.Keys.KeyCode;
                if (k == System.Windows.Forms.Keys.F1 || k == System.Windows.Forms.Keys.F2)
                {
                    hint.Text = Locale.Text("gui.controls.reserved");
                    return true;
                }
                Bind(k == System.Windows.Forms.Keys.Delete ? 0 : (int)k & 0xFF);
                return true;
            }
            return base.ProcessCmdKey(ref msg, keyData);
        }
    }

    class MenuForm : ScaledForm
    {
        readonly OptionsPanel panel;
        readonly Label waiting;
        public event Action Back, Restart, Quit;
        public event Action<Opt> Changed;

        public MenuForm(Store store, Card card)
        {
            Locale.Bind(this, "gui.menu.title");
            FormBorderStyle = FormBorderStyle.None;
            ShowInTaskbar = false; TopMost = true; KeyPreview = true;
            StartPosition = FormStartPosition.Manual;
            BackColor = Theme.Back;
            AutoScaleMode = AutoScaleMode.None;
            ClientSize = new Size(680, 520);
            Padding = new Padding(1);
            Label head = Theme.Label("gui.menu.header", Theme.Head, Theme.Text);
            head.Location = new Point(28, 20);
            Label note = Theme.Label("gui.menu.back_hint", Theme.Small, Theme.Dim);
            note.Location = new Point(30, 58);
            panel = new OptionsPanel(store, card, true, 624);
            panel.Location = new Point(28, 88);
            panel.Changed += delegate(Opt o) { Count(); if (Changed != null) Changed(o); };
            waiting = Theme.Label("", Theme.Small, Theme.Accent);
            waiting.Location = new Point(30, 88 + panel.Height + 2);
            Label other = Theme.Label("gui.menu.other", Theme.Small, Theme.Dim);
            other.Location = new Point(30, 88 + panel.Height + 22);
            int by = 88 + panel.Height + 52;
            Button back = Theme.Button("gui.menu.back", true);
            back.Location = new Point(28, by); back.Width = 160;
            Button keys = Theme.Button("gui.controls.button", false);
            keys.Location = new Point(198, by); keys.Width = 130;
            keys.Click += delegate { using (ControlsForm f = new ControlsForm(true)) f.ShowDialog(this); };
            back.Click += delegate { if (Back != null) Back(); };
            Button restart = Theme.Button("gui.menu.restart", false);
            restart.Location = new Point(338, by); restart.Width = 150;
            restart.Click += delegate
            {
                if (Ask(Locale.Text("gui.menu.restart_confirm")) && Restart != null) Restart();
            };
            Button quit = Theme.Button("gui.menu.quit", false);
            quit.Location = new Point(498, by); quit.Width = 154;
            quit.Click += delegate
            {
                if (Ask(Locale.Text("gui.menu.quit_confirm")) && Quit != null) Quit();
            };
            Controls.AddRange(new Control[] { head, note, panel, waiting, other, back, keys, restart, quit });
            ClientSize = new Size(680, by + 34 + 26);
            KeyDown += delegate(object sender, KeyEventArgs e) { if ((e.KeyCode == Keys.Escape || e.KeyCode == Keys.F1) && Back != null) Back(); };
            Paint += delegate(object sender, PaintEventArgs e)
            {
                using (Pen p = new Pen(Theme.Accent)) e.Graphics.DrawRectangle(p, 0, 0, Width - 1, Height - 1);
            };
            Count();
        }

        bool Ask(string text)
        {
            return MessageBox.Show(this, text, Locale.Text("gui.brand"), MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) == DialogResult.Yes;
        }

        void Count()
        {
            int n = panel.WaitingForRestart();
            waiting.Text = n == 0 ? "" : n == 1 ? Locale.Text("gui.menu.waiting_one")
                : Locale.Text("gui.menu.waiting_many", n);
        }

        public void Refill() { panel.Fill(); Count(); }

        public void Translate()
        {
            Locale.Refresh(this);
            panel.Translate();
            Count();
        }
    }

    class MainForm : ScaledForm
    {
        readonly Store store;
        readonly Card card = Card.Detect();
        readonly string here = Path.GetDirectoryName(Application.ExecutablePath);
        readonly TextBox gameBox, streamlineBox, fidelityfxBox, cacheBox, extraBox;
        readonly TextBox profileBox;
        readonly Label profileHelp;
        readonly ToolTip profileDetails = new ToolTip();
        readonly Label status;
        string statusKey = "";
        object[] statusArgs = new object[0];
        readonly OptionsPanel panel;
        readonly System.Windows.Forms.Timer watch = new System.Windows.Forms.Timer();

        LoadingForm loading;
        MenuForm menu;
        Process game;          // the running title
        Process tool;          // a preparing tool
        volatile bool cancelled;
        StreamWriter log;
        string logPath = "";
        IntPtr window = IntPtr.Zero;
        bool quitting;

        string Victory { get { return Path.Combine(here, Settings.Diag(store) ? "victory-diag.exe" : "victory.exe"); } }

        readonly bool playAtOnce;
        readonly bool prepareOnly;

        // Arguments: --game <folder or executable> sets the game folder; --play starts at once
        // with the saved settings (for a shortcut that skips this window); --prepare translates the
        // shaders and compiles the pipelines with the saved settings, then closes without starting
        // the game.
        public MainForm(string[] args, Store store)
        {
            this.store = store;
            string requestedStreamline = null;
            for (int n = 0; n < args.Length; n++)
            {
                if (args[n] == "--play") playAtOnce = true;
                else if (args[n] == "--prepare") { playAtOnce = true; prepareOnly = true; }
                else if (args[n] == "--game" && n + 1 < args.Length)
                {
                    string given = args[++n];
                    string exe = File.Exists(given) ? given : Directory.Exists(given) ? Settings.FindExecutable(given) : null;
                    if (exe != null) { store.Set("game_exe", Path.GetFullPath(exe)); store.Save(); }
                }
                else if (args[n] == "--streamline" || args[n] == "--streamline-dir")
                {
                    // The Streamline SDK's folder (or its bin\x64) without the folder picker (foxhound#162);
                    // checked after the loop (PR #293 by Yoshi-233): a missing or wrong folder keeps the saved
                    // one, says why, and with --play or --prepare ends with exit code 1.
                    requestedStreamline = n + 1 < args.Length && !args[n + 1].StartsWith("--", StringComparison.Ordinal)
                        ? args[++n] : "";
                }
            }
            bool invalidStreamline = false;
            if (requestedStreamline != null)
            {
                string found = Directory.Exists(requestedStreamline) ? InterposerFolder(Path.GetFullPath(requestedStreamline), 3) : null;
                invalidStreamline = found == null;
                if (!invalidStreamline)
                {
                    store.Set("streamline_dir", found);
                    if (store.Get("dlss", "off") == "off" && store.Get("dlss_off_no_folder", "") == "1") store.Set("dlss", "balanced");
                    store.Set("dlss_off_no_folder", "");
                    store.Save();
                }
            }
            Locale.Bind(this, "gui.brand");
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Theme.Back;
            AutoScaleMode = AutoScaleMode.None;
            const int w = 600, x = 28;
            Label head = Theme.Label("gui.brand", Theme.Head, Theme.Text);
            head.Location = new Point(x, 18);
            Label sub = Theme.Label("gui.main.subtitle", Theme.Small, Theme.Dim);
            sub.Location = new Point(x + 2, 56);
            int y = 88;
            gameBox = PathRow("gui.main.game_folder", x, y, w, PickGame);
            y += 34;
            streamlineBox = PathRow("gui.main.streamline_folder", x, y, w, PickStreamline);
            y += 34;
            fidelityfxBox = PathRow("gui.fidelityfx.folder", x, y, w, PickFidelityFx);
            y += 34;
            cacheBox = PathRow("gui.main.cache_folder", x, y, w, PickCache);
            // Translated shaders of other builds (each build translates its own once): asked
            // before anything goes, and never this build's, the pipelines or the saves.
            cacheBox.Width -= 112;
            Button clearOld = Theme.Button("gui.cache.clear_old", false);
            clearOld.Location = new Point(x + w - 88 - 108, y - 1); clearOld.Size = new Size(100, 28);
            clearOld.Click += delegate { ClearOldCaches(); };
            Controls.Add(clearOld);
            y += 34;
            // The title profile (docs/title-profile-format.md in the source): what the engine knows of the title,
            // kept outside this release; loaded once from a file the player has, checked against the game.
            Label profileLabel = Theme.Label("gui.profile.label", Theme.Body, Theme.Text);
            profileLabel.Location = new Point(x, y + 5);
            profileBox = new TextBox();
            profileBox.ReadOnly = true; profileBox.BackColor = Theme.Panel; profileBox.ForeColor = Theme.Text; profileBox.BorderStyle = BorderStyle.FixedSingle;
            profileBox.Font = Theme.Body;
            profileBox.Location = new Point(x + 130, y + 1); profileBox.Width = w - 130 - 160;
            Button loadProfile = Theme.Button("gui.profile.load", false);
            loadProfile.Location = new Point(x + w - 152, y - 1); loadProfile.Size = new Size(152, 28);
            loadProfile.Click += delegate { LoadProfile(); };
            profileHelp = Theme.Label("gui.profile.help", Theme.Small, Theme.Dim);
            profileHelp.AutoSize = false;
            profileHelp.Location = new Point(x, y + 32); profileHelp.Size = new Size(w, 34);
            Controls.AddRange(new Control[] { profileLabel, profileBox, loadProfile, profileHelp });
            Disposed += delegate { profileDetails.Dispose(); };
            y += 70;
            if (!store.Has("resolution") && card.Gb > 0 && card.Gb < 11) store.Set("resolution", "1080");
            if (!invalidStreamline && !store.Has("dlss") && Settings.StreamlineDir(store).Length == 0) FindStreamline();
            if (Settings.FidelityFxDir(store).Length == 0) FindFidelityFx();
            // Landscape: the settings lists in a column of their own on the right, so the window fits a
            // 1366x768 screen whole; the folders, further switches, the help text and Play stay on the left.
            // Responsive: two columns when the screen's working area (at its scaling) is wide and tall enough
            // for them, otherwise one column under the folders, which scrolls on a short screen (Scaling.Fit).
            const int optW = 560, gap = 32;
            Rectangle work = Screen.FromPoint(Cursor.Position).WorkingArea;
            float k = Scaling.Dpi / 96f;
            bool landscape = work.Width >= (int)((x + w + gap + optW + x + 16) * k) && work.Height >= (int)(700 * k);
            int optX = landscape ? x + w + gap : x;
            panel = new OptionsPanel(store, card, false, landscape ? optW : w);
            panel.Changed += delegate(Opt o) { if (o.Key == "language") ChangeLanguage(); };
            int rightBottom = 0;
            if (landscape)
            {
                panel.Location = new Point(optX, 22);
                // The help text under the lists moves to the left column, where there is room for it.
                panel.Controls.Remove(panel.Hint);
                panel.Height -= 72;
                rightBottom = 22 + panel.Height;
            }
            else
            {
                panel.Location = new Point(x, y);
                y += panel.Height + 4;
            }
            Label extraLabel = Theme.Label("gui.main.extra", Theme.Body, Theme.Text);
            extraLabel.Location = new Point(x, y + 4);
            extraBox = new TextBox();
            extraBox.Multiline = true; extraBox.ScrollBars = ScrollBars.Vertical;
            extraBox.BackColor = Theme.Panel; extraBox.ForeColor = Theme.Text; extraBox.BorderStyle = BorderStyle.FixedSingle;
            extraBox.Font = Scaling.Font("Consolas", 9f);
            extraBox.Location = new Point(x + 130, y); extraBox.Size = new Size(w - 130, landscape ? 110 : 50);
            extraBox.Text = store.Get("extra", "").Replace("\n", "\r\n");
            extraBox.Enter += delegate { panel.ShowHint("gui.main.extra_hint"); };
            extraBox.Leave += delegate { store.Set("extra", extraBox.Text.Replace("\r", "")); store.Save(); };
            if (landscape)
            {
                y += 118;
                panel.Hint.Location = new Point(x, y); panel.Hint.Size = new Size(w, 96);
                y += 100;
            }
            else y += 60;
            status = new Label();
            status.Font = Theme.Small; status.ForeColor = Theme.Accent;
            status.Location = new Point(x, y); status.Size = new Size(w, 34);
            y += 38;
            Button play = Theme.Button("gui.main.play", true);
            play.Location = new Point(x, y); play.Size = new Size(200, 40);
            Button keys = Theme.Button("gui.controls.button", false);
            keys.Location = new Point(x + 212, y + 3); keys.Width = 104;
            keys.Click += delegate { using (ControlsForm f = new ControlsForm(false)) f.ShowDialog(this); };
            play.Click += delegate { Play(); };
            Button shortcut = Theme.Button("gui.main.shortcut", false);
            shortcut.Location = new Point(x + 324, y + 3); shortcut.Width = 128;
            shortcut.Click += delegate { Status(MakeShortcut() ? "gui.status.shortcut_done" : "gui.status.shortcut_failed"); };
            Button logs = Theme.Button("gui.main.logs", false);
            logs.Location = new Point(x + 460, y + 3); logs.Width = 64;
            logs.Click += delegate { Directory.CreateDirectory(Store.LogDir); Process.Start("explorer.exe", "\"" + Store.LogDir + "\""); };
            Button quit = Theme.Button("gui.main.close", false);
            quit.Location = new Point(x + 532, y + 3); quit.Width = 68;
            quit.Click += delegate { Close(); };
            // Looks at the card, the monitor, the RAM and the processor, and sets the lists (after asking).
            Button recommend = Theme.Button("gui.recommend.title", false);
            recommend.Location = new Point(x + w - 176, 22); recommend.Size = new Size(176, 30);
            recommend.Enter += delegate { panel.ShowHint("gui.main.recommend_hint"); };
            recommend.Click += delegate
            {
                EnsureProfile(store.Get("game_exe", ""));
                if (Recommended.Ask(this, store, card, false)) { panel.Fill(); Status("gui.status.recommended"); }
            };
            Controls.AddRange(new Control[] { head, sub, recommend, panel, extraLabel, extraBox, status, play, keys, shortcut, logs, quit });
            if (landscape) Controls.Add(panel.Hint);
            ClientSize = landscape ? new Size(optX + optW + x, Math.Max(y + 62, rightBottom + 22)) : new Size(w + 2 * x, y + 62);
            AcceptButton = play;
            watch.Interval = 40;
            watch.Tick += delegate { Watch(); };
            Shown += delegate
            {
                if (!invalidStreamline) { FirstStart(); return; }
                Status("gui.status.streamline_argument");
                if (playAtOnce) { Console.Error.WriteLine(status.Text); Environment.ExitCode = 1; Close(); }
            };
            FormClosing += delegate(object sender, FormClosingEventArgs e)
            {
                store.Set("extra", extraBox.Text.Replace("\r", ""));
                store.Save();
                if (game != null && !quitting) { e.Cancel = true; Hide(); }
            };
            ShowPaths();
            Shown += delegate { if (profileCheck == 0 && !profileKnown) CheckProfile(); };
            panel.Fill();
        }

        // Asks victory.exe whether a title profile is there for the chosen game, and shows it.
        // (victory.exe hashes the game's executable, 100 MB and more: asked on a thread of its own, and the row
        // says so meanwhile.)
        void CheckProfile()
        {
            int request = ++profileCheck;
            string exe = store.Get("game_exe", "");
            if (exe.Length == 0 || !File.Exists(exe) || !File.Exists(Victory)) { ShowProfile("not-loaded"); return; }
            profileKnown = false;
            Settings.ProfileState = "not-loaded";
            ShowProfileText();
            panel.Fill();
            System.Threading.ThreadPool.QueueUserWorkItem(delegate
            {
                string answer = AskVictory("title-profile status \"" + exe + "\"");
                try { BeginInvoke((Action)delegate { if (request == profileCheck && !profileKnown) ShowProfile(answer); }); }
                catch (InvalidOperationException) { }
            });
        }

        bool profileKnown;
        int profileCheck;

        void EnsureProfile(string exe)
        {
            if (!profileKnown && File.Exists(exe) && File.Exists(Victory))
                ShowProfile(AskVictory("title-profile status \"" + exe + "\""));
        }

        void ShowProfile(string answer)
        {
            profileKnown = true;
            Settings.ProfileState = answer;
            ShowProfileText();
            if (panel != null) panel.Fill();
        }

        void ShowProfileText()
        {
            string state = Settings.ProfileState;
            string key = !profileKnown ? "gui.profile.checking"
                : Settings.ProfileLoaded ? "gui.profile.loaded"
                : state.StartsWith("other-version ") ? "gui.profile.other_version"
                : state.StartsWith("refused ") ? "gui.profile.refused"
                : state == "not-loaded" ? "gui.profile.not_loaded" : "gui.profile.check_failed";
            profileBox.Text = Locale.Text(key);
            profileDetails.SetToolTip(profileBox, ProfileProblem(state));
            profileHelp.Visible = !Settings.ProfileLoaded;
        }

        static string ProfileProblem(string state)
        {
            if (state.StartsWith("refused ")) return state.Substring(8);
            if (state.StartsWith("error ")) return state.Substring(6);
            if (state == "timeout") return Locale.Text("gui.profile.timeout");
            if (state == "unanswered") return Locale.Text("gui.profile.no_answer");
            return state == "not-loaded" || state.StartsWith("loaded ") || state.StartsWith("other-version ") ? "" : state;
        }

        // Lets the player choose a profile.toml (its tables beside it); victory.exe checks it against the game
        // and copies it to %LOCALAPPDATA%\foxhound\profiles\<the game's hash>.
        void LoadProfile()
        {
            string exe = store.Get("game_exe", "");
            if (exe.Length == 0 || !File.Exists(exe)) { Status("gui.profile.choose_game"); return; }
            using (OpenFileDialog d = new OpenFileDialog())
            {
                d.Title = Locale.Text("gui.profile.pick");
                d.Filter = Locale.Text("gui.profile.label") + "|profile.toml|" + Locale.Text("gui.profile.toml_files") + "|*.toml";
                if (d.ShowDialog(this) != DialogResult.OK) return;
                string answer = AskVictory("title-profile install \"" + d.FileName + "\" \"" + exe + "\"");
                if (answer.StartsWith("loaded ")) Status("gui.profile.loaded_status");
                else if (answer.StartsWith("other-version ")) Status("gui.profile.other_version_status");
                else if (answer == "timeout") Status("gui.profile.timeout");
                else if (answer == "unanswered") Status("gui.profile.no_answer");
                else Status("gui.profile.refused_status", ProfileProblem(answer));
            }
            CheckProfile();
        }

        // One line from victory.exe (title-profile commands), or why there is none.
        string AskVictory(string arguments)
        {
            try
            {
                using (Process p = new Process())
                {
                    p.StartInfo = Info(Victory, arguments, here, new Dictionary<string, string> { { "VICTORY_MENU_LANGUAGE", Locale.Tag } });
                    string output = null, error = null;
                    p.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e) { if (output == null && !string.IsNullOrWhiteSpace(e.Data)) output = e.Data.Trim(); };
                    p.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e) { if (error == null && !string.IsNullOrWhiteSpace(e.Data)) error = e.Data.Trim(); };
                    p.Start();
                    p.BeginOutputReadLine();
                    p.BeginErrorReadLine();
                    if (!p.WaitForExit(60000)) { EndProcess(p); return "timeout"; }
                    p.WaitForExit();
                    return output ?? (error == null ? "unanswered" : "error " + error);
                }
            }
            catch (Exception e) { return "error " + e.Message; }
        }

        TextBox PathRow(string key, int x, int y, int w, Action pick)
        {
            Label l = Theme.Label(key, Theme.Body, Theme.Text);
            l.Location = new Point(x, y + 5);
            TextBox t = new TextBox();
            t.ReadOnly = true; t.BackColor = Theme.Panel; t.ForeColor = Theme.Text; t.BorderStyle = BorderStyle.FixedSingle;
            t.Font = Theme.Body;
            t.Location = new Point(x + 130, y + 1); t.Width = w - 130 - 96;
            Button b = Theme.Button("gui.main.change", false);
            b.Location = new Point(x + w - 88, y - 1); b.Size = new Size(88, 28);
            b.Click += delegate { pick(); };
            Controls.AddRange(new Control[] { l, t, b });
            return t;
        }

        void ShowPaths()
        {
            string exe = store.Get("game_exe", "");
            gameBox.Text = exe.Length > 0 ? Path.GetDirectoryName(exe) : Locale.Text("gui.main.path_unset");
            string sl = Settings.StreamlineDir(store);
            streamlineBox.Text = sl.Length > 0 ? sl : Locale.Text("gui.main.streamline_unset");
            string ffx = Settings.FidelityFxDir(store);
            fidelityfxBox.Text = ffx.Length > 0 ? ffx : Locale.Text("gui.fidelityfx.unset");
            string cache = Settings.CacheDir(store);
            cacheBox.Text = cache.Length > 0 ? cache : Locale.Text("gui.main.cache_default", Settings.DefaultCacheDir);
        }

        void ChangeLanguage()
        {
            Locale.Select(store.Get("language", "auto"));
            Locale.Refresh(this);
            ShowPaths();
            ShowProfileText();
            panel.Translate();
            Status(statusKey, statusArgs);
            if (menu != null) menu.Translate();
        }

        void Status(string key, params object[] args)
        {
            statusKey = key;
            statusArgs = args;
            status.Text = key.Length == 0 ? "" : Locale.Text(key, args);
        }

        void FirstStart()
        {
            if (!File.Exists(Victory))
            {
                Status("gui.status.missing_release");
                return;
            }
            string exe = store.Get("game_exe", "");
            if (exe.Length == 0 || !File.Exists(exe))
            {
                MessageBox.Show(this, Locale.Text("gui.main.welcome"), Locale.Text("gui.brand"), MessageBoxButtons.OK, MessageBoxIcon.Information);
                PickGame();
            }
            if (store.Get("shortcut_made", "0") != "1" && File.Exists(store.Get("game_exe", "")))
            {
                if (MakeShortcut()) Status("gui.status.shortcut_first");
                store.Set("shortcut_made", "1");
                store.Save();
            }
            // Once, at the first start that has a game folder: this PC is looked at and settings are proposed
            // (not when a shortcut starts the game at once).
            if (!playAtOnce && store.Get("recommended_asked", "0") != "1" && File.Exists(store.Get("game_exe", "")))
            {
                EnsureProfile(store.Get("game_exe", ""));
                store.Set("recommended_asked", "1");
                store.Save();
                if (Recommended.Ask(this, store, card, true)) { panel.Fill(); Status("gui.status.recommended"); }
            }
            if (playAtOnce && File.Exists(store.Get("game_exe", ""))) Play();
        }

        void PickGame()
        {
            while (true)
            {
                string now = store.Get("game_exe", "");
                string chosen = FolderForm.Ask(this, Locale.Text("gui.main.pick_game"), now.Length > 0 ? Path.GetDirectoryName(now) : "", false);
                if (chosen == null) return;
                // (The path of the .exe itself is taken too.)
                string exe = File.Exists(chosen) ? Path.GetFullPath(chosen) : Directory.Exists(chosen) ? Settings.FindExecutable(chosen) : null;
                if (exe != null)
                {
                    store.Set("game_exe", exe);
                    store.Save();
                    ShowPaths();
                    CheckProfile();
                    Status("");
                    return;
                }
                if (MessageBox.Show(this, Locale.Text("gui.main.exe_not_found", chosen), Locale.Text("gui.brand"), MessageBoxButtons.RetryCancel, MessageBoxIcon.Warning) != DialogResult.Retry) return;
            }
        }

        // The folder of sl.interposer.dll: the folder given, or below it (an SDK's bin\x64).
        static string InterposerFolder(string folder, int depth)
        {
            try
            {
                if (File.Exists(Path.Combine(folder, "sl.interposer.dll"))) return folder;
                if (depth == 0) return null;
                foreach (string sub in Directory.GetDirectories(folder))
                {
                    string name = Path.GetFileName(sub).ToLowerInvariant();
                    if (name == "development" || name == "arm64" || name == "x86") continue;   // unsigned or other builds
                    string found = InterposerFolder(sub, depth - 1);
                    if (found != null) return found;
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
            return null;
        }

        void FindStreamline()
        {
            foreach (string guess in new string[] { Environment.GetEnvironmentVariable("VICTORY_STREAMLINE_DIR"), Path.Combine(here, "streamline") })
            {
                if (string.IsNullOrEmpty(guess) || !Directory.Exists(guess)) continue;
                string found = InterposerFolder(guess, 3);
                if (found != null) { store.Set("streamline_dir", found); return; }
            }
            // Off because no Streamline folder is known: marked, so that giving the folder later turns DLSS on, while
            // a player's own "off" stays off.
            if (!store.Has("dlss")) { store.Set("dlss", "off"); store.Set("dlss_off_no_folder", "1"); }
        }

        // The folder of the translated shaders and pipelines (several GB): another drive when C: is full.
        static string Gb(long bytes)
        {
            return bytes >= (1L << 30) ? string.Format("{0:0.0} GB", bytes / (double)(1L << 30)) : string.Format("{0:0} MB", bytes / (double)(1L << 20));
        }

        // "Clear old": `victory caches` lists the shader translations of other builds in the cache
        // folder (by the translator's stamp, apps\victory\src\caches.rs); after the player agrees,
        // `victory caches --delete` removes them. This build's translations, the pipelines, the
        // patched images and the data folder (the saves) are never touched.
        void ClearOldCaches()
        {
            if (game != null) { Status("gui.cache.close_game"); return; }
            if (!File.Exists(Victory)) { Status("gui.status.missing_release"); return; }
            Directory.CreateDirectory(Store.LogDir);
            string log = Path.Combine(Store.LogDir, "caches.log");
            Dictionary<string, string> env = Settings.Environment_(store, card);
            long[] found = new long[2];
            long[] freed = new long[2];
            List<string> kept = new List<string>();
            Action<string> read = delegate(string line)
            {
                string[] parts = line.Split(' ');
                long a, b;
                if (parts.Length == 3 && (parts[0] == "total" || parts[0] == "deleted") && long.TryParse(parts[1], out a) && long.TryParse(parts[2], out b))
                {
                    long[] into = parts[0] == "total" ? found : freed;
                    lock (into) { into[0] = a; into[1] = b; }
                }
                else if (parts.Length >= 2 && parts[0] == "kept") lock (kept) kept.Add(parts[1]);
            };
            Cursor = Cursors.WaitCursor;
            int code;
            try { code = RunTool("caches", env, log, read); }
            finally { Cursor = Cursors.Default; }
            if (code != 0) { Status("gui.cache.inspect_failed"); return; }
            if (found[1] == 0) { Status("gui.cache.none"); return; }
            string where = Settings.CacheDir(store).Length > 0 ? Settings.CacheDir(store) : Settings.DefaultCacheDir;
            string ask = Locale.Text("gui.cache.clear_confirm",
                Gb(found[0]), Path.Combine(where, "shaders"), found[1]);
            if (MessageBox.Show(this, ask, Locale.Text("gui.brand"), MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) != DialogResult.Yes) return;
            Cursor = Cursors.WaitCursor;
            try { code = RunTool("caches --delete", env, log, read); }
            finally { Cursor = Cursors.Default; }
            if (code != 0) { Status("gui.cache.clear_failed"); return; }
            if (kept.Count > 0) Status("gui.cache.freed_kept", Gb(freed[0]), kept.Count);
            else Status("gui.cache.freed", Gb(freed[0]));
        }

        void PickCache()
        {
            {
                string asked = FolderForm.Ask(this, Locale.Text("gui.main.pick_cache", Settings.DefaultCacheDir), store.Get("cache_dir", ""), true);
                if (asked == null) return;
                string chosen;
                try { chosen = Path.GetFullPath(asked); Directory.CreateDirectory(chosen); }
                catch (Exception) { MessageBox.Show(this, Locale.Text("gui.cache.path_invalid", asked), Locale.Text("gui.brand"), MessageBoxButtons.OK, MessageBoxIcon.Warning); return; }
                bool isDefault = string.Equals(chosen.TrimEnd(Path.DirectorySeparatorChar), Settings.DefaultCacheDir.TrimEnd(Path.DirectorySeparatorChar), StringComparison.OrdinalIgnoreCase);
                store.Set("cache_dir", isDefault ? "" : chosen);
                store.Save();
                ShowPaths();
            }
        }

        // A FidelityFX folder found without asking: the one given to the layer, or "fidelityfx" beside Foxhound.
        void FindFidelityFx()
        {
            foreach (string guess in new string[] { Environment.GetEnvironmentVariable("VICTORY_FIDELITYFX_DIR"), Path.Combine(here, "fidelityfx") })
            {
                if (string.IsNullOrEmpty(guess) || !Directory.Exists(guess)) continue;
                string found = Settings.FfxFolder(guess, 4);
                if (found != null && Settings.FfxProblem(found) == null) { store.Set("fidelityfx_dir", found); store.Save(); return; }
            }
        }

        void PickFidelityFx()
        {
            string asked = FolderForm.Ask(this, Locale.Text("gui.fidelityfx.pick"), store.Get("fidelityfx_dir", ""), false);
            if (asked == null) return;
            string found = Directory.Exists(asked) ? Settings.FfxFolder(asked, 4) : null;
            string why = found == null ? Locale.Text("gui.fidelityfx.not_found", Settings.FfxDlls[0]) : Settings.FfxProblem(found);
            if (why != null)
            {
                MessageBox.Show(this, Locale.Text("gui.fidelityfx.unusable", why), Locale.Text("gui.brand"), MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            store.Set("fidelityfx_dir", found);
            store.Save();
            ShowPaths();
            panel.Fill();
        }

        void PickStreamline()
        {
            {
                string asked = FolderForm.Ask(this, Locale.Text("gui.main.pick_streamline"), store.Get("streamline_dir", ""), false);
                if (asked == null) return;
                string found = Directory.Exists(asked) ? InterposerFolder(asked, 3) : null;
                if (found == null)
                {
                    MessageBox.Show(this, Locale.Text("gui.main.streamline_not_found"), Locale.Text("gui.brand"), MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                store.Set("streamline_dir", found);
                if (store.Get("dlss", "off") == "off" && store.Get("dlss_off_no_folder", "") == "1") store.Set("dlss", "balanced");
                store.Set("dlss_off_no_folder", "");
                store.Save();
                ShowPaths();
                panel.Fill();
            }
        }

        bool MakeShortcut()
        {
            try
            {
                string path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "Foxhound.lnk");
                IShellLinkW link = (IShellLinkW)new ShellLinkObject();
                link.SetPath(Application.ExecutablePath);
                link.SetWorkingDirectory(here);
                link.SetDescription(Locale.Text("gui.main.shortcut_description"));
                ((System.Runtime.InteropServices.ComTypes.IPersistFile)link).Save(path, false);
                return true;
            }
            catch (Exception) { return false; }
        }

        // ---- preparing and starting ----

        void Play()
        {
            if (game != null || loading != null) return;
            store.Set("extra", extraBox.Text.Replace("\r", ""));
            store.Save();
            if (!File.Exists(Victory)) { Status("gui.status.missing_victory"); return; }
            string exe = store.Get("game_exe", "");
            if (exe.Length == 0 || !File.Exists(exe)) { PickGame(); exe = store.Get("game_exe", ""); if (exe.Length == 0 || !File.Exists(exe)) return; }
            // (A start at once, from a shortcut: the profile's state before the switches are made of it.)
            EnsureProfile(exe);
            string memory = MemoryCheck.Warning();
            if (memory != null && MessageBox.Show(this, memory, Locale.Text("gui.brand"), MessageBoxButtons.YesNo, MessageBoxIcon.Warning, MessageBoxDefaultButton.Button2) != DialogResult.Yes) return;
            string away = D3d12Check.Away(here);
            if (away != null) { MessageBox.Show(this, away, Locale.Text("gui.brand"), MessageBoxButtons.OK, MessageBoxIcon.Warning); Status("gui.status.missing_victory"); return; }
            bool fetchD3d12 = D3d12Check.Missing(here);
            if (fetchD3d12 && MessageBox.Show(this, D3d12Check.Question, Locale.Text("gui.brand"), MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes)
            {
                Status("gui.status.d3d_required");
                return;
            }
            Dictionary<string, string> env = Settings.Environment_(store, card);
            env["VICTORY_GAME_DIR"] = Path.GetDirectoryName(exe);
            env["VICTORY_MENU_LANGUAGE"] = Locale.Tag;
            string console = Settings.SeriesS(store) ? "series-s" : "series-x";
            cancelled = false;
            loading = new LoadingForm();
            loading.Skipped += delegate { EndProcess(tool); };
            loading.Cancelled += delegate { cancelled = true; EndProcess(tool); EndProcess(game); };
            loading.Show();
            Hide();
            Thread t = new Thread(delegate() { Prepare(exe, console, env, fetchD3d12); });
            t.IsBackground = true;
            t.Start();
        }

        void Ui(Action a)
        {
            try { if (IsHandleCreated) BeginInvoke(a); }
            catch (InvalidOperationException) { }
        }

        void Stage(string stage, string detail, int done, int total, params object[] args)
        {
            Ui(delegate { if (loading != null) loading.Show_(Locale.Text(stage), Locale.Text(detail, args), done, total); });
        }

        // An unattended preparation has no launcher window to return to on failure.
        void PrepareFailed(string key, int code, params object[] args)
        {
            Ui(delegate
            {
                if (prepareOnly) { Environment.ExitCode = code; Application.Exit(); }
                else BackToLauncher(key, args);
            });
        }

        // (Worker thread.) Shaders, pipelines, then the title.
        void Prepare(string exe, string console, Dictionary<string, string> env, bool fetchD3d12)
        {
            try
            {
                Directory.CreateDirectory(Store.LogDir);
                if (fetchD3d12)
                {
                    Stage("gui.loading.d3d", "gui.loading.d3d_detail", -1, 0);
                    int got = RunTool("get-d3d12", env, Path.Combine(Store.LogDir, "get-d3d12.log"), delegate(string line) { });
                    if (cancelled) { PrepareFailed("gui.status.cancelled", 1); return; }
                    if (got != 0 || D3d12Check.Missing(here)) { PrepareFailed("gui.status.d3d_fetch_failed", got == 0 ? 1 : got); return; }
                }
                Dictionary<string, string> toolEnv = new Dictionary<string, string>(env, StringComparer.OrdinalIgnoreCase);
                // The tools cannot ask the card as a run does: NVIDIA and Intel cards run waves of
                // 32 lanes, AMD cards the console's 64.
                if (!card.Amd) toolEnv["VICTORY_HOST_WAVE"] = "32";
                // The shader tools load the same title profile as the run, from this executable.
                toolEnv["VICTORY_TITLE_EXE"] = exe;
                FileInfo layer = new FileInfo(Victory);
                List<string> parts = new List<string>();
                foreach (KeyValuePair<string, string> p in toolEnv)
                    if (Array.IndexOf(Settings.NotOfShaders, p.Key.ToUpperInvariant()) < 0) parts.Add(p.Key + "=" + p.Value);
                parts.Sort(StringComparer.Ordinal);
                // The title profile decides translations too (its key is in the shader cache's): loading one
                // or another makes the shaders translate ahead again.
                string profileFile = Settings.ProfileLoaded ? Path.Combine(Settings.ProfileState.Substring(7), "profile.toml") : "";
                string profileStamp = profileFile.Length > 0 && File.Exists(profileFile) ? Settings.ProfileState + " " + File.GetLastWriteTimeUtc(profileFile).Ticks : "no-profile";
                string stamp = layer.Length + " " + layer.LastWriteTimeUtc.Ticks + " " + Path.GetDirectoryName(exe) + " " + profileStamp + " " + string.Join(" ", parts.ToArray());
                string stampFile = Path.Combine(Store.Dir, "prepared.txt");
                string before = File.Exists(stampFile) ? File.ReadAllText(stampFile) : "";
                int jobs;
                string workers = Settings.TryPrecompileJobs(store.Get("precompile_jobs", "auto"), out jobs)
                    ? " --jobs " + jobs.ToString(CultureInfo.InvariantCulture) : "";
                string prepLog = Path.Combine(Store.LogDir, "prepare.log");
                File.WriteAllText(prepLog, "");
                DateTime began = DateTime.Now;
                if (before != stamp)
                {
                    int total = 0;
                    int.TryParse(store.Get("shader_total", "0"), out total);
                    // The supported build has 25,758 (before a first pass has counted them here).
                    if (total == 0) total = 25758;
                    int last = 0;
                    Stage("gui.loading.shaders", "gui.loading.shaders_detail", -1, 0);
                    int code = RunTool("shaders \"" + Path.GetDirectoryName(exe) + "\"" + workers, toolEnv, prepLog, delegate(string line)
                    {
                        Match m = Regex.Match(line, @"^(\d+) shaders in the cache");
                        if (!m.Success) return;
                        last = int.Parse(m.Groups[1].Value);
                        Stage("gui.loading.shaders", "gui.loading.shaders_progress", last, total, last, (DateTime.Now - began).TotalSeconds);
                    });
                    if (cancelled) { PrepareFailed("gui.status.cancelled", 1); return; }
                    if (code != 0) { PrepareFailed("gui.status.shader_failed", code); return; }
                    File.WriteAllText(stampFile, stamp);
                    if (last > 0) { int t = last; Ui(delegate { store.Set("shader_total", t.ToString()); store.Save(); }); }
                }
                began = DateTime.Now;
                Stage("gui.loading.warm", "gui.loading.warm_detail", -1, 0);
                int known = -1;
                Ui(delegate { if (loading != null) loading.CanSkip(true); });
                int warmCode = RunTool("warm" + workers, toolEnv, prepLog, delegate(string line)
                {
                    Match k = Regex.Match(line, @"^(\d+) pipelines known");
                    if (k.Success) known = int.Parse(k.Groups[1].Value);
                    Match m = Regex.Match(line, @"^(\d+) of (\d+), ");
                    if (!m.Success) return;
                    int done = int.Parse(m.Groups[1].Value), all = int.Parse(m.Groups[2].Value);
                    double spent = (DateTime.Now - began).TotalSeconds;
                    double left = done > 0 ? spent * (all - done) / done : 0;
                    string detail = left >= 600 ? "gui.loading.warm_slow"
                        : left >= 90 ? "gui.loading.warm_minutes" : "gui.loading.warm_seconds";
                    Stage("gui.loading.warm", detail, done, all, done, all, left >= 90 ? left / 60 : left);
                });
                Ui(delegate { if (loading != null) loading.CanSkip(false); });
                if (cancelled) { PrepareFailed("gui.status.cancelled", 1); return; }
                if (prepareOnly)
                {
                    if (warmCode != 0) { PrepareFailed("gui.status.warm_failed", warmCode); return; }
                    Ui(delegate { if (loading != null) { loading.Close(); loading = null; } Application.Exit(); });
                    return;
                }
                Stage("gui.loading.launch", known == 0
                    ? "gui.loading.launch_first"
                    : "gui.loading.launch_detail", -1, 0);
                Ui(delegate { Start(exe, console, env); });
            }
            catch (Exception e)
            {
                string text = e.Message;
                PrepareFailed("gui.status.prepare_failed", 1, text);
            }
        }

        static ProcessStartInfo Info(string exe, string arguments, string folder, Dictionary<string, string> env)
        {
            ProcessStartInfo i = new ProcessStartInfo(exe, arguments);
            i.UseShellExecute = false; i.CreateNoWindow = true;
            i.RedirectStandardOutput = true; i.RedirectStandardError = true;
            i.StandardOutputEncoding = Encoding.UTF8; i.StandardErrorEncoding = Encoding.UTF8;
            i.WorkingDirectory = folder;
            // Switches left over in this session do not reach the run.
            List<string> old = new List<string>();
            foreach (System.Collections.DictionaryEntry e in i.EnvironmentVariables)
                if (e.Key.ToString().StartsWith("VICTORY_", StringComparison.OrdinalIgnoreCase)) old.Add(e.Key.ToString());
            foreach (string k in old) i.EnvironmentVariables.Remove(k);
            foreach (KeyValuePair<string, string> p in env) i.EnvironmentVariables[p.Key] = p.Value;
            return i;
        }

        int RunTool(string arguments, Dictionary<string, string> env, string logFile, Action<string> line)
        {
            object gate = new object();
            using (StreamWriter w = new StreamWriter(logFile, true, new UTF8Encoding(false)))
            using (Process p = new Process())
            {
                w.AutoFlush = true;
                p.StartInfo = Info(Victory, arguments, here, env);
                DataReceivedEventHandler on = delegate(object sender, DataReceivedEventArgs e)
                {
                    if (e.Data == null) return;
                    lock (gate) { w.WriteLine(e.Data); }
                    if (line != null) line(e.Data);
                };
                p.OutputDataReceived += on;
                p.ErrorDataReceived += on;
                lock (gate) { w.WriteLine("> victory.exe " + arguments); }
                p.Start();
                tool = p;
                p.BeginOutputReadLine(); p.BeginErrorReadLine();
                p.WaitForExit();
                tool = null;
                int code = p.ExitCode;
                if (code != 0) w.WriteLine("victory.exe exited with code " + code);
                return code;
            }
        }

        // Ends a tool or the game. The processes `victory warm` starts end by themselves at their
        // next line once the one that started them is gone.
        static void EndProcess(Process p)
        {
            if (p == null) return;
            try
            {
                if (p.HasExited) return;
                p.Kill();
                p.WaitForExit(5000);
            }
            catch (Exception) { }
        }

        void Start(string exe, string console, Dictionary<string, string> env)
        {
            if (cancelled) { BackToLauncher("gui.status.cancelled"); return; }
            try
            {
                // The last 8 logs are kept.
                string[] old = Directory.GetFiles(Store.LogDir, "foxhound-*.log");
                Array.Sort(old, StringComparer.Ordinal);
                for (int n = 0; n < old.Length - 7; n++) { try { File.Delete(old[n]); } catch (IOException) { } }
                // A capture trigger left by an earlier run (the layer watches the file and does not remove it) would
                // capture this run's first frame, and a run takes one capture: F2 then did nothing (2026-11-29).
                try { File.Delete(Path.Combine(Settings.CaptureDir, "go")); } catch (IOException) { } catch (UnauthorizedAccessException) { }
                logPath = Path.Combine(Store.LogDir, "foxhound-" + DateTime.Now.ToString("yyyyMMdd-HHmmss") + ".log");
                log = new StreamWriter(logPath, false, new UTF8Encoding(false));
                log.AutoFlush = true;
                List<string> parts = new List<string>();
                foreach (KeyValuePair<string, string> p in env) if (p.Key != "VICTORY_GAME_DIR") parts.Add(p.Key + "=" + p.Value);
                parts.Sort(StringComparer.Ordinal);
                log.WriteLine("# launcher " + Application.ProductVersion + "; card: " + card.Name + string.Format(" {0:0.#} GB", card.Gb) + "; console=" + console + "; display=" + store.Get("display", "fullscreen") + "; switches: " + string.Join(" ", parts.ToArray()));
                Process p2 = new Process();
                p2.StartInfo = Info(Victory, "run \"" + exe + "\" --console " + console + " --execute", here, env);
                StreamWriter w = log;
                DataReceivedEventHandler on = delegate(object sender, DataReceivedEventArgs e)
                {
                    if (e.Data == null) return;
                    if (e.Data.StartsWith("victory-key ", StringComparison.Ordinal))
                    {
                        string key = e.Data.Substring(12).Trim();
                        Ui(delegate { GameKey(key); });
                    }
                    lock (w) { try { w.WriteLine(e.Data); } catch (ObjectDisposedException) { } }
                };
                p2.OutputDataReceived += on;
                p2.ErrorDataReceived += on;
                p2.Start();
                p2.BeginOutputReadLine(); p2.BeginErrorReadLine();
                game = p2;
                SetPriority();
                window = IntPtr.Zero;
                watch.Start();
            }
            catch (Exception e)
            {
                BackToLauncher("gui.status.start_failed", e.Message);
            }
        }

        void BackToLauncher(string key, params object[] args)
        {
            watch.Stop();
            if (loading != null) { loading.Close(); loading = null; }
            if (menu != null) { menu.Close(); menu = null; }
            if (game != null) { try { game.Dispose(); } catch (Exception) { } game = null; }
            if (log != null) { lock (log) { log.Dispose(); } log = null; }
            window = IntPtr.Zero;
            Status(key, args);
            panel.Fill();
            Show();
            Activate();
        }

        // The last "Error: ..." line the game wrote, with a space in front; "" if none.
        string LastError()
        {
            try
            {
                // The game's output is read to its end first.
                if (game != null) game.WaitForExit();
                string found = "";
                using (FileStream f = new FileStream(logPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                using (StreamReader r = new StreamReader(f))
                {
                    string line;
                    while ((line = r.ReadLine()) != null)
                        if (line.StartsWith("Error: ", StringComparison.Ordinal)) found = line.Substring(7);
                }
                return found.Length > 0 ? "\n\n" + found + "\n\n" : "";
            }
            catch (Exception) { return ""; }
        }

        // ---- while the title runs (every 40 ms) ----

        void Watch()
        {
            if (game == null) return;
            if (game.HasExited)
            {
                int code = 0;
                try { code = game.ExitCode; } catch (InvalidOperationException) { }
                if (quitting) { Application.Exit(); return; }
                if (window == IntPtr.Zero)
                    BackToLauncher("gui.status.ended_early", code, LastError());
                else BackToLauncher("gui.status.ended", code, Path.GetFileName(logPath));
                return;
            }
            if (window == IntPtr.Zero)
            {
                game.Refresh();
                IntPtr h = game.MainWindowHandle;
                if (h == IntPtr.Zero) return;
                window = h;
                if (loading != null) { loading.Close(); loading = null; }
            }
        }

        // A key the game's window was given (its line "victory-key F1" on standard output).
        void GameKey(string key)
        {
            if (game == null) return;
            if (key == "F1")
            {
                if (menu != null && menu.Visible) CloseMenu();
                else OpenMenu();
            }
            // F2 (diagnostics build): the frame being drawn is saved.
            else if (key == "F2" && Settings.Diag(store))
            {
                try
                {
                    Directory.CreateDirectory(Settings.CaptureDir);
                    File.WriteAllText(Path.Combine(Settings.CaptureDir, "go"), "go");
                    File.AppendAllText(Path.Combine(Settings.CaptureDir, "notes.txt"), DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + " F2, log " + Path.GetFileName(logPath) + "\r\n");
                }
                catch (IOException) { }
            }
        }

        void SetPriority()
        {
            if (game == null) return;
            try
            {
                string p = store.Get("priority", "normal");
                game.PriorityClass = p == "high" ? ProcessPriorityClass.High : p == "above" ? ProcessPriorityClass.AboveNormal : ProcessPriorityClass.Normal;
            }
            catch (Exception) { }
        }

        void OpenMenu()
        {
            if (menu == null)
            {
                menu = new MenuForm(store, card);
                menu.Back += CloseMenu;
                menu.Changed += delegate(Opt o)
                {
                    if (o.Key == "priority") SetPriority();
                    if (o.Key == "language") ChangeLanguage();
                };
                menu.Restart += delegate { RestartGame(); };
                menu.Quit += delegate { quitting = true; EndGame(); };
            }
            menu.Refill();
            PlaceMenu();
            menu.Show();
            menu.Activate();
        }

        void PlaceMenu()
        {
            Rectangle m = window != IntPtr.Zero ? Screen.FromHandle(window).Bounds : Screen.PrimaryScreen.Bounds;
            menu.Location = new Point(m.Left + (m.Width - menu.Width) / 2, m.Top + (m.Height - menu.Height) / 2);
        }

        void CloseMenu()
        {
            if (menu != null) menu.Hide();
            if (window != IntPtr.Zero) Native.SetForegroundWindow(window);
        }

        // Asks the window to close, then ends the process (the title has no way out of its own).
        void EndGame()
        {
            if (menu != null) menu.Hide();
            Process p = game;
            if (p == null) return;
            try
            {
                if (!p.HasExited) { p.CloseMainWindow(); if (!p.WaitForExit(2500)) EndProcess(p); p.WaitForExit(5000); }
            }
            catch (Exception) { }
        }

        void RestartGame()
        {
            EndGame();
            BackToLauncher("");
            Play();
        }
    }

    static class Program
    {
        [STAThread]
        static void Main(string[] args)
        {
            Native.SetProcessDPIAware();
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Store store = Store.Load();
            Locale.Select(store.Get("language", "auto"));
            bool first;
            using (Mutex one = new Mutex(true, "FoxhoundLauncher-7c1e", out first))
            {
                if (!first)
                {
                    MessageBox.Show(Locale.Text("gui.main.already_running"), Locale.Text("gui.brand"), MessageBoxButtons.OK, MessageBoxIcon.Information);
                    return;
                }
                // FSR upscaling did not start in the last game (the game leaves this note): the
                // advice once, then the note goes.
                string fsrNote = Path.Combine(Path.GetDirectoryName(Application.ExecutablePath), "fsr-could-not-start.txt");
                if (File.Exists(fsrNote))
                {
                    try { File.Delete(fsrNote); } catch (IOException) { } catch (UnauthorizedAccessException) { }
                    MessageBox.Show(Locale.Text("gui.fidelityfx.driver_warning"), Locale.Text("gui.brand"), MessageBoxButtons.OK, MessageBoxIcon.Warning);
                }
                Application.Run(new MainForm(args, store));
            }
        }
    }
}
