using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;

[ComImport, Guid("33C53A50-F456-4884-B049-85FD643ECFED")]
class TFInputProcessorProfiles { }

[ComImport, Guid("529A9E6B-6587-4F23-AB9E-9C7D683E3C50")]
class TFThreadMgr { }

[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("4EA48A35-60AE-446F-8FD6-E6A8D82459F7")]
interface ITfSource
{
    [PreserveSig] int AdviseSink([In] ref Guid riid, [MarshalAs(UnmanagedType.IUnknown)] object punk, out uint pdwCookie);
    [PreserveSig] int UnadviseSink(uint dwCookie);
}

[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("B246CB75-A93E-4652-BF8C-B3FE0CFD7E57")]
interface ITfActiveLanguageProfileNotifySink
{
    [PreserveSig] int OnActivated([In] ref Guid clsid, [In] ref Guid guidProfile,
        [MarshalAs(UnmanagedType.Bool)] bool fActivated);
}

[ComVisible(true)]
class LanguageProfileNotifySink : ITfActiveLanguageProfileNotifySink
{
    public int OnActivated(ref Guid clsid, ref Guid guidProfile, bool fActivated)
    {
        long qpc = Stopwatch.GetTimestamp();
        try { SuixieFirstKeyTest.Program.RecordProfileEvent(qpc, clsid, guidProfile, fActivated); } catch { }
        return 0;
    }
}

[ComImport, InterfaceType(ComInterfaceType.InterfaceIsIUnknown), Guid("1F02B6C5-7842-4EE6-8A0B-9A24183A95CA")]
interface ITfInputProcessorProfiles
{
    [PreserveSig] int Register([In] ref Guid rclsid);
    [PreserveSig] int Unregister([In] ref Guid rclsid);
    [PreserveSig] int AddLanguageProfile([In] ref Guid rclsid, [In] ushort langid, [In] ref Guid guidProfile,
        [In, MarshalAs(UnmanagedType.LPWStr)] string pchDesc, [In] uint cchDesc,
        [In, MarshalAs(UnmanagedType.LPWStr)] string pchIconFile, [In] uint cchIconFile, [In] uint uIconIndex);
    [PreserveSig] int RemoveLanguageProfile([In] ref Guid rclsid, [In] ushort langid, [In] ref Guid guidProfile);
    [PreserveSig] int EnumInputProcessorInfo([Out] out IntPtr ppEnum);
    [PreserveSig] int GetDefaultLanguageProfile([In] ushort langid, [In] ref Guid catid,
        [Out] out Guid pclsid, [Out] out Guid pguidProfile);
    [PreserveSig] int SetDefaultLanguageProfile([In] ushort langid, [In] ref Guid rclsid, [In] ref Guid guidProfile);
    [PreserveSig] int ActivateLanguageProfile([In] ref Guid rclsid, [In] ushort langid, [In] ref Guid guidProfile);
    [PreserveSig] int GetActiveLanguageProfile([In] ref Guid rclsid, [Out] out ushort plangid, [Out] out Guid pguidProfile);
}

namespace SuixieFirstKeyTest
{
    static class Native
    {
        public const uint KEYEVENTF_KEYUP = 0x0002;
        public const uint KEYEVENTF_EXTENDEDKEY = 0x0001;
        public const uint MOUSEEVENTF_LEFTDOWN = 0x0002;
        public const uint MOUSEEVENTF_LEFTUP = 0x0004;
        public const int SW_RESTORE = 9;
        public const int SW_SHOW = 5;
        public const uint WM_CLOSE = 0x0010;

        [StructLayout(LayoutKind.Sequential)]
        public struct POINT { public int X; public int Y; }

        [StructLayout(LayoutKind.Sequential)]
        public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }

        [StructLayout(LayoutKind.Sequential)]
        public struct GUITHREADINFO
        {
            public uint cbSize;
            public uint flags;
            public IntPtr hwndActive;
            public IntPtr hwndFocus;
            public IntPtr hwndCapture;
            public IntPtr hwndMenuOwner;
            public IntPtr hwndMoveSize;
            public IntPtr hwndCaret;
            public RECT rcCaret;
        }

        [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
        [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
        [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
        [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr hWnd);
        [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr hWnd);
        [DllImport("user32.dll")] public static extern void SwitchToThisWindow(IntPtr hWnd, bool fAltTab);
        [DllImport("user32.dll")] public static extern bool AttachThreadInput(uint idAttach, uint idAttachTo, bool fAttach);
        [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
        [DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
        [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr hWnd, int X, int Y, int nWidth, int nHeight, bool bRepaint);
        [DllImport("user32.dll")] public static extern IntPtr WindowFromPoint(POINT point);
        [DllImport("user32.dll")] public static extern bool SetCursorPos(int X, int Y);
        [DllImport("user32.dll")] public static extern bool GetCursorPos(out POINT point);
        [DllImport("user32.dll")] public static extern void mouse_event(uint dwFlags, uint dx, uint dy, uint dwData, UIntPtr dwExtraInfo);
        [DllImport("user32.dll")] public static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);
        [DllImport("user32.dll")] public static extern uint MapVirtualKey(uint uCode, uint uMapType);
        [DllImport("user32.dll")] public static extern short GetAsyncKeyState(int vKey);
        [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr hWnd, uint Msg, IntPtr wParam, IntPtr lParam);
        [DllImport("user32.dll")] public static extern bool GetGUIThreadInfo(uint idThread, ref GUITHREADINFO pgui);
        [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern int GetWindowText(IntPtr hWnd, StringBuilder lpString, int nMaxCount);
        [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr FindWindowEx(IntPtr hwndParent, IntPtr hwndChildAfter, string lpszClass, string lpszWindow);
    }

    static class Program
    {
        const string PimeClsidText = "35F67E9D-A54D-4177-9697-8B0AB71A9E04";
        const string SuixieProfileText = "D0591405-9035-47E7-A03A-33935185F9DE";
        static readonly Guid PimeClsid = new Guid(PimeClsidText);
        static readonly Guid SuixieProfile = new Guid(SuixieProfileText);
        static readonly Guid MsPinyinClsid = new Guid("81D4E9C9-1D3B-41BC-9E6C-4B40BF79E35E");
        static readonly Guid MsPinyinProfile = new Guid("FA550B04-5AD7-411F-A5AC-CA038EC515D7");
        static readonly int[] KeyCodes = new int[] { 0x4E, 0x49, 0x48, 0x41, 0x4F, 0x4D, 0x41, 0x20 };
        static readonly string TargetText = "nihaoma";

        static string scenario = "continuous";
        static int delayMs = 0;
        static int trials = 5;
        static int interKeyMs = 80;
        static string outPath = @"E:\AI\local\tests\first_key_results.txt";
        static int winspaceCycleLength = 0;

        static Form form;
        static TextBox tb1;
        static TextBox tb2;
        static Button focusHolder;
        static Label label;
        static IntPtr originalForeground;
        static Native.POINT originalCursor;
        static IntPtr notepadHwnd = IntPtr.Zero;
        static bool capsChanged = false;
        static int exitCode = 0;
        static Stopwatch clock = Stopwatch.StartNew();

        static readonly object stateLock = new object();
        static string focusedName = "";
        static long focusQpc = 0;
        static long formActivatedQpc = 0;
        static string waitFocusName = null;
        static AutoResetEvent focusEvent = new AutoResetEvent(false);
        static AutoResetEvent formEvent = new AutoResetEvent(false);
        static volatile bool trialActive = false;
        static TextBox currentTarget = null;
        static long firstTextQpc = 0;
        static string firstTextValue = null;

        static readonly uint SelfPid = (uint)Process.GetCurrentProcess().Id;
        static readonly object timelineLock = new object();
        static readonly List<TimelineEvent> timelineEvents = new List<TimelineEvent>();
        static volatile bool timelineArmed = false;
        static long timelineArmQpc = 0;
        static bool connectorWasPresent = false;
        static IntPtr connectorDetectedHwnd = IntPtr.Zero;
        static bool connectorMonitorStarted = false;
        static volatile bool connectorMonitorStop = false;
        static ITfSource tfSource = null;
        static uint tfSinkCookie = 0;
        static LanguageProfileNotifySink profileSink = null;
        static bool tfSinkAdvised = false;
        static string profileSinkStatus = "not_advised";

        static string outcomeFile;
        static readonly UTF8Encoding Utf8NoBom = new UTF8Encoding(false);

        static long Now() { return Stopwatch.GetTimestamp(); }
        static double Ms(long a, long b) { return (b - a) * 1000.0 / Stopwatch.Frequency; }

        class TimelineEvent
        {
            public long Qpc;
            public string Name;
            public string Detail;
        }

        static void AddTimeline(long qpc, string name, string detail)
        {
            if (!timelineArmed) return;
            lock (timelineLock)
            {
                if (timelineArmed) timelineEvents.Add(new TimelineEvent { Qpc = qpc, Name = name, Detail = detail });
            }
        }

        static void BeginTimeline()
        {
            timelineArmed = false;
            Thread.Sleep(2);
            lock (timelineLock)
            {
                timelineEvents.Clear();
                timelineArmQpc = Now();
            }
            connectorWasPresent = false;
            connectorDetectedHwnd = IntPtr.Zero;
            timelineArmed = true;
            // Give the connector monitor a chance to enter its polling loop
            // before the measured input action begins.
            Thread.Sleep(3);
            AddTimeline(Now(), "timeline_armed", "");
        }

        static List<TimelineEvent> EndTimeline()
        {
            timelineArmed = false;
            Thread.Sleep(2);
            lock (timelineLock)
            {
                return new List<TimelineEvent>(timelineEvents);
            }
        }

        internal static void RecordProfileEvent(long qpc, Guid clsid, Guid profile, bool active)
        {
            if (!timelineArmed) return;
            string cls = clsid == PimeClsid ? "pime" : clsid == MsPinyinClsid ? "mspinyin" : clsid.ToString();
            string prof = profile == SuixieProfile ? "suixie" : profile == MsPinyinProfile ? "mspinyin" : profile.ToString();
            AddTimeline(qpc, "tsf_profile_notify", "clsid=" + cls + ";profile=" + prof + ";active=" + (active ? "1" : "0"));
        }

        static void OnProbeWindowMessage(int msg, IntPtr wParam, IntPtr lParam)
        {
            if (!timelineArmed) return;
            string name;
            switch (msg)
            {
                case 0x0007: name = "wnd_setfocus"; break;
                case 0x0008: name = "wnd_killfocus"; break;
                case 0x0051: name = "wnd_inputlangchange"; break;
                case 0x0100: name = "wnd_keydown"; break;
                case 0x0101: name = "wnd_keyup"; break;
                case 0x0102: name = "wnd_char"; break;
                case 0x010D: name = "wnd_ime_startcomposition"; break;
                case 0x010E: name = "wnd_ime_endcomposition"; break;
                case 0x010F: name = "wnd_ime_composition"; break;
                case 0x0282: name = "wnd_ime_notify"; break;
                default: return;
            }
            string detail = "";
            if (msg == 0x010F) detail = "flags=0x" + lParam.ToInt64().ToString("X");
            else if (msg == 0x0282) detail = "code=0x" + wParam.ToInt64().ToString("X");
            else if (msg == 0x0100 || msg == 0x0101)
            {
                int vk = wParam.ToInt32();
                if (vk == 0x4E) detail = "key=n";
                else if (vk == 0x49) detail = "key=i";
                else if (vk == 0x48) detail = "key=h";
                else if (vk == 0x41) detail = "key=a";
                else if (vk == 0x4F) detail = "key=o";
                else if (vk == 0x4D) detail = "key=m";
                else if (vk == 0x20) detail = "key=space";
                else if (vk == 0x5B || vk == 0x5C) detail = "key=win";
                else detail = "key=other";
            }
            AddTimeline(Now(), name, detail);
        }

        static bool FindOwnConnectorWindow(out IntPtr found)
        {
            found = IntPtr.Zero;
            IntPtr child = IntPtr.Zero;
            while (true)
            {
                child = Native.FindWindowEx(new IntPtr(-3), child, "PIME_AsyncConnector_MsgWnd", null);
                if (child == IntPtr.Zero) break;
                uint pid = 0;
                Native.GetWindowThreadProcessId(child, out pid);
                if (pid == SelfPid)
                {
                    found = child;
                    return true;
                }
            }
            return false;
        }

        static void StartConnectorMonitor()
        {
            if (connectorMonitorStarted) return;
            connectorMonitorStarted = true;
            Thread t = new Thread(ConnectorMonitorLoop);
            t.IsBackground = true;
            t.Name = "PimeConnectorMonitor";
            t.Start();
        }

        static void ConnectorMonitorLoop()
        {
            while (!connectorMonitorStop)
            {
                if (!timelineArmed)
                {
                    connectorWasPresent = false;
                    connectorDetectedHwnd = IntPtr.Zero;
                    Thread.Sleep(2);
                    continue;
                }
                IntPtr h;
                bool present = FindOwnConnectorWindow(out h);
                if (present != connectorWasPresent)
                {
                    long q = Now();
                    if (present)
                        AddTimeline(q, "connector_appear", "hwnd=0x" + h.ToInt64().ToString("X"));
                    else
                        AddTimeline(q, "connector_disappear", "hwnd=0x" + connectorDetectedHwnd.ToInt64().ToString("X"));
                    connectorWasPresent = present;
                    connectorDetectedHwnd = present ? h : IntPtr.Zero;
                }
                Thread.SpinWait(200);
            }
        }

        static void AdviseProfileSink()
        {
            try
            {
                object mgr = new TFThreadMgr();
                IntPtr unknown = Marshal.GetIUnknownForObject(mgr);
                Guid iid = typeof(ITfSource).GUID;
                IntPtr pSource;
                int hrQi = Marshal.QueryInterface(unknown, ref iid, out pSource);
                Marshal.Release(unknown);
                if (hrQi != 0)
                {
                    profileSinkStatus = "QueryInterface(ITfSource) hr=0x" + hrQi.ToString("X8");
                    return;
                }
                ITfSource source = (ITfSource)Marshal.GetObjectForIUnknown(pSource);
                Marshal.Release(pSource);
                LanguageProfileNotifySink sink = new LanguageProfileNotifySink();
                Guid notifyIid = typeof(ITfActiveLanguageProfileNotifySink).GUID;
                uint cookie;
                int hr = source.AdviseSink(ref notifyIid, sink, out cookie);
                if (hr == 0)
                {
                    tfSource = source;
                    tfSinkCookie = cookie;
                    profileSink = sink;
                    tfSinkAdvised = true;
                    profileSinkStatus = "advised cookie=" + cookie;
                }
                else
                {
                    profileSinkStatus = "AdviseSink hr=0x" + hr.ToString("X8");
                }
            }
            catch (Exception ex)
            {
                profileSinkStatus = "exception:" + ex.Message;
            }
        }

        static void UnadviseProfileSink()
        {
            try
            {
                if (tfSinkAdvised && tfSource != null)
                {
                    tfSource.UnadviseSink(tfSinkCookie);
                    tfSinkAdvised = false;
                }
            }
            catch { }
        }

        [STAThread]
        static int Main(string[] args)
        {
            ParseArgs(args);
            if (!Directory.Exists(Path.GetDirectoryName(outPath))) Directory.CreateDirectory(Path.GetDirectoryName(outPath));
            outcomeFile = outPath;
            File.WriteAllText(outcomeFile, "", Utf8NoBom);
            originalForeground = Native.GetForegroundWindow();
            Native.GetCursorPos(out originalCursor);
            bool capsOn = (Native.GetAsyncKeyState(0x14) & 0x0001) != 0;
            if (capsOn)
            {
                ToggleCaps();
                capsChanged = true;
                Thread.Sleep(120);
            }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            BuildForm();
            Application.Run(form);
            return exitCode;
        }

        static void ParseArgs(string[] args)
        {
            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i];
                if (a == "--scenario" && i + 1 < args.Length) scenario = args[++i];
                else if (a == "--delay" && i + 1 < args.Length) delayMs = int.Parse(args[++i]);
                else if (a == "--trials" && i + 1 < args.Length) trials = int.Parse(args[++i]);
                else if (a == "--interkey" && i + 1 < args.Length) interKeyMs = int.Parse(args[++i]);
                else if (a == "--out" && i + 1 < args.Length) outPath = args[++i];
            }
        }

        static void BuildForm()
        {
            string title = "Suixie first-key test - " + scenario + " - delay " + delayMs + "ms";
            form = new Form();
            form.Text = title;
            form.StartPosition = FormStartPosition.Manual;
            form.Location = new Point(40, 140);
            form.Size = new Size(540, 230);
            form.FormBorderStyle = FormBorderStyle.FixedSingle;
            form.MaximizeBox = false;
            form.MinimizeBox = false;
            // Keep the isolated test window visible above other apps so an
            // injected click cannot land on the user's foreground window.
            form.TopMost = true;

            label = new Label();
            label.Text = "Testing " + TargetText + " in an isolated window. Do not type here.";
            label.AutoSize = true;
            label.Location = new Point(16, 12);
            form.Controls.Add(label);

            tb1 = new ProbeTextBox();
            tb1.Location = new Point(16, 50);
            tb1.Width = 490;
            tb1.TabIndex = 1;
            tb1.TabStop = false;
            tb1.Enter += OnTextBoxEnter;
            tb1.TextChanged += OnTextBoxChanged;
            form.Controls.Add(tb1);

            tb2 = new ProbeTextBox();
            tb2.Location = new Point(16, 96);
            tb2.Width = 490;
            tb2.TabIndex = 2;
            tb2.TabStop = false;
            tb2.Enter += OnTextBoxEnter;
            tb2.TextChanged += OnTextBoxChanged;
            form.Controls.Add(tb2);

            focusHolder = new Button();
            focusHolder.Text = "Focus holder";
            focusHolder.Location = new Point(16, 148);
            focusHolder.Size = new Size(110, 28);
            focusHolder.TabIndex = 0;
            focusHolder.TabStop = true;
            form.Controls.Add(focusHolder);

            form.ActiveControl = focusHolder;
            form.Activated += delegate
            {
                lock (stateLock) { formActivatedQpc = Now(); }
                formEvent.Set();
            };
            form.Shown += delegate
            {
                focusHolder.Focus();
                AdviseProfileSink();
                StartConnectorMonitor();
                Thread worker = new Thread(Worker);
                worker.IsBackground = true;
                worker.Start();
            };
        }

        static void OnTextBoxEnter(object sender, EventArgs e)
        {
            TextBox tb = (TextBox)sender;
            string name = tb == tb1 ? "tb1" : "tb2";
            lock (stateLock)
            {
                focusedName = name;
                focusQpc = Now();
                if (waitFocusName == name) focusEvent.Set();
            }
        }

        static void OnTextBoxChanged(object sender, EventArgs e)
        {
            if (!trialActive || sender != currentTarget) return;
            lock (stateLock)
            {
                if (firstTextQpc == 0)
                {
                    firstTextQpc = Now();
                    firstTextValue = ((TextBox)sender).Text;
                }
            }
        }

        static T UiGet<T>(Func<T> func)
        {
            return (T)form.Invoke(func);
        }

        static void UiDo(Action action)
        {
            form.Invoke(action);
        }

        static void Worker()
        {
            try
            {
                if (scenario == "new-app")
                {
                    // No warmup: first activation after launch is the measurement.
                    // Avoid any deliberate delay before the first click.
                    ForceForeground(form.Handle);
                    for (int i = 0; i < trials; i++)
                    {
                        RunTrial(tb1, "new-app", "focus");
                    }
                    LogHeader();
                }
                else
                {
                    Thread.Sleep(100);
                    LogHeader();
                    // Warm up the existing connection before focus-switch trials.
                    ForceForeground(form.Handle);
                    WaitForFocusAfterClick(tb1, 1500, true);
                    Thread.Sleep(1200);
                    if (scenario == "cross-app" || scenario == "cross-ime") StartNotepad();
                    for (int i = 0; i < trials; i++)
                    {
                        if (scenario == "continuous")
                        {
                            RunTrial(tb1, "continuous", "reset");
                        }
                        else if (scenario == "switch-box")
                        {
                            TextBox target = (i % 2 == 0) ? tb2 : tb1;
                            RunTrial(target, "switch-box", "focus");
                        }
                        else if (scenario == "cross-app")
                        {
                            RunTrial(tb1, "cross-app", "form");
                        }
                        else if (scenario == "cross-ime")
                        {
                            RunTrial(tb1, "cross-ime", "form");
                        }
                        else if (scenario == "profile-switch")
                        {
                            RunTrial(tb1, "profile-switch", "profile");
                        }
                        else if (scenario == "winspace")
                        {
                            if (winspaceCycleLength == 0) CalibrateWinSpace();
                            RunTrial(tb1, "winspace", "winspace");
                        }
                        else
                        {
                            throw new Exception("unknown scenario: " + scenario);
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                exitCode = 1;
                LogRaw("{\"event\":\"fatal\",\"message\":" + Q(ex.ToString()) + "}");
            }
            finally
            {
                Cleanup();
                try { form.BeginInvoke(new Action(delegate { form.Close(); })); } catch { }
            }
        }

        static void WaitForFocusAfterClick(TextBox target, int timeoutMs, bool warmup)
        {
            string targetName = target == tb1 ? "tb1" : "tb2";
            lock (stateLock)
            {
                waitFocusName = targetName;
                focusQpc = 0;
            }
            focusEvent.Reset();
            Native.POINT p = UiGet<Native.POINT>(delegate
            {
                Point sp = target.PointToScreen(new Point(target.Width / 2, target.Height / 2));
                Native.POINT np = new Native.POINT();
                np.X = sp.X; np.Y = sp.Y;
                return np;
            });
            Native.POINT at = new Native.POINT(); at.X = p.X; at.Y = p.Y;
            IntPtr under = Native.WindowFromPoint(at);
            uint underPid = 0;
            Native.GetWindowThreadProcessId(under, out underPid);
            if (underPid != (uint)Process.GetCurrentProcess().Id)
                throw new Exception("click target not ours; under pid=" + underPid);
            Native.SetCursorPos(p.X, p.Y);
            Thread.Sleep(10);
            Native.mouse_event(Native.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, UIntPtr.Zero);
            Thread.Sleep(10);
            Native.mouse_event(Native.MOUSEEVENTF_LEFTUP, 0, 0, 0, UIntPtr.Zero);
            if (!focusEvent.WaitOne(timeoutMs))
                throw new Exception("no focus event after click on " + targetName);
            if (warmup) Thread.Sleep(150);
        }

        static void RunTrial(TextBox target, string scenarioName, string sourceMode)
        {
            string targetName = target == tb1 ? "tb1" : "tb2";
            long resetTicks = 0;
            long clickTicks = 0;
            long tFocus = 0;
            long tKey0 = 0;
            long profileSwitchStart = 0;
            string eventSource = sourceMode;
            string error = null;
            string finalText = null;
            string firstText = null;
            long tFirstText = 0;
            bool fgOk = false;
            bool targetFocused = false;
            string activeProfile = "";
            string otherProfile = "";
            bool notepadWinspaceSent = false;
            bool timelineBegun = false;
            List<TimelineEvent> timelineSnapshot = null;

            try
            {
                if (sourceMode == "winspace")
                {
                    string startStatus = UiGet<string>(delegate { return ProfileStatus(); });
                    if (!StatusIsSuixie(startStatus))
                        throw new Exception("winspace setup not Suixie: " + startStatus);
                    for (int k = 0; k < winspaceCycleLength - 1; k++)
                    {
                        SendWinSpace();
                        Thread.Sleep(250);
                    }
                    otherProfile = UiGet<string>(delegate { return ProfileStatus(); });
                    if (StatusIsSuixie(otherProfile))
                        throw new Exception("winspace predecessor is still Suixie: " + otherProfile);
                }
                if (sourceMode == "form")
                {
                    if (!ForceForeground(notepadHwnd)) throw new Exception("could not foreground Notepad");
                    Thread.Sleep(250);
                    if (scenarioName == "cross-ime")
                    {
                        SendWinSpace();
                        notepadWinspaceSent = true;
                        Thread.Sleep(300);
                    }
                }
                if (sourceMode == "profile")
                {
                    int switchHr = UiGet<int>(delegate
                    {
                        return ActivateProfile(MsPinyinClsid, 0x0804, MsPinyinProfile);
                    });
                    if (switchHr != 0) throw new Exception("activate MS Pinyin failed hr=0x" + switchHr.ToString("X8"));
                    Thread.Sleep(200);
                    otherProfile = UiGet<string>(delegate { return QueryActiveProfileFor(MsPinyinClsid); });
                }
                UiDo(delegate
                {
                    trialActive = false;
                    currentTarget = target;
                    tb1.Clear();
                    tb2.Clear();
                });

                if (sourceMode == "reset")
                {
                    UiDo(delegate { trialActive = true; currentTarget = target; lock (stateLock) { firstTextQpc = 0; firstTextValue = null; } });
                    BeginTimeline();
                    timelineBegun = true;
                    resetTicks = Now();
                    WaitUntil(resetTicks, delayMs);
                }
                else if (sourceMode == "focus")
                {
                    string name = targetName;
                    lock (stateLock) { waitFocusName = name; focusQpc = 0; }
                    focusEvent.Reset();
                    UiDo(delegate
                    {
                        trialActive = true;
                        currentTarget = target;
                        lock (stateLock) { firstTextQpc = 0; firstTextValue = null; }
                    });
                    Native.POINT p = UiGet<Native.POINT>(delegate
                    {
                        Point sp = target.PointToScreen(new Point(target.Width / 2, target.Height / 2));
                        Native.POINT np = new Native.POINT(); np.X = sp.X; np.Y = sp.Y; return np;
                    });
                    Native.POINT at = new Native.POINT(); at.X = p.X; at.Y = p.Y;
                    IntPtr under = Native.WindowFromPoint(at);
                    uint underPid = 0;
                    Native.GetWindowThreadProcessId(under, out underPid);
                    if (underPid != (uint)Process.GetCurrentProcess().Id)
                        throw new Exception("click target not ours; under pid=" + underPid);
                    BeginTimeline();
                    timelineBegun = true;
                    Native.SetCursorPos(p.X, p.Y);
                    clickTicks = Now();
                    Native.mouse_event(Native.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, UIntPtr.Zero);
                    Native.mouse_event(Native.MOUSEEVENTF_LEFTUP, 0, 0, 0, UIntPtr.Zero);
                    if (!focusEvent.WaitOne(1500))
                        throw new Exception("no focus event after click on " + targetName);
                    lock (stateLock) { tFocus = focusQpc; }
                    WaitUntil(tFocus, delayMs);
                }
                else if (sourceMode == "form")
                {
                    UiDo(delegate
                    {
                        trialActive = true;
                        currentTarget = target;
                        lock (stateLock) { firstTextQpc = 0; firstTextValue = null; formActivatedQpc = 0; }
                    });
                    formEvent.Reset();
                    BeginTimeline();
                    timelineBegun = true;
                    if (!ForceForeground(form.Handle)) throw new Exception("could not refocus test window");
                    if (!formEvent.WaitOne(1500)) throw new Exception("no form-activated event after window switch");
                    lock (stateLock) { tFocus = formActivatedQpc; }
                    WaitUntil(tFocus, delayMs);
                }
                else if (sourceMode == "profile")
                {
                    UiDo(delegate
                    {
                        trialActive = true;
                        currentTarget = target;
                        lock (stateLock) { firstTextQpc = 0; firstTextValue = null; }
                    });
                    BeginTimeline();
                    timelineBegun = true;
                    profileSwitchStart = Now();
                    int switchHr = UiGet<int>(delegate
                    {
                        return ActivateProfile(PimeClsid, 0x0804, SuixieProfile);
                    });
                    tFocus = Now();
                    if (switchHr != 0) throw new Exception("activate Suixie failed hr=0x" + switchHr.ToString("X8"));
                    WaitUntil(tFocus, delayMs);
                }
                else if (sourceMode == "winspace")
                {
                    UiDo(delegate
                    {
                        trialActive = true;
                        currentTarget = target;
                        lock (stateLock) { firstTextQpc = 0; firstTextValue = null; }
                    });
                    BeginTimeline();
                    timelineBegun = true;
                    profileSwitchStart = Now();
                    SendWinSpace();
                    tFocus = Now();
                    WaitUntil(tFocus, delayMs);
                }

                // Safety: only inject if our own window is foreground.
                fgOk = IsOwnProcessForeground();
                targetFocused = IsTargetFocused(target);
                if (!fgOk || !targetFocused)
                    throw new Exception("unsafe focus: fgOk=" + fgOk + " targetFocused=" + targetFocused);
                if (!ModifiersClear())
                    throw new Exception("modifier key is held");

                tKey0 = Now();
                SendKeySequence();
                Thread.Sleep(450);

                finalText = UiGet<string>(delegate { return target.Text; });
                lock (stateLock)
                {
                    tFirstText = firstTextQpc;
                    firstText = firstTextValue;
                }
                activeProfile = UiGet<string>(delegate { return QueryActiveProfile(); });
                if (timelineBegun)
                {
                    timelineSnapshot = EndTimeline();
                    timelineBegun = false;
                }
                UiDo(delegate
                {
                    trialActive = false;
                    if (form.ContainsFocus) { }
                });
                if (IsOwnProcessForeground())
                {
                    SendKey(0x1B);
                    Thread.Sleep(80);
                }
                UiDo(delegate { tb1.Clear(); tb2.Clear(); });
            }
            catch (Exception ex)
            {
                error = ex.Message;
                exitCode = 1;
            }
            finally
            {
                if (timelineBegun)
                {
                    try { timelineSnapshot = EndTimeline(); } catch { }
                    timelineBegun = false;
                }
                long tEnd = Now();
                string line = "{";
                line += "\"event\":\"trial\"";
                line += ",\"scenario\":" + Q(scenarioName);
                line += ",\"trial\":" + (currentTrialCounter++);
                line += ",\"intended_delay_ms\":" + delayMs;
                line += ",\"inter_key_ms\":" + interKeyMs;
                line += ",\"target\":" + Q(targetName);
                line += ",\"source\":" + Q(eventSource);
                line += ",\"focus_to_key0_ms\":" + Num(tFocus, tKey0, tKey0 != 0 && tFocus != 0);
                line += ",\"profile_switch_call_ms\":" + Num(profileSwitchStart, tFocus, profileSwitchStart != 0 && tFocus != 0);
                line += ",\"profile_start_to_key0_ms\":" + Num(profileSwitchStart, tKey0, profileSwitchStart != 0 && tKey0 != 0);
                line += ",\"reset_to_key0_ms\":" + Num(resetTicks, tKey0, tKey0 != 0 && resetTicks != 0);
                line += ",\"click_to_key0_ms\":" + Num(clickTicks, tKey0, tKey0 != 0 && clickTicks != 0);
                line += ",\"focus_to_first_text_ms\":" + Num(tFocus, tFirstText, tFirstText != 0 && tFocus != 0);
                line += ",\"first_text\":" + Q(firstText);
                line += ",\"final_text\":" + Q(finalText);
                line += ",\"foreground_ok\":" + (fgOk ? "true" : "false");
                line += ",\"target_focused\":" + (targetFocused ? "true" : "false");
                line += ",\"active_profile\":" + Q(activeProfile);
                line += ",\"suixie_active\":" + Q(activeProfile != null && activeProfile.Contains("d0591405-9035-47e7-a03a-33935185f9de") ? "true" : "false");
                line += ",\"other_profile_active\":" + Q(otherProfile);
                line += ",\"winspace_cycle_length\":" + winspaceCycleLength;
                line += ",\"notepad_winspace_sent\":" + (notepadWinspaceSent ? "true" : "false");
                line += ",\"focus_qpc\":" + tFocus;
                line += ",\"key0_qpc\":" + tKey0;
                line += ",\"first_text_qpc\":" + tFirstText;
                line += ",\"timeline\":[";
                if (timelineSnapshot != null)
                {
                    for (int i = 0; i < timelineSnapshot.Count; i++)
                    {
                        if (i > 0) line += ",";
                        TimelineEvent ev = timelineSnapshot[i];
                        line += "{\"qpc\":" + ev.Qpc + ",\"event\":" + Q(ev.Name) + ",\"detail\":" + Q(ev.Detail) + "}";
                    }
                }
                line += "]";
                line += ",\"error\":" + Q(error);
                line += "}";
                LogRaw(line);
                if (error != null) throw new Exception(error);
            }
        }

        static int currentTrialCounter = 0;

        static void WaitUntil(long startTicks, int delayMilliseconds)
        {
            if (delayMilliseconds <= 0) return;
            long target = startTicks + (long)(delayMilliseconds / 1000.0 * Stopwatch.Frequency);
            long remaining = target - Now();
            if (remaining > 0)
            {
                double ms = remaining * 1000.0 / Stopwatch.Frequency;
                Thread.Sleep((int)Math.Max(1, ms) - 1);
                while (Now() < target) Thread.SpinWait(100);
            }
        }

        static bool IsOwnProcessForeground()
        {
            IntPtr fg = Native.GetForegroundWindow();
            uint pid = 0;
            Native.GetWindowThreadProcessId(fg, out pid);
            return pid == (uint)Process.GetCurrentProcess().Id;
        }

        static bool IsTargetFocused(TextBox target)
        {
            uint pid = 0;
            uint tid = Native.GetWindowThreadProcessId(form.Handle, out pid);
            Native.GUITHREADINFO info = new Native.GUITHREADINFO();
            info.cbSize = (uint)Marshal.SizeOf(typeof(Native.GUITHREADINFO));
            if (!Native.GetGUIThreadInfo(tid, ref info)) return false;
            return info.hwndFocus == target.Handle;
        }

        static bool ModifiersClear()
        {
            int[] keys = new int[] { 0x10, 0x11, 0x12, 0x5B, 0x5C };
            foreach (int k in keys) if ((Native.GetAsyncKeyState(k) & 0x8000) != 0) return false;
            return true;
        }

        static void SendKey(int vk)
        {
            uint scan = Native.MapVirtualKey((uint)vk, 0);
            Native.keybd_event((byte)vk, (byte)scan, 0, UIntPtr.Zero);
            Thread.Sleep(5);
            Native.keybd_event((byte)vk, (byte)scan, Native.KEYEVENTF_KEYUP, UIntPtr.Zero);
        }

        static void SendKeySequence()
        {
            for (int i = 0; i < KeyCodes.Length; i++)
            {
                SendKey(KeyCodes[i]);
                if (i + 1 < KeyCodes.Length)
                {
                    Thread.Sleep(interKeyMs);
                    if (i == 0)
                    {
                        AddTimeline(Now(), "after_first_key_fg", IsOwnProcessForeground() ? "own" : "other");
                        AddTimeline(Now(), "after_first_key_focus",
                            (currentTarget != null && IsTargetFocused(currentTarget)) ? "target" : "not_target");
                    }
                }
            }
            AddTimeline(Now(), "after_all_keys_fg", IsOwnProcessForeground() ? "own" : "other");
            AddTimeline(Now(), "after_all_keys_focus",
                (currentTarget != null && IsTargetFocused(currentTarget)) ? "target" : "not_target");
        }

        static void SendWinSpace()
        {
            uint winScan = Native.MapVirtualKey(0x5B, 0);
            uint spaceScan = Native.MapVirtualKey(0x20, 0);
            Native.keybd_event(0x5B, (byte)winScan, Native.KEYEVENTF_EXTENDEDKEY, UIntPtr.Zero);
            Thread.Sleep(12);
            Native.keybd_event(0x20, (byte)spaceScan, 0, UIntPtr.Zero);
            Thread.Sleep(12);
            Native.keybd_event(0x20, (byte)spaceScan, Native.KEYEVENTF_KEYUP, UIntPtr.Zero);
            Thread.Sleep(12);
            Native.keybd_event(0x5B, (byte)winScan, Native.KEYEVENTF_EXTENDEDKEY | Native.KEYEVENTF_KEYUP, UIntPtr.Zero);
        }

        static void ToggleCaps()
        {
            Native.keybd_event(0x14, 0, 0, UIntPtr.Zero);
            Thread.Sleep(15);
            Native.keybd_event(0x14, 0, Native.KEYEVENTF_KEYUP, UIntPtr.Zero);
        }

        static bool ForceForeground(IntPtr hwnd)
        {
            if (form != null && form.InvokeRequired)
                return UiGet<bool>(delegate { return ForceForegroundImpl(hwnd); });
            return ForceForegroundImpl(hwnd);
        }

        static bool ForceForegroundImpl(IntPtr hwnd)
        {
            if (hwnd == IntPtr.Zero) return false;
            if (Native.GetForegroundWindow() == hwnd) return true;
            if (Native.IsIconic(hwnd)) Native.ShowWindow(hwnd, Native.SW_RESTORE);
            IntPtr foreground = Native.GetForegroundWindow();
            uint foregroundPid = 0;
            uint foregroundThread = foreground != IntPtr.Zero ? Native.GetWindowThreadProcessId(foreground, out foregroundPid) : 0;
            uint selfThread = Native.GetCurrentThreadId();
            bool attached = foregroundThread != 0 && foregroundThread != selfThread &&
                Native.AttachThreadInput(selfThread, foregroundThread, true);
            Native.ShowWindow(hwnd, Native.SW_SHOW);
            Native.BringWindowToTop(hwnd);
            Native.SetForegroundWindow(hwnd);
            if (attached) Native.AttachThreadInput(selfThread, foregroundThread, false);
            if (Native.GetForegroundWindow() != hwnd)
                Native.SwitchToThisWindow(hwnd, true);

            return Native.GetForegroundWindow() == hwnd;
        }

        static void StartNotepad()
        {
            if (Process.GetProcessesByName("notepad").Length > 0)
                throw new Exception("Notepad already running; abort cross-app to avoid touching user window");
            Process.Start("notepad.exe");
            IntPtr h = IntPtr.Zero;
            DateTime deadline = DateTime.Now.AddSeconds(8);
            while (DateTime.Now < deadline)
            {
                foreach (Process p in Process.GetProcessesByName("notepad"))
                {
                    if (p.MainWindowHandle != IntPtr.Zero) { h = p.MainWindowHandle; break; }
                }
                if (h != IntPtr.Zero) break;
                Thread.Sleep(200);
            }
            if (h == IntPtr.Zero) throw new Exception("Notepad window not found");
            notepadHwnd = h;
            Native.MoveWindow(h, 760, 140, 900, 700, true);
        }

        static string QueryActiveProfile()
        {
            return QueryActiveProfileFor(PimeClsid);
        }

        static string ProfileStatus()
        {
            return "pime=" + QueryActiveProfileFor(PimeClsid) + "|ms=" + QueryActiveProfileFor(MsPinyinClsid);
        }

        static bool StatusIsSuixie(string status)
        {
            if (status == null) return false;
            int ms = status.IndexOf("|ms=");
            string pime = ms >= 0 ? status.Substring(0, ms) : status;
            return pime.Contains("hr=0x00000000") &&
                   pime.Contains("guid=d0591405-9035-47e7-a03a-33935185f9de");
        }

        static void CalibrateWinSpace()
        {
            string start = UiGet<string>(delegate { return ProfileStatus(); });
            LogRaw("{\"event\":\"winspace_calibration_start\",\"status\":" + Q(start) + "}");
            if (!StatusIsSuixie(start))
                throw new Exception("winspace calibration starts outside Suixie: " + start);
            for (int i = 1; i <= 6; i++)
            {
                SendWinSpace();
                Thread.Sleep(300);
                string st = UiGet<string>(delegate { return ProfileStatus(); });
                LogRaw("{\"event\":\"winspace_calibration\",\"press\":" + i + ",\"status\":" + Q(st) + "}");
                if (StatusIsSuixie(st))
                {
                    winspaceCycleLength = i;
                    return;
                }
            }
            throw new Exception("Win+Space cycle did not return to Suixie");
        }

        static string QueryActiveProfileFor(Guid clsid)
        {
            try
            {
                ITfInputProcessorProfiles profiles = (ITfInputProcessorProfiles)new TFInputProcessorProfiles();
                Guid c = clsid;
                ushort lang;
                Guid active;
                int hr = profiles.GetActiveLanguageProfile(ref c, out lang, out active);
                return string.Format("hr=0x{0:X8};lang=0x{1:X4};guid={2};suixie={3}", hr, lang, active, active == SuixieProfile);
            }
            catch (Exception ex)
            {
                return "query_failed:" + ex.Message;
            }
        }

        static int ActivateProfile(Guid clsid, ushort langid, Guid profile)
        {
            ITfInputProcessorProfiles profiles = (ITfInputProcessorProfiles)new TFInputProcessorProfiles();
            Guid c = clsid;
            Guid p = profile;
            return profiles.ActivateLanguageProfile(ref c, langid, ref p);
        }

        static void Cleanup()
        {
            try
            {
                // Close only the Notepad launched for this test (we required none before).
                if ((scenario == "cross-app" || scenario == "cross-ime") && notepadHwnd != IntPtr.Zero)
                {
                    Native.PostMessage(notepadHwnd, Native.WM_CLOSE, IntPtr.Zero, IntPtr.Zero);
                    Thread.Sleep(500);
                    foreach (Process p in Process.GetProcessesByName("notepad"))
                    {
                        try { if (!p.HasExited) p.Kill(); } catch { }
                    }
                }
                if (capsChanged) ToggleCaps();
                if (originalForeground != IntPtr.Zero) ForceForeground(originalForeground);
                Native.SetCursorPos(originalCursor.X, originalCursor.Y);
            }
            catch { }
        }

        static void LogHeader()
        {
            string line = "{\"event\":\"start\",\"scenario\":" + Q(scenario) + ",\"delay_ms\":" + delayMs +
                ",\"trials\":" + trials + ",\"pid\":" + Process.GetCurrentProcess().Id +
                ",\"profile_before\":" + Q(UiGet<string>(delegate { return QueryActiveProfile(); })) +
                ",\"profile_sink_status\":" + Q(profileSinkStatus) + "}";
            LogRaw(line);
        }

        static void LogRaw(string line)
        {
            try { File.AppendAllText(outcomeFile, line + "\n", Utf8NoBom); } catch { }
        }

        static string Q(string s)
        {
            if (s == null) return "null";
            return "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\r", "\\r").Replace("\n", "\\n") + "\"";
        }

        static string Num(long a, long b, bool valid)
        {
            if (!valid) return "null";
            return ((b - a) * 1000.0 / Stopwatch.Frequency).ToString("0.###",
                System.Globalization.CultureInfo.InvariantCulture);
        }

        class ProbeTextBox : TextBox
        {
            protected override void WndProc(ref Message m)
            {
                OnProbeWindowMessage(m.Msg, m.WParam, m.LParam);
                base.WndProc(ref m);
            }
        }
    }
}
