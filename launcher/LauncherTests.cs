// Tests of the launcher's MFG Unlocker logic (scripts\test-launcher.ps1 builds them with Launcher.cs into a
// console program and runs them; not part of the release). Settings go to a temporary FOXHOUND_HOME.
using System;
using System.Collections.Generic;
using System.IO;

namespace Foxhound
{
    static class LauncherTests
    {
        static int failed, passed;

        static void Check(bool ok, string what)
        {
            if (ok) passed++;
            else { failed++; Console.WriteLine("FAILED: " + what); }
        }

        // victory.exe's answer on the development PC after the probe (RTX 3060 Ti, up to 6x).
        const string Rtx3060Ti = "{\"version\":2,\"card\":{\"name\":\"NVIDIA GeForce RTX 3060 Ti\",\"pci\":\"10DE:2486\",\"rtx_series\":30},\"eligible\":true,\"reason\":null,\"installed\":\"verified\",\"mod_version\":\"1.7.2\",\"hags\":true,\"fingerprint\":{\"id\":\"C385C398D5E70D98\"},\"probe\":\"ok\",\"probe_reason\":null,\"most\":6,\"multipliers\":[{\"x\":2,\"state\":\"available\"},{\"x\":3,\"state\":\"available\"},{\"x\":4,\"state\":\"available\"},{\"x\":5,\"state\":\"available\"},{\"x\":6,\"state\":\"available\"}]}";

        static string Answer(int series, bool eligible, string reason, string installed, string probe, int most, string multipliers)
        {
            return "Streamline lines before it\n{\"version\":2,\"card\":{\"name\":\"Card\",\"pci\":\"10DE:0000\",\"rtx_series\":" + (series > 0 ? series.ToString() : "null") + "},\"eligible\":" + (eligible ? "true" : "false") +
                ",\"reason\":" + (reason == null ? "null" : "\"" + reason + "\"") + ",\"installed\":\"" + installed + "\",\"mod_version\":\"1.7.2\",\"hags\":true,\"fingerprint\":null,\"probe\":\"" + probe +
                "\",\"probe_reason\":" + (probe == "failed" ? "\"Streamline is not ready\"" : "null") + ",\"most\":" + most + ",\"multipliers\":[" + multipliers + "]}\n";
        }

        static Card NewCard(string name) { Card c = new Card(); c.Name = name; c.Gb = 8; return c; }

        static Dictionary<string, string> Env(Store s, Card card, string framegen)
        {
            s.Set("framegen", framegen);
            return Settings.Environment_(s, card);
        }

        static string Get(Dictionary<string, string> env, string key)
        {
            string v;
            return env.TryGetValue(key, out v) ? v : null;
        }

        static int Main()
        {
            string home = Path.Combine(Path.GetTempPath(), "foxhound-launcher-tests-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(home);
            Environment.SetEnvironmentVariable("FOXHOUND_HOME", home);
            try { Run(home); }
            finally { try { Directory.Delete(home, true); } catch (Exception) { } }
            Console.WriteLine(passed + " passed, " + failed + " failed");
            return failed == 0 ? 0 : 1;
        }

        static void Run(string home)
        {
            Check(Store.Dir == home, "FOXHOUND_HOME is the launcher's folder");
            Card rtx30 = NewCard("NVIDIA GeForce RTX 3060 Ti"), rtx40 = NewCard("NVIDIA GeForce RTX 4070 SUPER"), rtx50 = NewCard("NVIDIA GeForce RTX 5070"), amd = NewCard("AMD Radeon RX 7800 XT");

            // ---- victory.exe's answer ----
            Mfg.Parse(Rtx3060Ti);
            Check(Mfg.Known && Mfg.Series == 30 && Mfg.Eligible && Mfg.Installed == "verified" && Mfg.Probe == "ok" && Mfg.Most == 6, "the 3060 Ti's answer is read");
            Check(Mfg.Multipliers.Count == 5 && Mfg.Multipliers[0].X == 2 && Mfg.Multipliers[4].X == 6, "2x to 6x offered");
            Check(Mfg.CardText == "NVIDIA GeForce RTX 3060 Ti [10DE:2486], RTX 30 series", "card text: " + Mfg.CardText);
            Check(Mfg.Shown, "the row is shown for an RTX 30");
            Mfg.Parse(null);
            Check(!Mfg.Known && !Mfg.Shown && Mfg.Multipliers.Count == 0, "no answer: nothing known, no row");
            Mfg.Parse("garbage\n{\"version\":1}\n");
            Check(!Mfg.Known, "another version of the answer is not taken");
            Mfg.Parse(Answer(40, false, "the card [10DE:2786] is an RTX 40: NVIDIA's own DLSS Frame Generation runs on it", "not_installed", "needed", 2, ""));
            Check(Mfg.Known && Mfg.Series == 40 && !Mfg.Eligible && !Mfg.Shown && Mfg.Multipliers.Count == 0, "RTX 40: no row, nothing offered");
            Mfg.Parse(Answer(30, true, null, "verified", "failed", 2, "{\"x\":2,\"state\":\"available\"}"));
            Check(Mfg.Probe == "failed" && Mfg.ProbeReason == "Streamline is not ready" && Mfg.Multipliers.Count == 1, "a failed check: 2x, and why");
            Mfg.Parse(Answer(30, true, null, "verified", "ok", 6, "{\"x\":2,\"state\":\"confirmed\",\"observed\":2.00},{\"x\":3,\"state\":\"available\"},{\"x\":6,\"state\":\"not_as_requested\",\"observed\":4.10}"));
            Check(Mfg.Find(2).State == "confirmed" && Math.Abs(Mfg.Find(2).Observed - 2.0) < 1e-9, "2x confirmed");
            Check(Mfg.Find(6).State == "not_as_requested" && Math.Abs(Mfg.Find(6).Observed - 4.1) < 1e-9, "6x not as requested, 4.10 seen");

            // ---- the labels: the mod's, experimental, never "supported" ----
            Mfg.On = true;
            foreach (Mfg.Mult m in Mfg.Multipliers)
            {
                string name = Mfg.Name(m);
                Check(name.Contains("MFG Unlocker (mod, experimental") && !name.ToLowerInvariant().Contains("support"), "label: " + name);
            }
            Check(Mfg.Name(Mfg.Find(2)).Contains("recommended") && Mfg.Name(Mfg.Find(2)).EndsWith("confirmed in game"), "2x: recommended, confirmed");
            Check(Mfg.Name(Mfg.Find(3)).EndsWith("- available") && !Mfg.Name(Mfg.Find(3)).Contains("recommended"), "3x: available");
            Check(Mfg.Name(Mfg.Find(6)).EndsWith("not as requested: 4.10x seen"), "6x: not as requested");
            Check(Mfg.About.Contains("not an NVIDIA feature of this card") && Mfg.About.Contains("not made or supported by NVIDIA"), "the about text says whose it is");

            // ---- the Frame Generation list ----
            Mfg.Parse(Rtx3060Ti);
            Mfg.On = false;
            Check(string.Join(",", Settings.FramegenChoices(rtx30, true)) == "0,1,fsr,lossless", "mod off: the list as before");
            Mfg.On = true;
            Check(string.Join(",", Settings.FramegenChoices(rtx30, true)) == "0,1,mfg2,mfg3,mfg4,mfg5,mfg6,fsr,lossless", "mod on: 2x to 6x with it");
            Check(Settings.FramegenChoices(rtx30, true).Length == Settings.FramegenChoices(rtx30, false).Length, "as many names as choices");
            Mfg.Parse(Answer(50, false, "RTX 50", "not_installed", "needed", 2, ""));
            Mfg.On = true;
            Check(string.Join(",", Settings.FramegenChoices(rtx50, true)) == "0,1,3,4,fsr,lossless", "RTX 50: native 3x/4x as before, no mod");

            // ---- the switches given to the game ----
            Store s = new Store();
            string sl = Path.Combine(home, "streamline");
            Directory.CreateDirectory(sl);
            File.WriteAllText(Path.Combine(sl, "sl.interposer.dll"), "");
            s.Set("streamline_dir", sl);
            s.Set("dlss", "balanced");

            Mfg.Parse(Rtx3060Ti);
            Mfg.On = true;
            Dictionary<string, string> env = Env(s, rtx30, "mfg3");
            Check(Get(env, "VICTORY_FRAMEGEN") == "1" && Get(env, "VICTORY_MFG_UNLOCKER") == "1" && Get(env, "VICTORY_FRAMEGEN_FRAMES") == "3", "mfg3: frame generation, the mod, 3 frames");
            env = Env(s, rtx30, "mfg2");
            Check(Get(env, "VICTORY_FRAMEGEN_FRAMES") == "2" && Get(env, "VICTORY_MFG_UNLOCKER") == "1", "mfg2");
            env = Env(s, rtx30, "1");
            Check(Get(env, "VICTORY_FRAMEGEN") == "1" && Get(env, "VICTORY_MFG_UNLOCKER") == null && Get(env, "VICTORY_FRAMEGEN_FRAMES") == null, "On (RTX 40 or later) on a 3060 Ti: as before, no mod");
            env = Env(s, rtx30, "fsr");
            Check(Get(env, "VICTORY_FSR_FRAMEGEN") == "1" && Get(env, "VICTORY_MFG_UNLOCKER") == null && Get(env, "VICTORY_FRAMEGEN") == null, "FSR 3: no mod");
            env = Env(s, rtx30, "0");
            Check(Get(env, "VICTORY_FRAMEGEN") == null && Get(env, "VICTORY_MFG_UNLOCKER") == null, "off: nothing");
            // The mod turned off afterwards: no mod, no frame generation (and Play refuses the start, below).
            Mfg.On = false;
            env = Env(s, rtx30, "mfg3");
            Check(Get(env, "VICTORY_FRAMEGEN") == null && Get(env, "VICTORY_MFG_UNLOCKER") == null && Get(env, "VICTORY_FRAMEGEN_FRAMES") == null, "mod off: an MFG choice gives nothing");
            Check(Mfg.WhyNot("mfg3", s, rtx30) == "MFG Unlocker is turned off", "and says why: " + Mfg.WhyNot("mfg3", s, rtx30));
            // Only 2x until a check succeeds: 4x is refused, not made 2x.
            Mfg.Parse(Answer(30, true, null, "verified", "needed", 2, "{\"x\":2,\"state\":\"available\"}"));
            Mfg.On = true;
            env = Env(s, rtx30, "mfg4");
            Check(Get(env, "VICTORY_FRAMEGEN") == null && Get(env, "VICTORY_FRAMEGEN_FRAMES") == null, "4x not offered: nothing (no silent 2x)");
            Check(Mfg.WhyNot("mfg4", s, rtx30).StartsWith("4x is not available on this setup (up to 2x, until a capability check succeeds"), "why: " + Mfg.WhyNot("mfg4", s, rtx30));
            Check(Mfg.WhyNot("mfg2", s, rtx30) == "", "2x is fine");
            // DLSS off: refused.
            s.Set("dlss", "off");
            Check(Mfg.WhyNot("mfg2", s, rtx30).StartsWith("DLSS is off"), "DLSS off: refused");
            env = Env(s, rtx30, "mfg2");
            Check(Get(env, "VICTORY_MFG_UNLOCKER") == null, "DLSS off: no mod");
            s.Set("dlss", "balanced");
            // Not installed, or not the pinned file.
            Mfg.Parse(Answer(30, true, null, "unverified", "ok", 6, "{\"x\":2,\"state\":\"available\"}"));
            Mfg.On = true;
            Check(Mfg.WhyNot("mfg2", s, rtx30).StartsWith("MFG Unlocker is not installed"), "unverified file: refused");
            Check(Get(Env(s, rtx30, "mfg2"), "VICTORY_MFG_UNLOCKER") == null, "unverified file: no mod");
            // Other cards: never the mod, whatever the store says.
            foreach (Card other in new Card[] { rtx40, rtx50, amd })
            {
                Mfg.Parse(Answer(other == amd ? 0 : other == rtx40 ? 40 : 50, false, "not an RTX 20 or 30", "verified", "needed", 2, ""));
                Mfg.On = true;
                env = Env(s, other, "mfg2");
                Check(Get(env, "VICTORY_MFG_UNLOCKER") == null && Get(env, "VICTORY_FRAMEGEN_FRAMES") == null, other.Name + ": never the mod");
                Check(Mfg.WhyNot("mfg2", s, other) == "not an RTX 20 or 30", other.Name + ": why");
            }
            // RTX 50 native 3x as before.
            Mfg.Parse(Answer(50, false, "RTX 50", "not_installed", "needed", 2, ""));
            env = Env(s, rtx50, "3");
            Check(Get(env, "VICTORY_FRAMEGEN") == "1" && Get(env, "VICTORY_FRAMEGEN_FRAMES") == "3" && Get(env, "VICTORY_MFG_UNLOCKER") == null, "RTX 50 3x: native, as before");
            Check(Array.IndexOf(Settings.NotOfShaders, "VICTORY_MFG_UNLOCKER") >= 0, "the mod's switch does not change the shaders' stamp");
            Check(Mfg.WhyNot("1", s, rtx30) == "" && Mfg.WhyNot("fsr", s, rtx30) == "", "other choices are not the mod's business");
        }
    }
}
