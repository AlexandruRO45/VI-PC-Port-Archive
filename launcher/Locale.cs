using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace Foxhound
{
    static class Locale
    {
        sealed class Pack
        {
            public string tag { get; set; }
            public string name { get; set; }
            public string[] aliases { get; set; }
            public Dictionary<string, string> messages { get; set; }
        }

        const string Auto = "auto";
        static readonly Dictionary<string, Pack> packs = new Dictionary<string, Pack>(StringComparer.OrdinalIgnoreCase);
        static readonly Dictionary<string, Pack> aliases = new Dictionary<string, Pack>(StringComparer.OrdinalIgnoreCase);
        static readonly Pack english;
        static Pack current;
        public static readonly string[] Choices;
        public static string Tag { get { return current.tag; } }

        static Locale()
        {
            Assembly assembly = typeof(Locale).Assembly;
            JavaScriptSerializer serializer = new JavaScriptSerializer();
            foreach (string resource in assembly.GetManifestResourceNames())
            {
                if (!resource.StartsWith("Locales.", StringComparison.Ordinal) || !resource.EndsWith(".json", StringComparison.Ordinal)) continue;
                using (StreamReader reader = new StreamReader(assembly.GetManifestResourceStream(resource), Encoding.UTF8))
                {
                    Pack pack = serializer.Deserialize<Pack>(reader.ReadToEnd());
                    packs.Add(pack.tag, pack);
                    if (pack.aliases != null)
                        foreach (string alias in pack.aliases) aliases.Add(alias, pack);
                }
            }
            english = packs["en"];
            current = english;
            Choices = new string[packs.Count + 1];
            Choices[0] = Auto;
            packs.Keys.CopyTo(Choices, 1);
            Array.Sort(Choices, 1, packs.Count, StringComparer.OrdinalIgnoreCase);
        }

        static Pack Resolve(string tag)
        {
            tag = tag.Trim().Replace('_', '-');
            while (tag.Length > 0)
            {
                Pack pack;
                if (packs.TryGetValue(tag, out pack) || aliases.TryGetValue(tag, out pack)) return pack;
                int dash = tag.LastIndexOf('-');
                if (dash < 0) break;
                tag = tag.Substring(0, dash);
            }
            return english;
        }

        public static string Choice(string saved)
        {
            saved = saved.Trim();
            return saved.Length == 0 || saved.Equals(Auto, StringComparison.OrdinalIgnoreCase)
                || saved.Equals("system", StringComparison.OrdinalIgnoreCase) ? Auto : Resolve(saved).tag;
        }

        public static void Select(string saved)
        {
            string choice = Choice(saved);
            current = Resolve(choice == Auto ? CultureInfo.CurrentUICulture.Name : choice);
        }

        public static string ChoiceName(string choice)
        {
            return choice == Auto ? Text("gui.language.auto") : packs[choice].name;
        }

        public static string Text(string key, params object[] args)
        {
            string message;
            if (current.messages.TryGetValue(key, out message))
            {
                try { return args.Length == 0 ? message : string.Format(message, args); }
                catch (FormatException) { }
            }
            if (!english.messages.TryGetValue(key, out message)) return key;
            return args.Length == 0 ? message : string.Format(message, args);
        }

        public static void Bind(Control control, string key)
        {
            if (key.Length == 0) return;
            control.Tag = key;
            control.Text = Text(key);
        }

        public static void Refresh(Control control)
        {
            string key = control.Tag as string;
            if (key != null) control.Text = Text(key);
            foreach (Control child in control.Controls) Refresh(child);
        }
    }
}
