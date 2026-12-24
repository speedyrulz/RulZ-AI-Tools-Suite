using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;

namespace RulZImageGrid
{
    /// <summary>
    /// The texts that programs store in a PNG (tEXt, zTXt and iTXt chunks), read without loading the picture. The file can
    /// come from anywhere, so every size in it is checked before it is believed, and a damaged one gives less, never an error.
    /// </summary>
    static class PngText
    {
        /// <summary>The most bytes one text can take in the file, the most it can unpack to, and the most of both for one file.</summary>
        internal const int MaxChunk = 8 << 20, MaxText = 8 << 20, MaxTotal = 24 << 20;
        const int MaxChunks = 1000000; // a file of empty chunks would take minutes
        const int LongestKeyword = 79; // the PNG standard's

        static readonly byte[] Signature = { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A };

        /// <summary>The texts with one of the <paramref name="wanted"/> names; empty when the file can't be read or isn't a PNG.</summary>
        public static Dictionary<string, string> Read(string path, params string[] wanted)
        {
            try
            {
                using (var file = Disk.OpenShared(path)) return Read(file, wanted);
            }
            catch (Exception) { return new Dictionary<string, string>(); } // gone, locked, or a drive that failed halfway
        }

        internal static Dictionary<string, string> Read(Stream s, params string[] wanted)
        {
            var found = new Dictionary<string, string>();
            var head = new byte[8];
            if (!Fill(s, head, 8) || !head.SequenceEqual(Signature)) return found;
            long at = 8, size = s.Length;
            int left = MaxTotal;
            // To the end of the file, not to the picture data: some programs add their text after it.
            for (int n = 0; n < MaxChunks && at + 8 <= size; n++)
            {
                s.Position = at;
                if (!Fill(s, head, 8)) break;
                long length = (long)head[0] << 24 | (long)head[1] << 16 | (long)head[2] << 8 | head[3];
                string type = Encoding.ASCII.GetString(head, 4, 4);
                if (type == "IEND" || length > size - at - 8) break; // cut off: half a text is not that text
                at += 12 + length; // the checksum after the data isn't looked at: editors that get it wrong still wrote the text
                if ((type != "tEXt" && type != "zTXt" && type != "iTXt") || length > MaxChunk) continue;

                // The name first, so a big text that nobody asked for (ComfyUI's "workflow") isn't read at all.
                var data = new byte[(int)Math.Min(length, LongestKeyword + 1)];
                if (!Fill(s, data, data.Length)) break;
                int end = Array.IndexOf(data, (byte)0);
                if (end <= 0) continue;
                string name = Latin1.GetString(data, 0, end);
                if (!wanted.Contains(name)) continue;
                if ((left -= (int)length) < 0) break;
                var all = new byte[(int)length];
                Array.Copy(data, all, data.Length);
                if (!Fill(s, all, all.Length, data.Length)) break;

                string text = Decode(type, all, end + 1, ref left);
                // Two different texts of one name: nothing says which is right, so neither is used.
                if (found.TryGetValue(name, out string other) && other != text) text = null;
                found[name] = text;
            }
            foreach (var name in found.Where(f => f.Value == null).Select(f => f.Key).ToList()) found.Remove(name);
            return found;
        }

        static string Decode(string type, byte[] data, int at, ref int left)
        {
            int count = data.Length - at;
            if (type == "tEXt") return Text(data, at, count);
            bool packed = true;
            if (type == "zTXt")
            {
                if (count < 1 || data[at] != 0) return null; // 0 is the only way of packing there is
                at++;
            }
            else
            {
                // iTXt: packed or not, how, the language, the name in that language, the text.
                if (count < 2 || data[at] > 1 || (data[at] == 1 && data[at + 1] != 0)) return null;
                packed = data[at] == 1;
                at += 2;
                for (int skip = 0; skip < 2; skip++)
                {
                    at = Array.IndexOf(data, (byte)0, at) + 1;
                    if (at == 0) return null;
                }
            }
            if (!packed) return Text(data, at, data.Length - at);
            var plain = Unpack(data, at, data.Length - at, Math.Min(MaxText, left));
            if (plain == null) return null;
            left -= plain.Length;
            return Text(plain, 0, plain.Length);
        }

        /// <summary>Unpacks zlib data; null when it is damaged, cut off, or more than <paramref name="most"/> bytes: a few KB can unpack to GBs.</summary>
        static byte[] Unpack(byte[] data, int at, int count, int most)
        {
            // Two bytes of header (deflate, without a dictionary) and four of checksum around the data itself.
            if (count < 6 || (data[at] & 15) != 8 || (data[at] << 8 | data[at + 1]) % 31 != 0 || (data[at + 1] & 32) != 0) return null;
            var plain = new MemoryStream();
            uint a = 1, b = 0;
            try
            {
                using (var unpack = new DeflateStream(new MemoryStream(data, at + 2, count - 6), CompressionMode.Decompress))
                {
                    var part = new byte[16384];
                    int n;
                    while ((n = unpack.Read(part, 0, part.Length)) > 0)
                    {
                        if (plain.Length + n > most) return null;
                        plain.Write(part, 0, n);
                        for (int i = 0; i < n; i++)
                        {
                            a = (a + part[i]) % 65521;
                            b = (b + a) % 65521;
                        }
                    }
                }
            }
            catch (Exception ex) when (ex is InvalidDataException || ex is IOException) { return null; }
            // DeflateStream says nothing about data that stops too early; the checksum does.
            int sum = at + count - 4;
            return (uint)(data[sum] << 24 | data[sum + 1] << 16 | data[sum + 2] << 8 | data[sum + 3]) == (b << 16 | a) ? plain.ToArray() : null;
        }

        static readonly Encoding Latin1 = Encoding.GetEncoding(28591), Utf8 = new UTF8Encoding(false, true);

        /// <summary>UTF-8, which programs write in every kind of chunk, or else Latin-1, which the standard asks for in two of them.</summary>
        static string Text(byte[] data, int at, int count)
        {
            try { return Utf8.GetString(data, at, count); }
            catch (ArgumentException) { return Latin1.GetString(data, at, count); }
        }

        static bool Fill(Stream s, byte[] into, int upTo, int from = 0)
        {
            int n;
            while (from < upTo && (n = s.Read(into, from, upTo - from)) > 0) from += n;
            return from == upTo;
        }
    }
}
