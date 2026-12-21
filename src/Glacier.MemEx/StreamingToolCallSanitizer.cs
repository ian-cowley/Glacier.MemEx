namespace Glacier.MemEx;

using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

/// <summary>
/// Streaming Qwen4/Qwen3 <c>&lt;tool_call&gt;</c> XML filter/parser, <c>&lt;think&gt;</c> reasoning
/// stripper, and RFC 8259 UTF-16 surrogate-pair JSON sanitizer matching
/// <c>Glacier.Engine/src/strix_server.cpp</c>.
/// </summary>
public static partial class StreamingToolCallSanitizer
{
    public const string OpenToolCallTag = "<tool_call>";
    public const string CloseToolCallTag = "</tool_call>";

    [GeneratedRegex(@"<think>[\s\S]*?</think>", RegexOptions.IgnoreCase)]
    private static partial Regex ThinkBlockRegex();

    /// <summary>
    /// Strips <c>&lt;think&gt;...&lt;/think&gt;</c> blocks as well as leading unclosed
    /// <c>...&lt;/think&gt;</c> reasoning prefixes (when the chat template injects <c>&lt;think&gt;</c>
    /// in the generation prompt).
    /// </summary>
    public static string StripThinkBlocks(string text)
    {
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        string cleaned = ThinkBlockRegex().Replace(text, " ");
        int closeThink = cleaned.IndexOf("</think>", StringComparison.OrdinalIgnoreCase);
        int toolIdx = cleaned.IndexOf(OpenToolCallTag, StringComparison.Ordinal);
        if (closeThink >= 0 && (toolIdx < 0 || closeThink < toolIdx))
            cleaned = cleaned[(closeThink + 8)..];

        return cleaned.Trim();
    }

    /// <summary>
    /// Strips reasoning blocks and any <c>&lt;tool_call&gt;...&lt;/tool_call&gt;</c> XML payload from prose.
    /// </summary>
    public static string StripReasoningAndToolCallXml(string text)
    {
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        return StripToolCallBlocks(StripThinkBlocks(text));
    }

    /// <summary>
    /// Extracts tool names and bounded parameter summaries from Qwen4 native XML
    /// (<c>&lt;tool_call&gt;&lt;function=NAME&gt;&lt;parameter=K&gt;V&lt;/parameter&gt;&lt;/function&gt;&lt;/tool_call&gt;</c>)
    /// or Qwen3 JSON fallback (<c>&lt;tool_call&gt;{"name":...,"arguments":...}&lt;/tool_call&gt;</c>).
    /// </summary>
    public static void ExtractXmlToolCalls(
        string text,
        ICollection<string> toolNames,
        StringBuilder? argsSummary = null,
        int maxArgsChars = 1024)
    {
        ArgumentNullException.ThrowIfNull(toolNames);
        if (string.IsNullOrEmpty(text))
            return;

        int pos = 0;
        while (pos < text.Length)
        {
            int t0 = text.IndexOf(OpenToolCallTag, pos, StringComparison.Ordinal);
            if (t0 < 0)
                break;

            int contentStart = t0 + OpenToolCallTag.Length;
            int t1 = text.IndexOf(CloseToolCallTag, contentStart, StringComparison.Ordinal);
            int nextPos;
            if (t1 < 0)
            {
                int fnEnd = text.IndexOf("</function>", contentStart, StringComparison.Ordinal);
                if (fnEnd < 0)
                    break;
                t1 = fnEnd + 11;
                nextPos = t1;
            }
            else
            {
                nextPos = t1 + CloseToolCallTag.Length;
            }

            ReadOnlySpan<char> inner = text.AsSpan(contentStart, t1 - contentStart);
            bool parsedXml = false;
            int fpos = 0;
            while (fpos < inner.Length)
            {
                int f0 = inner[fpos..].IndexOf("<function=", StringComparison.Ordinal);
                if (f0 < 0) break;
                f0 += fpos;
                int fgt = inner[(f0 + 10)..].IndexOf('>');
                if (fgt < 0) break;
                fgt += f0 + 10;

                string fnName = inner.Slice(f0 + 10, fgt - (f0 + 10)).Trim().ToString();
                int fendRel = inner[(fgt + 1)..].IndexOf("</function>", StringComparison.Ordinal);
                ReadOnlySpan<char> fnBody = fendRel >= 0
                    ? inner.Slice(fgt + 1, fendRel)
                    : inner[(fgt + 1)..];
                fpos = fendRel >= 0 ? (fgt + 1 + fendRel + 11) : inner.Length;

                if (!string.IsNullOrWhiteSpace(fnName))
                {
                    AddUniqueIgnoreCase(toolNames, fnName);
                    parsedXml = true;

                    if (argsSummary != null && argsSummary.Length < maxArgsChars)
                        AppendXmlParamsSummary(fnBody, argsSummary, maxArgsChars);
                }
            }

            if (!parsedXml)
            {
                string trimmed = inner.Trim().ToString();
                if (trimmed.StartsWith('{'))
                {
                    try
                    {
                        using var doc = JsonDocument.Parse(SanitizeLoneSurrogates(trimmed));
                        if (doc.RootElement.ValueKind == JsonValueKind.Object)
                        {
                            if (doc.RootElement.TryGetProperty("name", out var nProp) && nProp.ValueKind == JsonValueKind.String)
                            {
                                string? fnName = nProp.GetString();
                                if (!string.IsNullOrWhiteSpace(fnName))
                                    AddUniqueIgnoreCase(toolNames, fnName);
                            }

                            if (argsSummary != null && argsSummary.Length < maxArgsChars &&
                                doc.RootElement.TryGetProperty("arguments", out var aProp))
                            {
                                string rawArgs = aProp.ValueKind == JsonValueKind.String
                                    ? (aProp.GetString() ?? string.Empty)
                                    : aProp.GetRawText();
                                AppendBounded(argsSummary, rawArgs, maxArgsChars);
                            }
                        }
                    }
                    catch (JsonException)
                    {
                    }
                }
            }

            pos = nextPos;
        }
    }

    public static string StripToolCallBlocks(string text)
    {
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        int first = text.IndexOf(OpenToolCallTag, StringComparison.Ordinal);
        if (first < 0)
            return text.Trim();

        var sb = new StringBuilder(text.Length);
        int pos = 0;
        while (pos < text.Length)
        {
            int t0 = text.IndexOf(OpenToolCallTag, pos, StringComparison.Ordinal);
            if (t0 < 0)
            {
                sb.Append(text, pos, text.Length - pos);
                break;
            }
            if (t0 > pos)
                sb.Append(text, pos, t0 - pos);

            int contentStart = t0 + OpenToolCallTag.Length;
            int t1 = text.IndexOf(CloseToolCallTag, contentStart, StringComparison.Ordinal);
            if (t1 < 0)
            {
                int fnEnd = text.IndexOf("</function>", contentStart, StringComparison.Ordinal);
                if (fnEnd < 0)
                    break;
                pos = fnEnd + 11;
            }
            else
            {
                pos = t1 + CloseToolCallTag.Length;
            }
        }

        return sb.ToString().Trim();
    }

    /// <summary>
    /// Returns the length of the longest suffix of <paramref name="buffer"/> that is a proper prefix of <paramref name="tag"/>.
    /// Matches <c>partial_tag_suffix_len</c> in <c>Glacier.Engine/src/strix_server.cpp</c>.
    /// </summary>
    public static int PartialTagSuffixLen(string buffer, string tag)
    {
        ArgumentNullException.ThrowIfNull(buffer);
        ArgumentNullException.ThrowIfNull(tag);
        if (tag.Length <= 1 || buffer.Length == 0)
            return 0;

        int maxK = Math.Min(buffer.Length, tag.Length - 1);
        for (int k = maxK; k >= 1; k--)
        {
            if (MemoryExtensions.SequenceEqual(buffer.AsSpan(buffer.Length - k, k), tag.AsSpan(0, k)))
                return k;
        }
        return 0;
    }

    /// <summary>
    /// Replaces unpaired JSON <c>\uD800..\uDFFF</c> escapes with <c>\uFFFD</c> while preserving
    /// valid RFC 8259 UTF-16 surrogate pairs (<c>\uD800..\uDBFF\uDC00..\uDFFF</c>).
    /// </summary>
    public static string SanitizeLoneSurrogates(string json)
    {
        if (string.IsNullOrEmpty(json) || !json.Contains("\\u", StringComparison.OrdinalIgnoreCase))
            return json;

        StringBuilder? sb = null;
        int i = 0;
        while (i < json.Length)
        {
            if (json[i] == '\\' && i + 1 < json.Length)
            {
                char esc = json[i + 1];
                if ((esc == 'u' || esc == 'U') && i + 5 < json.Length && TryParseHex4(json.AsSpan(i + 2, 4), out ushort u1))
                {
                    if (u1 is >= 0xD800 and <= 0xDBFF)
                    {
                        if (i + 11 < json.Length && json[i + 6] == '\\' && (json[i + 7] == 'u' || json[i + 7] == 'U') &&
                            TryParseHex4(json.AsSpan(i + 8, 4), out ushort u2) &&
                            u2 is >= 0xDC00 and <= 0xDFFF)
                        {
                            sb?.Append(json, i, 12);
                            i += 12;
                            continue;
                        }

                        sb ??= new StringBuilder(json.Length).Append(json, 0, i);
                        sb.Append("\\ufffd");
                        i += 6;
                        continue;
                    }

                    if (u1 is >= 0xDC00 and <= 0xDFFF)
                    {
                        sb ??= new StringBuilder(json.Length).Append(json, 0, i);
                        sb.Append("\\ufffd");
                        i += 6;
                        continue;
                    }
                }

                sb?.Append(json, i, 2);
                i += 2;
                continue;
            }

            sb?.Append(json[i]);
            i++;
        }

        return sb?.ToString() ?? json;
    }

    private static bool TryParseHex4(ReadOnlySpan<char> hex, out ushort value)
    {
        value = 0;
        for (int i = 0; i < 4; i++)
        {
            char c = hex[i];
            int digit = c switch
            {
                >= '0' and <= '9' => c - '0',
                >= 'a' and <= 'f' => c - 'a' + 10,
                >= 'A' and <= 'F' => c - 'A' + 10,
                _ => -1
            };
            if (digit < 0) return false;
            value = (ushort)((value << 4) | digit);
        }
        return true;
    }

    private static void AppendXmlParamsSummary(ReadOnlySpan<char> fnBody, StringBuilder dst, int maxArgsChars)
    {
        int pcur = 0;
        while (pcur < fnBody.Length && dst.Length < maxArgsChars)
        {
            int p0 = fnBody[pcur..].IndexOf("<parameter=", StringComparison.Ordinal);
            if (p0 < 0) break;
            p0 += pcur;
            int pgt = fnBody[(p0 + 11)..].IndexOf('>');
            if (pgt < 0) break;
            pgt += p0 + 11;

            string pname = fnBody.Slice(p0 + 11, pgt - (p0 + 11)).Trim().ToString();
            int pendRel = fnBody[(pgt + 1)..].IndexOf("</parameter>", StringComparison.Ordinal);
            if (pendRel < 0) break;
            ReadOnlySpan<char> pval = fnBody.Slice(pgt + 1, pendRel).Trim();
            pcur = pgt + 1 + pendRel + 12;

            AppendBounded(dst, $"{pname}={pval.ToString()}", maxArgsChars);
        }
    }

    private static void AppendBounded(StringBuilder dst, string piece, int maxChars)
    {
        if (string.IsNullOrWhiteSpace(piece) || dst.Length >= maxChars)
            return;
        if (dst.Length > 0)
            dst.Append(' ');
        int take = Math.Min(piece.Length, maxChars - dst.Length);
        if (take > 0)
            dst.Append(piece, 0, take);
    }

    private static void AddUniqueIgnoreCase(ICollection<string> list, string item)
    {
        foreach (string existing in list)
        {
            if (string.Equals(existing, item, StringComparison.OrdinalIgnoreCase))
                return;
        }
        list.Add(item);
    }
}
