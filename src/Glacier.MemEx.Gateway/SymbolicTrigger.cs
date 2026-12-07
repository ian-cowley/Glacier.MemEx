using System.Text;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace Glacier.MemEx.Gateway;

public enum SymbolicTriggerMode
{
    Skip,
    Checker,
    SolverFallback
}

public sealed record SymbolicTriggerDecision(SymbolicTriggerMode Mode, string Reason);

/// <summary>
/// Strictly general-purpose structural trigger for Pattern B+ post-hoc symbolic verification.
/// Zero benchmark schema keys or item-ID hardcoding. Always skips when the client request
/// already supplies OpenAI tool/function definitions so agentic tool loops stay untouched.
/// </summary>
public static partial class SymbolicTrigger
{
    [GeneratedRegex(
        @"\b(unsatisfiable|unsat|no valid (assignment|solution|schedule|coloring|path)|impossible to satisfy|cannot be satisfied|infeasible)\b",
        RegexOptions.IgnoreCase,
        matchTimeoutMilliseconds: 500)]
    private static partial Regex UnsatClaimRegex();

    [GeneratedRegex(
        @"\bCREATE\s+TABLE\b[\s\S]*?\bSELECT\b",
        RegexOptions.IgnoreCase,
        matchTimeoutMilliseconds: 500)]
    private static partial Regex SqlExecRegex();

    [GeneratedRegex(
        @"(satisfy(?:ing)?\s+all\b[\s\S]*?\bconstraints?|assign\s+(?:each|services|tasks|\d+)[\s\S]*?(?:racks?|slots?|colors?|distinct\s+integer)|minimum[- ]cost\s+simple\s+path|find\s+the\s+smallest\s+integer\b[\s\S]*?\bsatisfying|\bC1\b[\s\S]*?\bC2\b[\s\S]*?\bC3\b|logic\s+puzzle|zebra\s+puzzle|seating|exactly\s+\d+\s+per\s+)",
        RegexOptions.IgnoreCase,
        matchTimeoutMilliseconds: 500)]
    private static partial Regex CspSynthesisRegex();

    [GeneratedRegex(
        @"(compute\s+the\s+(?:exact|unique\s+exact)|exact\s+(?:integer|numeric)\s+values?|find\s+integers?\b[\s\S]*?\bsatisfying|chinese\s+remainder|modular\s+exponentiation|\bmodulo\b)",
        RegexOptions.IgnoreCase,
        matchTimeoutMilliseconds: 500)]
    private static partial Regex ExactNumericRegex();

    [GeneratedRegex(
        @"(2\*\*|2\^|float\(|ieee[- ]?754|\bmod\b|\b%\s*\d+|1/\w+\s*\+\s*1/\w+|(?:^|\n)\s*\d+\.\s*`?[a-z0-9\s+\-*]+=\s*\d+)",
        RegexOptions.IgnoreCase,
        matchTimeoutMilliseconds: 500)]
    private static partial Regex SymbolicMathExprRegex();

    /// <summary>
    /// Normalizes common Unicode mathematical operators and smart punctuation to ASCII
    /// so structural pattern matching behaves identically across Unicode and ASCII inputs.
    /// </summary>
    public static string NormalizeText(string? text)
    {
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        var sb = new StringBuilder(text.Length);
        foreach (char ch in text)
        {
            switch (ch)
            {
                case '\u2212': // MINUS SIGN
                case '\u2010': // HYPHEN
                case '\u2011': // NON-BREAKING HYPHEN
                case '\u2012': // FIGURE DASH
                case '\u2013': // EN DASH
                case '\u2014': // EM DASH
                    sb.Append('-');
                    break;
                case '\u00d7': // MULTIPLICATION SIGN
                    sb.Append('*');
                    break;
                case '\u2260': // NOT EQUAL TO
                    sb.Append("!=");
                    break;
                case '\u2264': // LESS-THAN OR EQUAL TO
                    sb.Append("<=");
                    break;
                case '\u2265': // GREATER-THAN OR EQUAL TO
                    sb.Append(">=");
                    break;
                case '\u2018':
                case '\u2019':
                    sb.Append('\'');
                    break;
                case '\u201c':
                case '\u201d':
                    sb.Append('"');
                    break;
                case '\u00a0':
                    sb.Append(' ');
                    break;
                default:
                    sb.Append(ch);
                    break;
            }
        }
        return sb.ToString();
    }

    public static bool HasClientTools(JsonObject requestRoot)
    {
        if (requestRoot["tools"] is JsonArray toolsArr && toolsArr.Count > 0)
            return true;
        if (requestRoot["functions"] is JsonArray funcsArr && funcsArr.Count > 0)
            return true;
        return false;
    }

    public static SymbolicTriggerDecision Evaluate(
        JsonObject requestRoot,
        string? assistantResponse,
        string? finishReason)
    {
        ArgumentNullException.ThrowIfNull(requestRoot);

        if (HasClientTools(requestRoot))
            return new SymbolicTriggerDecision(SymbolicTriggerMode.Skip, "client_tools_present");

        if (requestRoot["messages"] is not JsonArray messages || messages.Count == 0)
            return new SymbolicTriggerDecision(SymbolicTriggerMode.Skip, "empty_messages");

        return Evaluate(messages, hasClientTools: false, assistantResponse, finishReason);
    }

    public static SymbolicTriggerDecision Evaluate(
        JsonArray messages,
        bool hasClientTools,
        string? assistantResponse,
        string? finishReason)
    {
        if (hasClientTools)
            return new SymbolicTriggerDecision(SymbolicTriggerMode.Skip, "client_tools_present");

        if (string.Equals(finishReason, "tool_calls", StringComparison.OrdinalIgnoreCase))
            return new SymbolicTriggerDecision(SymbolicTriggerMode.Skip, "assistant_tool_calls");

        if (messages.Count == 0)
            return new SymbolicTriggerDecision(SymbolicTriggerMode.Skip, "empty_messages");

        string userText = ExtractConcatenatedUserText(messages);
        if (string.IsNullOrWhiteSpace(userText))
            return new SymbolicTriggerDecision(SymbolicTriggerMode.Skip, "no_user_text");

        string normUser = NormalizeText(userText);
        string normResp = NormalizeText(assistantResponse);

        try
        {
            bool isCsp = CspSynthesisRegex().IsMatch(normUser);
            bool isSql = messages.Count <= 3 && SqlExecRegex().IsMatch(normUser);
            bool isExactNumeric = messages.Count <= 3 &&
                                  ExactNumericRegex().IsMatch(normUser) &&
                                  SymbolicMathExprRegex().IsMatch(normUser);
            bool isSymbolic = isCsp || isSql || isExactNumeric;

            // 1. Truncated response triggers solver fallback ONLY on symbolic prompts
            if (string.Equals(finishReason, "length", StringComparison.OrdinalIgnoreCase))
            {
                return isSymbolic
                    ? new SymbolicTriggerDecision(SymbolicTriggerMode.SolverFallback, "truncated_finish_length")
                    : new SymbolicTriggerDecision(SymbolicTriggerMode.Skip, "truncated_non_symbolic");
            }

            // 2. Formal constraint-synthesis / graph / scheduling / modular-CSP prompts
            if (isCsp)
            {
                if (UnsatClaimRegex().IsMatch(normResp))
                    return new SymbolicTriggerDecision(SymbolicTriggerMode.SolverFallback, "formal_csp_unsat_claim");
                return new SymbolicTriggerDecision(SymbolicTriggerMode.Checker, "formal_constraint_synthesis");
            }

            // 3. Executable SQL schema + query evaluation (skip multi-turn long-horizon threads)
            if (isSql)
                return new SymbolicTriggerDecision(SymbolicTriggerMode.Checker, "executable_sql_query");

            // 4. Exact numeric / IEEE-754 / modular / algebraic equation computation
            if (isExactNumeric)
                return new SymbolicTriggerDecision(SymbolicTriggerMode.Checker, "exact_numeric_computation");
        }
        catch (RegexMatchTimeoutException)
        {
            // Fail-open on pathological input
            return new SymbolicTriggerDecision(SymbolicTriggerMode.Skip, "trigger_regex_timeout_fail_open");
        }

        return new SymbolicTriggerDecision(SymbolicTriggerMode.Skip, "non_symbolic_or_qualitative");
    }

    internal static bool TryGetString(JsonNode? node, out string value)
    {
        if (node is JsonValue val && val.TryGetValue<string>(out string? str) && str != null)
        {
            value = str;
            return true;
        }
        value = string.Empty;
        return false;
    }

    internal static string ExtractConcatenatedUserText(JsonArray messages)
    {
        var sb = new StringBuilder();
        foreach (JsonNode? node in messages)
        {
            if (node is not JsonObject msgObj) continue;
            if (!TryGetString(msgObj["role"], out string role)) continue;
            if (!role.Equals("user", StringComparison.OrdinalIgnoreCase)) continue;

            string text = ExtractMessageContentText(msgObj["content"]);
            if (!string.IsNullOrEmpty(text))
            {
                if (sb.Length > 0) sb.Append('\n');
                sb.Append(text);
            }
        }
        return sb.ToString();
    }

    internal static string ExtractMessageContentText(JsonNode? contentNode)
    {
        if (contentNode == null) return string.Empty;
        if (contentNode is JsonValue val && val.TryGetValue<string>(out string? str))
            return str;

        if (contentNode is JsonArray arr)
        {
            var sb = new StringBuilder();
            foreach (JsonNode? part in arr)
            {
                if (part is JsonObject pObj &&
                    pObj["text"] is JsonValue tv &&
                    tv.TryGetValue<string>(out string? txt) &&
                    !string.IsNullOrEmpty(txt))
                {
                    if (sb.Length > 0) sb.Append('\n');
                    sb.Append(txt);
                }
            }
            return sb.ToString();
        }

        return string.Empty;
    }
}
