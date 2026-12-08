using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using Glacier.Rag.Embeddings;

namespace Glacier.MemEx.Gateway;

public sealed class ArchivedTurnRecord
{
    [JsonPropertyName("turn")]
    public int TurnNumber { get; set; }

    [JsonPropertyName("epoch")]
    public int Epoch { get; set; } = 1;

    [JsonPropertyName("root_session_id")]
    public string RootSessionId { get; set; } = "";

    [JsonPropertyName("epoch_session_id")]
    public string EpochSessionId { get; set; } = "";

    [JsonPropertyName("timestamp_utc")]
    public string TimestampUtc { get; set; } = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture);

    [JsonPropertyName("role")]
    public string Role { get; set; } = "";

    [JsonPropertyName("tool_name")]
    public string? ToolName { get; set; }

    [JsonPropertyName("tool_call_id")]
    public string? ToolCallId { get; set; }

    [JsonPropertyName("content")]
    public string Content { get; set; } = "";

    [JsonPropertyName("content_hash")]
    public string ContentHash { get; set; } = "";

    [JsonPropertyName("file_paths")]
    public List<string> FilePaths { get; set; } = [];

    [JsonPropertyName("tool_names")]
    public List<string> ToolNames { get; set; } = [];

    [JsonPropertyName("is_error")]
    public bool IsError { get; set; }

    [JsonPropertyName("tool_call_names")]
    public Dictionary<string, string>? ToolCallNames { get; set; }
}

/// <summary>
/// Out-of-band, lossless per-session JSONL archive with hybrid BM25 + path/symbol + FastHash vector retrieval.
/// Never mutates active request prompts; all pull outputs are strictly capped to &lt;= 4,000 characters.
/// </summary>
public sealed partial class SessionArchiveStore
{
    public const int MaxMessageChars = 65_536; // 64 KB cap per archived message
    public const int MaxOutputChars = 4_000;   // Hard cap on all pull-retrieval responses

    private static readonly JsonSerializerOptions JsonLineOpts = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private sealed class SessionBucket
    {
        public required string RootId12 { get; init; }
        public required string FilePath { get; init; }
        public List<ArchivedTurnRecord> Turns { get; } = [];
        public List<float[]> Embeddings { get; } = [];
        public List<Dictionary<string, int>> TermFreqs { get; } = [];
        public List<int> DocLengths { get; } = [];
        public Dictionary<string, int> DocFreqs { get; } = new(StringComparer.OrdinalIgnoreCase);
        public HashSet<string> DedupKeys { get; } = new(StringComparer.Ordinal);
        public Dictionary<string, string> ToolCallIdToName { get; } = new(StringComparer.Ordinal);
        public string? LastAssistantSig { get; set; }
        public int MaxEpoch { get; set; } = 1;
        public DateTimeOffset LastUpdatedUtc { get; set; } = DateTimeOffset.UtcNow;
    }

    private readonly string _sessionsDir;
    private readonly string _sessionsDirPrefix;
    private readonly MemExStore? _memExStore;
    private readonly FastHashEmbeddingModel _embedder = new(384);
    private readonly object _sync = new();
    private readonly Dictionary<string, SessionBucket> _sessions = new(StringComparer.OrdinalIgnoreCase);
    private long _turnsArchivedTotal;

    public string SessionsDirectory => _sessionsDir;

    public int SessionsArchived
    {
        get
        {
            lock (_sync)
            {
                return _sessions.Count;
            }
        }
    }

    public long TurnsArchived => Volatile.Read(ref _turnsArchivedTotal);

    public SessionArchiveStore(string storePath, MemExStore? memExStore = null)
    {
        string fullStore = Path.GetFullPath(storePath);
        string baseDir = Path.GetDirectoryName(fullStore) ?? ".";
        _sessionsDir = Path.GetFullPath(Path.Combine(baseDir, "sessions"));
        _sessionsDirPrefix = _sessionsDir.EndsWith(Path.DirectorySeparatorChar)
            ? _sessionsDir
            : _sessionsDir + Path.DirectorySeparatorChar;
        _memExStore = memExStore;

        LoadExistingSessions();
    }

    /// <summary>
    /// Strictly validates a session ID: 6-64 ASCII alphanumeric, underscore, or hyphen characters only.
    /// Rejects all path separators, dots, traversal sequences, and whitespace.
    /// </summary>
    public static bool TryValidateSessionId(string? raw, out string normalized)
    {
        normalized = string.Empty;
        if (string.IsNullOrWhiteSpace(raw))
        {
            return false;
        }

        string trimmed = raw.Trim();
        if (trimmed.Length < 6 || trimmed.Length > 64)
        {
            return false;
        }

        for (int i = 0; i < trimmed.Length; i++)
        {
            char c = trimmed[i];
            bool ok = (c >= '0' && c <= '9') ||
                      (c >= 'a' && c <= 'z') ||
                      (c >= 'A' && c <= 'Z') ||
                      c == '_' || c == '-';
            if (!ok)
            {
                return false;
            }
        }

        normalized = trimmed.ToLowerInvariant();
        return true;
    }

    public static string NormalizeRootId12(string sessionKey)
    {
        if (!TryValidateSessionId(sessionKey, out string norm))
        {
            // Fallback: deterministically hash any non-conforming key so filenames are always safe 12-char hex
            norm = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(sessionKey ?? string.Empty)));
        }

        return norm.Length >= 12 ? norm[..12] : norm;
    }

    /// <summary>
    /// Out-of-band delta-deduped archiving of newly appended request messages and the streamed assistant response.
    /// Does not modify <paramref name="requestMessages"/>.
    /// </summary>
    public int ArchiveExchange(
        string rootSessionKey,
        string epochSessionKey,
        int epoch,
        JsonArray? requestMessages,
        string assistantText,
        IReadOnlyList<string>? assistantToolNames,
        string? assistantToolArgs)
    {
        string rootId12 = NormalizeRootId12(rootSessionKey);
        string epochId12 = NormalizeRootId12(epochSessionKey);
        int safeEpoch = Math.Max(1, epoch);
        int appended = 0;

        lock (_sync)
        {
            SessionBucket bucket = GetOrCreateBucketLocked(rootId12);
            if (safeEpoch > bucket.MaxEpoch)
            {
                bucket.MaxEpoch = safeEpoch;
            }

            if (requestMessages != null)
            {
                foreach (JsonNode? node in requestMessages)
                {
                    if (node is not JsonObject msgObj) continue;
                    string role = (msgObj["role"]?.GetValue<string>() ?? string.Empty).Trim().ToLowerInvariant();
                    if (string.IsNullOrEmpty(role) || role == "system" || role == "developer")
                    {
                        continue;
                    }

                    string rawText = SessionMemoryCache.ExtractContentText(msgObj["content"]);
                    string? toolName = msgObj["name"]?.GetValue<string>();
                    string? toolCallId = msgObj["tool_call_id"]?.GetValue<string>();
                    var msgToolNames = new List<string>();
                    Dictionary<string, string>? msgToolCallNames = null;

                    if (role == "tool")
                    {
                        string? trimmedCallId = string.IsNullOrWhiteSpace(toolCallId) ? null : toolCallId.Trim();
                        if (!string.IsNullOrWhiteSpace(toolName))
                        {
                            string trimmedName = toolName.Trim();
                            toolName = trimmedName;
                            if (trimmedCallId != null)
                            {
                                bucket.ToolCallIdToName[trimmedCallId] = trimmedName;
                            }
                        }
                        else if (trimmedCallId != null &&
                                 bucket.ToolCallIdToName.TryGetValue(trimmedCallId, out string? mappedToolName) &&
                                 !string.IsNullOrWhiteSpace(mappedToolName))
                        {
                            toolName = mappedToolName;
                        }
                    }

                    if (!string.IsNullOrWhiteSpace(toolName))
                    {
                        msgToolNames.Add(toolName.Trim());
                    }

                    var contentSb = new StringBuilder();
                    if (!string.IsNullOrWhiteSpace(rawText))
                    {
                        contentSb.Append(rawText);
                    }

                    if (role == "assistant" && msgObj["tool_calls"] is JsonArray toolCalls && toolCalls.Count > 0)
                    {
                        foreach (JsonNode? tc in toolCalls)
                        {
                            string? tcId = tc?["id"]?.GetValue<string>();
                            string? fn = tc?["function"]?["name"]?.GetValue<string>();
                            string? fnArgs = tc?["function"]?["arguments"]?.GetValue<string>();
                            if (!string.IsNullOrWhiteSpace(fn))
                            {
                                string trimmedFn = fn.Trim();
                                if (!string.IsNullOrWhiteSpace(tcId))
                                {
                                    string trimmedId = tcId.Trim();
                                    bucket.ToolCallIdToName[trimmedId] = trimmedFn;
                                    msgToolCallNames ??= new Dictionary<string, string>(StringComparer.Ordinal);
                                    msgToolCallNames[trimmedId] = trimmedFn;
                                }
                                if (!msgToolNames.Contains(trimmedFn, StringComparer.OrdinalIgnoreCase))
                                {
                                    msgToolNames.Add(trimmedFn);
                                }
                                if (contentSb.Length > 0) contentSb.Append('\n');
                                contentSb.Append("[tool_call] ").Append(trimmedFn);
                                if (!string.IsNullOrWhiteSpace(fnArgs))
                                {
                                    contentSb.Append('(').Append(fnArgs).Append(')');
                                }
                            }
                        }
                    }

                    string combined = contentSb.ToString().Trim();
                    if (combined.Length == 0)
                    {
                        continue;
                    }

                    string bounded = BoundMessageContent(combined, MaxMessageChars);
                    string contentHash = ComputeHash16(bounded);
                    string dedupKey = BuildDedupKey(safeEpoch, role, toolCallId, contentHash);

                    if (!bucket.DedupKeys.Add(dedupKey))
                    {
                        continue;
                    }

                    // Avoid duplicating the immediately preceding streamed assistant response when echoed back by the client
                    if (role == "assistant")
                    {
                        string echoSig = BuildAssistantSignature(safeEpoch, rawText, msgToolNames);
                        if (string.Equals(echoSig, bucket.LastAssistantSig, StringComparison.Ordinal))
                        {
                            continue;
                        }
                    }

                    string storedRole = role == "user" && SessionMemoryCache.ContainsCompactionMarker(bounded)
                        ? "compaction"
                        : role;

                    var record = CreateRecord(
                        bucket: bucket,
                        rootId12: rootId12,
                        epochId12: epochId12,
                        epoch: safeEpoch,
                        role: storedRole,
                        toolName: toolName,
                        toolCallId: toolCallId,
                        content: bounded,
                        contentHash: contentHash,
                        extraTools: msgToolNames,
                        toolCallNames: msgToolCallNames);

                    AppendRecordLocked(bucket, record, persist: true);
                    appended++;
                }
            }

            // Archive the newly generated assistant turn (prose + tool calls)
            var respSb = new StringBuilder();
            if (!string.IsNullOrWhiteSpace(assistantText))
            {
                respSb.Append(assistantText.Trim());
            }

            var respTools = new List<string>();
            if (assistantToolNames != null)
            {
                foreach (string t in assistantToolNames)
                {
                    if (!string.IsNullOrWhiteSpace(t) && !respTools.Contains(t, StringComparer.OrdinalIgnoreCase))
                    {
                        respTools.Add(t.Trim());
                    }
                }
            }

            if (respTools.Count > 0 || !string.IsNullOrWhiteSpace(assistantToolArgs))
            {
                if (respSb.Length > 0) respSb.Append('\n');
                respSb.Append("[tool_calls] ").Append(string.Join(", ", respTools));
                if (!string.IsNullOrWhiteSpace(assistantToolArgs))
                {
                    respSb.Append(" | args: ").Append(assistantToolArgs.Trim());
                }
            }

            string respCombined = respSb.ToString().Trim();
            if (respCombined.Length > 0)
            {
                string boundedResp = BoundMessageContent(respCombined, MaxMessageChars);
                string respHash = ComputeHash16(boundedResp);
                string respDedup = BuildDedupKey(safeEpoch, "assistant", null, respHash);
                if (bucket.DedupKeys.Add(respDedup))
                {
                    var respRecord = CreateRecord(
                        bucket: bucket,
                        rootId12: rootId12,
                        epochId12: epochId12,
                        epoch: safeEpoch,
                        role: "assistant",
                        toolName: respTools.Count == 1 ? respTools[0] : null,
                        toolCallId: null,
                        content: boundedResp,
                        contentHash: respHash,
                        extraTools: respTools);

                    AppendRecordLocked(bucket, respRecord, persist: true);
                    bucket.LastAssistantSig = BuildAssistantSignature(safeEpoch, assistantText, respTools);
                    appended++;
                }
            }
        }

        return appended;
    }

    public string SearchHistory(string query, string? sessionId = null, int topK = 5, string? toolFilter = null)
    {
        if (string.IsNullOrWhiteSpace(query))
        {
            throw new ArgumentException("Query must be non-empty.", nameof(query));
        }

        int clampedTopK = Math.Clamp(topK, 1, 15);
        string cleanQuery = query.Trim();
        List<string> queryTerms = Tokenize(cleanQuery);
        if (queryTerms.Count == 0)
        {
            queryTerms = [cleanQuery.ToLowerInvariant()];
        }

        float[] queryVec = new float[_embedder.Dimensions];
        _embedder.GenerateEmbedding(cleanQuery.AsSpan(), queryVec);

        SessionBucket? bucket;
        List<(ArchivedTurnRecord Record, double Score)> scored = [];

        lock (_sync)
        {
            bucket = ResolveBucketLocked(sessionId);
            if (bucket != null && bucket.Turns.Count > 0)
            {
                int totalDocs = bucket.Turns.Count;
                double avgDocLen = 0.0;
                for (int i = 0; i < totalDocs; i++) avgDocLen += bucket.DocLengths[i];
                avgDocLen = Math.Max(1.0, avgDocLen / totalDocs);

                const double k1 = 1.5;
                const double b = 0.75;
                double maxBm25 = 0.0;
                var rawHits = new List<(int Index, double Bm25, double Boost, double Cosine)>(totalDocs);

                for (int i = 0; i < totalDocs; i++)
                {
                    ArchivedTurnRecord rec = bucket.Turns[i];
                    if (!string.IsNullOrWhiteSpace(toolFilter) && !MatchesToolFilter(rec, toolFilter))
                    {
                        continue;
                    }

                    // 1. BM25 score
                    double bm25 = 0.0;
                    Dictionary<string, int> tfMap = bucket.TermFreqs[i];
                    int docLen = bucket.DocLengths[i];
                    foreach (string term in queryTerms)
                    {
                        if (!tfMap.TryGetValue(term, out int tf) || tf <= 0) continue;
                        int df = bucket.DocFreqs.TryGetValue(term, out int dfVal) ? dfVal : 1;
                        double idf = Math.Log(1.0 + (totalDocs - df + 0.5) / (df + 0.5));
                        double denom = tf + k1 * (1.0 - b + b * (docLen / avgDocLen));
                        bm25 += idf * ((tf * (k1 + 1.0)) / Math.Max(0.0001, denom));
                    }

                    // 2. Exact path / symbol / phrase boost
                    double boost = ComputeExactPathSymbolBoost(rec, cleanQuery, queryTerms);

                    // 3. FastHash vector cosine similarity
                    double cos = Math.Max(0.0, ComputeCosine(queryVec, bucket.Embeddings[i]));

                    if (bm25 > 0.0 || boost > 0.0 || cos >= 0.15)
                    {
                        if (bm25 > maxBm25) maxBm25 = bm25;
                        rawHits.Add((i, bm25, boost, cos));
                    }
                }

                double bm25Norm = maxBm25 > 0.0 ? maxBm25 : 1.0;
                foreach (var hit in rawHits)
                {
                    double score = (0.50 * (hit.Bm25 / bm25Norm))
                        + (0.30 * Math.Min(1.5, hit.Boost))
                        + (0.20 * hit.Cosine);
                    scored.Add((bucket.Turns[hit.Index], score));
                }

                scored.Sort((a, bPair) =>
                {
                    int cmp = bPair.Score.CompareTo(a.Score);
                    return cmp != 0 ? cmp : bPair.Record.TurnNumber.CompareTo(a.Record.TurnNumber);
                });
            }
        }

        var sb = new StringBuilder(1024);
        if (bucket == null)
        {
            if (!string.IsNullOrWhiteSpace(sessionId))
            {
                return $"No archived session found matching '{sessionId.Trim()}'.";
            }
            sb.AppendLine("No archived sessions recorded yet.");
        }
        else
        {
            sb.AppendLine($"Session {bucket.RootId12} (epochs={bucket.MaxEpoch}, turns={bucket.Turns.Count}) — top matches for \"{cleanQuery}\":");
            int take = Math.Min(clampedTopK, scored.Count);
            if (take == 0)
            {
                sb.AppendLine("(No matching turns in this session archive.)");
            }
            else
            {
                for (int i = 0; i < take; i++)
                {
                    ArchivedTurnRecord r = scored[i].Record;
                    string toolPart = !string.IsNullOrWhiteSpace(r.ToolName)
                        ? $"/{r.ToolName}"
                        : (r.ToolNames.Count > 0 ? "/" + string.Join(",", r.ToolNames.Take(2)) : string.Empty);
                    string filesPart = r.FilePaths.Count > 0
                        ? $" | files: {string.Join(", ", r.FilePaths.Take(3))}"
                        : string.Empty;
                    string errTag = r.IsError ? " [ERR]" : string.Empty;
                    string snippet = ExtractBestSnippet(r.Content, queryTerms, maxSnippetChars: 480);

                    sb.AppendLine($"- [Turn #{r.TurnNumber} | Ep {r.Epoch} | {r.Role}{toolPart}{errTag}{filesPart}]");
                    sb.AppendLine($"  {snippet}");
                }
            }
        }

        // Optional dream memory supplement (cross-session distilled engineering rules)
        if (_memExStore != null && sb.Length < MaxOutputChars - 350)
        {
            IReadOnlyList<StoredMemoryRecord> dreams = _memExStore.GetExistingDreams();
            var matchingDreams = new List<(StoredMemoryRecord Dream, int Hits)>();
            foreach (StoredMemoryRecord d in dreams)
            {
                int hits = 0;
                foreach (string term in queryTerms)
                {
                    if (term.Length >= 3 && d.Content.Contains(term, StringComparison.OrdinalIgnoreCase))
                    {
                        hits++;
                    }
                }
                if (hits > 0)
                {
                    matchingDreams.Add((d, hits));
                }
            }

            if (matchingDreams.Count > 0)
            {
                matchingDreams.Sort((a, bPair) => bPair.Hits.CompareTo(a.Hits));
                sb.AppendLine("Related MemEx Dreams:");
                foreach (var (dream, _) in matchingDreams.Take(2))
                {
                    string preview = dream.Content.Length > 240 ? dream.Content[..240] + "..." : dream.Content;
                    sb.AppendLine($"- [Dream {dream.Id[..Math.Min(8, dream.Id.Length)]}] {preview}");
                }
            }
        }

        return EnforceMaxChars(sb.ToString().TrimEnd(), MaxOutputChars);
    }

    public string GetTurn(int turnNumber, string? sessionId = null, int maxChars = MaxOutputChars)
    {
        if (turnNumber <= 0)
        {
            throw new ArgumentException("turn_number must be >= 1.", nameof(turnNumber));
        }

        int effectiveMax = Math.Clamp(maxChars, 100, MaxOutputChars);

        lock (_sync)
        {
            SessionBucket? bucket = ResolveBucketLocked(sessionId);
            if (bucket == null)
            {
                return string.IsNullOrWhiteSpace(sessionId)
                    ? "No archived sessions recorded yet."
                    : $"No archived session found matching '{sessionId.Trim()}'.";
            }

            ArchivedTurnRecord? match = null;
            for (int i = 0; i < bucket.Turns.Count; i++)
            {
                if (bucket.Turns[i].TurnNumber == turnNumber)
                {
                    match = bucket.Turns[i];
                    break;
                }
            }

            if (match == null)
            {
                return $"Turn #{turnNumber} not found in session {bucket.RootId12} (available turns: 1..{bucket.Turns.Count}).";
            }

            var headerSb = new StringBuilder(256);
            headerSb.Append($"Session {bucket.RootId12} | Turn #{match.TurnNumber} | Epoch {match.Epoch} | Role: {match.Role}");
            if (!string.IsNullOrWhiteSpace(match.ToolName))
            {
                headerSb.Append($" | Tool: {match.ToolName}");
            }
            else if (match.ToolNames.Count > 0)
            {
                headerSb.Append($" | Tools: {string.Join(", ", match.ToolNames.Take(4))}");
            }
            if (match.IsError)
            {
                headerSb.Append(" | ERROR");
            }
            headerSb.AppendLine($" | UTC: {match.TimestampUtc}");
            if (match.FilePaths.Count > 0)
            {
                headerSb.AppendLine($"Files: {string.Join(", ", match.FilePaths.Take(8))}");
            }
            headerSb.AppendLine("---");

            string header = headerSb.ToString();
            int bodyBudget = Math.Max(40, effectiveMax - header.Length);
            string body = BoundMessageContent(match.Content, bodyBudget);
            return EnforceMaxChars(header + body, effectiveMax);
        }
    }

    public string GetSessionSummary(string? sessionId = null)
    {
        lock (_sync)
        {
            SessionBucket? bucket = ResolveBucketLocked(sessionId);
            if (bucket == null)
            {
                return string.IsNullOrWhiteSpace(sessionId)
                    ? "No archived sessions recorded yet."
                    : $"No archived session found matching '{sessionId.Trim()}'.";
            }

            var toolCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            var fileCounts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
            var errorTurns = new List<ArchivedTurnRecord>();
            var userTurns = new List<ArchivedTurnRecord>();
            int compactionCount = 0;

            foreach (ArchivedTurnRecord t in bucket.Turns)
            {
                if (t.Role == "compaction") compactionCount++;
                if (t.Role == "user") userTurns.Add(t);
                if (t.IsError) errorTurns.Add(t);

                foreach (string tool in t.ToolNames)
                {
                    toolCounts[tool] = toolCounts.TryGetValue(tool, out int c) ? c + 1 : 1;
                }
                foreach (string path in t.FilePaths)
                {
                    fileCounts[path] = fileCounts.TryGetValue(path, out int c) ? c + 1 : 1;
                }
            }

            var sb = new StringBuilder(1024);
            string firstUtc = bucket.Turns.Count > 0 ? bucket.Turns[0].TimestampUtc : bucket.LastUpdatedUtc.ToString("O", CultureInfo.InvariantCulture);
            sb.AppendLine($"Session Summary: {bucket.RootId12}");
            sb.AppendLine($"Turns: {bucket.Turns.Count} | Epochs: {bucket.MaxEpoch} (compactions: {compactionCount}) | Errors: {errorTurns.Count}");
            sb.AppendLine($"Window: {firstUtc} -> {bucket.LastUpdatedUtc:O}");

            if (toolCounts.Count > 0)
            {
                IEnumerable<string> topTools = toolCounts
                    .OrderByDescending(kv => kv.Value)
                    .Take(10)
                    .Select(kv => $"{kv.Key}:{kv.Value}");
                sb.AppendLine($"Tools: {string.Join(", ", topTools)}");
            }

            if (fileCounts.Count > 0)
            {
                IEnumerable<string> topFiles = fileCounts
                    .OrderByDescending(kv => kv.Value)
                    .Take(15)
                    .Select(kv => kv.Key);
                sb.AppendLine($"Files Touched: {string.Join(", ", topFiles)}");
            }

            if (userTurns.Count > 0)
            {
                sb.AppendLine("Key User Requests:");
                // Show first user turn + last 3 user turns without duplicates
                var picked = new List<ArchivedTurnRecord> { userTurns[0] };
                foreach (ArchivedTurnRecord u in userTurns.TakeLast(3))
                {
                    if (u.TurnNumber != userTurns[0].TurnNumber) picked.Add(u);
                }
                foreach (ArchivedTurnRecord u in picked)
                {
                    string preview = CollapseWhitespace(u.Content, 160);
                    sb.AppendLine($"- [Turn #{u.TurnNumber} Ep {u.Epoch}] {preview}");
                }
            }

            if (errorTurns.Count > 0)
            {
                sb.AppendLine("Recent Errors:");
                foreach (ArchivedTurnRecord e in errorTurns.TakeLast(5))
                {
                    string preview = CollapseWhitespace(e.Content, 180);
                    sb.AppendLine($"- [Turn #{e.TurnNumber} Ep {e.Epoch} {e.ToolName ?? e.Role}] {preview}");
                }
            }

            return EnforceMaxChars(sb.ToString().TrimEnd(), MaxOutputChars);
        }
    }

    public string ListSessions(int limit = 10)
    {
        int clamped = Math.Clamp(limit, 1, 25);

        lock (_sync)
        {
            if (_sessions.Count == 0)
            {
                return "No archived sessions recorded yet.";
            }

            List<SessionBucket> ordered = _sessions.Values
                .OrderByDescending(s => s.LastUpdatedUtc)
                .Take(clamped)
                .ToList();

            var sb = new StringBuilder(1024);
            sb.AppendLine($"Archived Sessions ({ordered.Count} of {_sessions.Count}):");
            foreach (SessionBucket s in ordered)
            {
                var topFiles = s.Turns
                    .SelectMany(t => t.FilePaths)
                    .GroupBy(p => p, StringComparer.OrdinalIgnoreCase)
                    .OrderByDescending(g => g.Count())
                    .Take(3)
                    .Select(g => g.Key)
                    .ToList();

                string firstUser = s.Turns.FirstOrDefault(t => t.Role == "user")?.Content ?? string.Empty;
                string goalPreview = CollapseWhitespace(firstUser, 90);
                string filesPart = topFiles.Count > 0 ? $" | files: {string.Join(", ", topFiles)}" : string.Empty;

                sb.AppendLine($"- {s.RootId12} | turns={s.Turns.Count} | epochs={s.MaxEpoch} | last={s.LastUpdatedUtc:yyyy-MM-dd HH:mm:ss}Z{filesPart}");
                if (!string.IsNullOrEmpty(goalPreview))
                {
                    sb.AppendLine($"  goal: {goalPreview}");
                }
            }

            return EnforceMaxChars(sb.ToString().TrimEnd(), MaxOutputChars);
        }
    }

    private SessionBucket? ResolveBucketLocked(string? sessionId)
    {
        if (string.IsNullOrWhiteSpace(sessionId))
        {
            return _sessions.Values
                .OrderByDescending(s => s.LastUpdatedUtc)
                .FirstOrDefault();
        }

        if (!TryValidateSessionId(sessionId, out string normalized))
        {
            throw new ArgumentException(
                "Invalid session_id: must be 6-64 ASCII alphanumeric, underscore, or hyphen characters.",
                nameof(sessionId));
        }

        string key12 = normalized.Length >= 12 ? normalized[..12] : normalized;
        if (_sessions.TryGetValue(key12, out SessionBucket? exact))
        {
            return exact;
        }

        List<SessionBucket> prefixMatches = _sessions.Values
            .Where(s => s.RootId12.StartsWith(normalized, StringComparison.OrdinalIgnoreCase))
            .ToList();

        if (prefixMatches.Count == 1)
        {
            return prefixMatches[0];
        }

        if (prefixMatches.Count > 1)
        {
            throw new ArgumentException($"Ambiguous session_id prefix '{normalized}' ({prefixMatches.Count} matches).", nameof(sessionId));
        }

        return null;
    }

    private SessionBucket GetOrCreateBucketLocked(string rootId12)
    {
        if (_sessions.TryGetValue(rootId12, out SessionBucket? existing))
        {
            return existing;
        }

        Directory.CreateDirectory(_sessionsDir);
        string candidatePath = Path.GetFullPath(Path.Combine(_sessionsDir, $"{rootId12}.jsonl"));
        if (!candidatePath.StartsWith(_sessionsDirPrefix, StringComparison.Ordinal))
        {
            throw new InvalidOperationException("Resolved archive path escaped sessions directory.");
        }

        var bucket = new SessionBucket
        {
            RootId12 = rootId12,
            FilePath = candidatePath,
            LastUpdatedUtc = DateTimeOffset.UtcNow
        };
        _sessions[rootId12] = bucket;
        return bucket;
    }

    private ArchivedTurnRecord CreateRecord(
        SessionBucket bucket,
        string rootId12,
        string epochId12,
        int epoch,
        string role,
        string? toolName,
        string? toolCallId,
        string content,
        string contentHash,
        List<string> extraTools,
        Dictionary<string, string>? toolCallNames = null)
    {
        List<string> filePaths = ExtractFilePaths(content);
        string? normalizedToolName = string.IsNullOrWhiteSpace(toolName) ? null : toolName.Trim();
        bool isError = role == "tool" && LooksLikeError(content, normalizedToolName);

        return new ArchivedTurnRecord
        {
            TurnNumber = bucket.Turns.Count + 1,
            Epoch = epoch,
            RootSessionId = rootId12,
            EpochSessionId = epochId12,
            TimestampUtc = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            Role = role,
            ToolName = normalizedToolName,
            ToolCallId = string.IsNullOrWhiteSpace(toolCallId) ? null : toolCallId.Trim(),
            Content = content,
            ContentHash = contentHash,
            FilePaths = filePaths,
            ToolNames = extraTools.Distinct(StringComparer.OrdinalIgnoreCase).Take(12).ToList(),
            IsError = isError,
            ToolCallNames = toolCallNames is { Count: > 0 } ? toolCallNames : null
        };
    }

    private void AppendRecordLocked(SessionBucket bucket, ArchivedTurnRecord record, bool persist)
    {
        bucket.Turns.Add(record);
        if (record.Epoch > bucket.MaxEpoch)
        {
            bucket.MaxEpoch = record.Epoch;
        }

        if (DateTimeOffset.TryParse(record.TimestampUtc, CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out DateTimeOffset ts))
        {
            if (ts > bucket.LastUpdatedUtc || bucket.Turns.Count == 1)
            {
                bucket.LastUpdatedUtc = ts;
            }
        }
        else
        {
            bucket.LastUpdatedUtc = DateTimeOffset.UtcNow;
        }

        // Index for BM25 + FastHash vector recall
        string indexable = record.Content.Length > 4096 ? record.Content[..4096] : record.Content;
        if (record.FilePaths.Count > 0)
        {
            indexable += " " + string.Join(' ', record.FilePaths);
        }
        if (record.ToolNames.Count > 0)
        {
            indexable += " " + string.Join(' ', record.ToolNames);
        }

        List<string> tokens = Tokenize(indexable);
        var tf = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (string tok in tokens)
        {
            tf[tok] = tf.TryGetValue(tok, out int count) ? count + 1 : 1;
        }
        foreach (string uniqueTok in tf.Keys)
        {
            bucket.DocFreqs[uniqueTok] = bucket.DocFreqs.TryGetValue(uniqueTok, out int df) ? df + 1 : 1;
        }

        float[] vec = new float[_embedder.Dimensions];
        _embedder.GenerateEmbedding(indexable.AsSpan(), vec);

        bucket.TermFreqs.Add(tf);
        bucket.DocLengths.Add(Math.Max(1, tokens.Count));
        bucket.Embeddings.Add(vec);

        Interlocked.Increment(ref _turnsArchivedTotal);

        if (persist)
        {
            Directory.CreateDirectory(_sessionsDir);
            string line = JsonSerializer.Serialize(record, JsonLineOpts) + "\n";
            File.AppendAllText(bucket.FilePath, line, Utf8NoBom);
        }
    }

    private void LoadExistingSessions()
    {
        if (!Directory.Exists(_sessionsDir))
        {
            return;
        }

        IEnumerable<string> files = Directory
            .EnumerateFiles(_sessionsDir, "*.jsonl", SearchOption.TopDirectoryOnly)
            .OrderByDescending(File.GetLastWriteTimeUtc)
            .Take(64);

        lock (_sync)
        {
            foreach (string file in files)
            {
                string stem = Path.GetFileNameWithoutExtension(file);
                if (!TryValidateSessionId(stem, out string normStem))
                {
                    continue;
                }

                string rootId12 = normStem.Length >= 12 ? normStem[..12] : normStem;
                var bucket = new SessionBucket
                {
                    RootId12 = rootId12,
                    FilePath = Path.GetFullPath(file),
                    LastUpdatedUtc = File.GetLastWriteTimeUtc(file)
                };

                try
                {
                    foreach (string line in File.ReadLines(file, Encoding.UTF8))
                    {
                        if (string.IsNullOrWhiteSpace(line)) continue;
                        try
                        {
                            ArchivedTurnRecord? rec = JsonSerializer.Deserialize<ArchivedTurnRecord>(line, JsonLineOpts);
                            if (rec == null || string.IsNullOrEmpty(rec.Content)) continue;
                            rec.FilePaths ??= [];
                            rec.ToolNames ??= [];
                            if (string.IsNullOrEmpty(rec.ContentHash))
                            {
                                rec.ContentHash = ComputeHash16(rec.Content);
                            }

                            string dedupRole = rec.Role == "compaction" ? "user" : rec.Role;
                            bucket.DedupKeys.Add(BuildDedupKey(rec.Epoch, dedupRole, rec.ToolCallId, rec.ContentHash));
                            if (rec.ToolCallNames != null)
                            {
                                foreach (KeyValuePair<string, string> kv in rec.ToolCallNames)
                                {
                                    if (!string.IsNullOrWhiteSpace(kv.Key) && !string.IsNullOrWhiteSpace(kv.Value))
                                    {
                                        bucket.ToolCallIdToName[kv.Key.Trim()] = kv.Value.Trim();
                                    }
                                }
                            }
                            if (!string.IsNullOrWhiteSpace(rec.ToolCallId) && !string.IsNullOrWhiteSpace(rec.ToolName))
                            {
                                bucket.ToolCallIdToName[rec.ToolCallId.Trim()] = rec.ToolName.Trim();
                            }
                            AppendRecordLocked(bucket, rec, persist: false);
                        }
                        catch (JsonException)
                        {
                            // Skip any partial trailing line from an unclean crash
                        }
                    }

                    if (bucket.Turns.Count > 0)
                    {
                        _sessions[rootId12] = bucket;
                    }
                }
                catch (IOException)
                {
                }
            }
        }
    }

    private static bool MatchesToolFilter(ArchivedTurnRecord rec, string toolFilter)
    {
        string filter = toolFilter.Trim();
        if (!string.IsNullOrWhiteSpace(rec.ToolName) &&
            rec.ToolName.Contains(filter, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        foreach (string t in rec.ToolNames)
        {
            if (t.Contains(filter, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private static double ComputeExactPathSymbolBoost(ArchivedTurnRecord rec, string rawQuery, List<string> queryTerms)
    {
        double boost = 0.0;

        if (rawQuery.Length >= 4 && rec.Content.Contains(rawQuery, StringComparison.OrdinalIgnoreCase))
        {
            boost += 0.65;
        }

        foreach (string path in rec.FilePaths)
        {
            if (rawQuery.Contains(path, StringComparison.OrdinalIgnoreCase) ||
                path.Contains(rawQuery, StringComparison.OrdinalIgnoreCase))
            {
                boost += 0.60;
                break;
            }

            foreach (string term in queryTerms)
            {
                if (term.Length >= 4 && path.Contains(term, StringComparison.OrdinalIgnoreCase))
                {
                    boost += 0.30;
                    break;
                }
            }
        }

        foreach (string tool in rec.ToolNames)
        {
            foreach (string term in queryTerms)
            {
                if (string.Equals(tool, term, StringComparison.OrdinalIgnoreCase))
                {
                    boost += 0.25;
                    break;
                }
            }
        }

        return boost;
    }

    private static string ExtractBestSnippet(string content, List<string> queryTerms, int maxSnippetChars)
    {
        string normalized = CollapseWhitespace(content, Math.Max(maxSnippetChars * 4, 2000));
        if (normalized.Length <= maxSnippetChars)
        {
            return normalized;
        }

        int bestPos = -1;
        foreach (string term in queryTerms)
        {
            if (term.Length < 2) continue;
            int idx = normalized.IndexOf(term, StringComparison.OrdinalIgnoreCase);
            if (idx >= 0 && (bestPos < 0 || idx < bestPos))
            {
                bestPos = idx;
            }
        }

        if (bestPos < 0)
        {
            return normalized[..(maxSnippetChars - 3)] + "...";
        }

        int start = Math.Max(0, bestPos - maxSnippetChars / 3);
        int len = Math.Min(maxSnippetChars, normalized.Length - start);
        string slice = normalized.Substring(start, len);
        if (start > 0) slice = "..." + slice;
        if (start + len < normalized.Length) slice += "...";
        return slice.Length > maxSnippetChars ? slice[..(maxSnippetChars - 3)] + "..." : slice;
    }

    internal static string BoundMessageContent(string content, int maxChars)
    {
        if (content.Length <= maxChars)
        {
            return content;
        }

        int tailLen = Math.Min(8192, maxChars / 6);
        int markerReserve = 48;
        int headLen = Math.Max(32, maxChars - tailLen - markerReserve);
        int omitted = content.Length - headLen - tailLen;
        string marker = $"\n...[truncated {omitted} chars]...\n";
        string result = string.Concat(content.AsSpan(0, headLen), marker, content.AsSpan(content.Length - tailLen));
        return result.Length <= maxChars ? result : result[..maxChars];
    }

    public static string EnforceMaxChars(string text, int maxChars = MaxOutputChars)
    {
        if (string.IsNullOrEmpty(text) || text.Length <= maxChars)
        {
            return text;
        }

        const string suffix = "\n...[capped]";
        int keep = Math.Max(0, maxChars - suffix.Length);
        return text[..keep] + suffix;
    }

    private static string CollapseWhitespace(string text, int maxLen)
    {
        if (string.IsNullOrWhiteSpace(text)) return string.Empty;
        var sb = new StringBuilder(Math.Min(text.Length, maxLen + 4));
        bool prevWs = false;
        for (int i = 0; i < text.Length && sb.Length < maxLen; i++)
        {
            char c = text[i];
            if (char.IsWhiteSpace(c))
            {
                if (!prevWs && sb.Length > 0)
                {
                    sb.Append(' ');
                }
                prevWs = true;
            }
            else
            {
                sb.Append(c);
                prevWs = false;
            }
        }
        return sb.ToString().Trim();
    }

    private static List<string> Tokenize(string text)
    {
        var tokens = new List<string>(32);
        foreach (Match m in TokenRegex().Matches(text))
        {
            string tok = m.Value.ToLowerInvariant();
            if (tok.Length >= 2)
            {
                tokens.Add(tok);
            }
        }
        return tokens;
    }

    private static List<string> ExtractFilePaths(string text)
    {
        var paths = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        string scan = text.Length > 16_384 ? text[..16_384] : text;
        foreach (Match m in FilePathRegex().Matches(scan))
        {
            string val = m.Value.Trim('"', '\'', '`', '(', ')', '[', ']', ',', ';', ':');
            if (val.Length >= 4 && val.Length <= 180 && seen.Add(val))
            {
                paths.Add(val);
                if (paths.Count >= 16) break;
            }
        }
        return paths;
    }

    private static readonly HashSet<string> ReadOnlyInspectionTools = new(StringComparer.OrdinalIgnoreCase)
    {
        "read", "read_file", "view_file", "glob", "grep", "grep_search",
        "find_by_name", "list", "list_dir", "ls", "webfetch", "web_fetch",
        "search_history", "get_turn", "get_session_summary", "list_sessions"
    };

    internal static bool LooksLikeError(string text, string? toolName = null)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return false;
        }

        string scan = text.Length > 4096 ? text[..4096] : text;
        bool hasToolName = !string.IsNullOrWhiteSpace(toolName);
        bool isReadOnlyTool = hasToolName && ReadOnlyInspectionTools.Contains(toolName!.Trim());

        if (isReadOnlyTool || (!hasToolName && LooksLikeFileReadOutput(scan)))
        {
            return ReadOnlyToolFailureRegex().IsMatch(scan);
        }

        return ErrorRegex().IsMatch(scan);
    }

    private static bool LooksLikeFileReadOutput(string text)
    {
        ReadOnlySpan<char> trimmed = text.AsSpan().TrimStart();
        if (trimmed.StartsWith("Read file ", StringComparison.OrdinalIgnoreCase) ||
            trimmed.StartsWith("<file>", StringComparison.OrdinalIgnoreCase) ||
            trimmed.StartsWith("<path>", StringComparison.OrdinalIgnoreCase) ||
            trimmed.StartsWith("Showing lines ", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        return NumberedCodeLineRegex().IsMatch(text.Length > 256 ? text[..256] : text);
    }

    private static string BuildDedupKey(int epoch, string role, string? toolCallId, string contentHash)
        => $"{epoch}|{role}|{toolCallId ?? ""}|{contentHash}";

    private static string BuildAssistantSignature(int epoch, string rawProse, List<string> tools)
    {
        string proseNorm = CollapseWhitespace(rawProse, 256);
        string toolNorm = string.Join(",", tools.Select(t => t.ToLowerInvariant()).OrderBy(t => t, StringComparer.Ordinal));
        return $"{epoch}|{ComputeHash16(proseNorm)}|{toolNorm}";
    }

    private static string ComputeHash16(string text)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(text));
        return Convert.ToHexStringLower(hash.AsSpan(0, 8));
    }

    private static double ComputeCosine(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length != b.Length || a.Length == 0) return 0.0;
        double dot = 0.0, magA = 0.0, magB = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            dot += a[i] * b[i];
            magA += a[i] * a[i];
            magB += b[i] * b[i];
        }
        double denom = Math.Sqrt(magA) * Math.Sqrt(magB);
        return denom > 1e-9 ? dot / denom : 0.0;
    }

    [GeneratedRegex(@"[A-Za-z0-9_.\-/\\]+", RegexOptions.Compiled)]
    private static partial Regex TokenRegex();

    [GeneratedRegex(@"(?:[A-Za-z]:\\|/)?(?:[A-Za-z0-9_.\-]+[/\\])*[A-Za-z0-9_.\-]+\.(?:cs|cpp|c|h|hpp|ts|tsx|js|jsx|py|json|jsonl|md|csproj|sln|yaml|yml|toml|sh|ps1|sql|comp|txt|log)\b", RegexOptions.IgnoreCase | RegexOptions.Compiled)]
    private static partial Regex FilePathRegex();

    [GeneratedRegex(@"(?:\berror\s+[A-Z]{2,3}\d{4}\b|\bException\b|\bTraceback\b|\bBuild\s+FAILED\b|\bFailed!\s*-|\bFailed:\s*[1-9]\d*\b|\b[1-9]\d*\s+failed\b|\[FAIL\]|exit\s+(?:code|status):?\s*[1-9]|not\s+found\s+in\s+file|oldString\s+not\s+found|permission\s+denied|\bERROR:|\bFATAL:)", RegexOptions.IgnoreCase | RegexOptions.Compiled)]
    private static partial Regex ErrorRegex();

    [GeneratedRegex(@"^\s*(?:Error:|FATAL:|Failed\s+to\s+(?:read|open|fetch|list|glob|grep)|File\s+not\s+found|Directory\s+not\s+found|No\s+such\s+file|Permission\s+denied|Access\s+to\s+the\s+path\b)", RegexOptions.IgnoreCase | RegexOptions.Compiled)]
    private static partial Regex ReadOnlyToolFailureRegex();

    [GeneratedRegex(@"^\s*(?:\d{1,6}(?::\s|\|))", RegexOptions.Compiled)]
    private static partial Regex NumberedCodeLineRegex();
}
