using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace Glacier.MemEx.Gateway;

public sealed record RecallPayload(
    string FormattedContext,
    IReadOnlyList<string> RecalledMemoryIds,
    IReadOnlyList<string> RecalledEntities,
    int RecalledTokens)
{
    public static readonly RecallPayload Empty = new(string.Empty, [], [], 0);
}

public sealed record RecallMatchDetail(
    string Id,
    string Kind,
    float BaseImportance,
    string Content,
    IReadOnlyList<string> MatchedEntities,
    IReadOnlyList<string> MatchedKeywords,
    bool IsGlobalPreference,
    float CosineSimilarity);

public sealed record RecallPreviewResult(
    string Query,
    IReadOnlyList<string> QueryEntities,
    IReadOnlyList<string> QueryKeywords,
    IReadOnlyList<string> SuppressedLowUtilityIds,
    RecallPayload Payload,
    IReadOnlyList<RecallMatchDetail> Matches);

public sealed record UpstreamTimingsInfo(
    int PromptTokens,
    int CachedTokens,
    double? PredictedPerSecond)
{
    public double? CachePct => PromptTokens > 0
        ? Math.Round(100.0 * CachedTokens / PromptTokens, 2)
        : null;
}

public sealed class SessionTelemetryRecord
{
    [JsonPropertyName("session_key")]
    public string SessionKey { get; set; } = "";

    [JsonPropertyName("had_recall")]
    public bool HadRecall { get; set; }

    [JsonPropertyName("recalled_memory_ids")]
    public List<string> RecalledMemoryIds { get; set; } = [];

    [JsonPropertyName("recalled_tokens")]
    public int RecalledTokens { get; set; }

    [JsonPropertyName("turns")]
    public int Turns { get; set; }

    [JsonPropertyName("tool_error_count")]
    public int ToolErrorCount { get; set; }

    [JsonPropertyName("entity_followthrough_hits")]
    public int EntityFollowthroughHits { get; set; }

    [JsonPropertyName("avg_prefix_cache_pct")]
    public double AvgPrefixCachePct { get; set; }

    [JsonPropertyName("avg_tg")]
    public double AvgTg { get; set; }

    [JsonPropertyName("first_seen_utc")]
    public string FirstSeenUtc { get; set; } = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture);

    [JsonPropertyName("last_seen_utc")]
    public string LastSeenUtc { get; set; } = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture);

    // Internal accumulators (persisted for accurate running averages across restarts)
    [JsonPropertyName("cache_pct_sum")]
    public double CachePctSum { get; set; }

    [JsonPropertyName("cache_pct_samples")]
    public int CachePctSamples { get; set; }

    [JsonPropertyName("tg_sum")]
    public double TgSum { get; set; }

    [JsonPropertyName("tg_samples")]
    public int TgSamples { get; set; }

    [JsonPropertyName("recalled_entities")]
    public List<string> RecalledEntities { get; set; } = [];

    [JsonPropertyName("followed_through_memory_ids")]
    public List<string> FollowedThroughMemoryIds { get; set; } = [];
}

public sealed partial class MemExMetrics
{
    private static readonly JsonSerializerOptions JsonLineOpts = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    private readonly string _telemetryPath;
    private readonly MemExStore _store;
    private readonly object _sync = new();
    private readonly Dictionary<string, SessionTelemetryRecord> _sessions = new(StringComparer.Ordinal);
    private readonly List<string> _sessionOrder = [];

    public string TelemetryPath => _telemetryPath;

    public MemExMetrics(string storePath, MemExStore store)
    {
        string dir = Path.GetDirectoryName(Path.GetFullPath(storePath)) ?? ".";
        _telemetryPath = Path.Combine(dir, "memex_telemetry.jsonl");
        _store = store;
        LoadFromDisk();
    }

    public static int CountToolErrors(IReadOnlyList<string> recentToolOutputs)
    {
        if (recentToolOutputs.Count == 0) return 0;
        int errors = 0;
        foreach (string output in recentToolOutputs)
        {
            if (string.IsNullOrWhiteSpace(output)) continue;
            if (ToolErrorRegex().IsMatch(output))
            {
                errors++;
            }
        }
        return errors;
    }

    public void RecordTurn(
        ExtractedSessionInfo session,
        RecallPayload recall,
        string assistantText,
        IReadOnlyList<string> toolNames,
        string toolArgsText,
        IReadOnlyList<string> recentToolOutputs,
        UpstreamTimingsInfo? timings)
    {
        string nowIso = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture);
        int turnToolErrors = CountToolErrors(recentToolOutputs);

        // Compute follow-through against recalled entities & memory-specific terms
        string responseSurface = string.Concat(assistantText, " ", string.Join(' ', toolNames), " ", toolArgsText);
        bool hadRecall = recall.RecalledMemoryIds.Count > 0 && !string.IsNullOrWhiteSpace(recall.FormattedContext);

        // Build per-memory entity lookup for follow-through attribution
        Dictionary<string, List<string>>? perMemoryEntities = null;
        if (hadRecall && !string.IsNullOrWhiteSpace(responseSurface))
        {
            perMemoryEntities = _store.GetEntitiesForMemoryIds(recall.RecalledMemoryIds);
        }

        lock (_sync)
        {
            if (!_sessions.TryGetValue(session.SessionKey, out SessionTelemetryRecord? rec))
            {
                rec = new SessionTelemetryRecord
                {
                    SessionKey = session.SessionKey,
                    HadRecall = hadRecall,
                    RecalledMemoryIds = hadRecall ? [.. recall.RecalledMemoryIds] : [],
                    RecalledEntities = hadRecall ? [.. recall.RecalledEntities] : [],
                    RecalledTokens = hadRecall ? recall.RecalledTokens : 0,
                    FirstSeenUtc = nowIso,
                    LastSeenUtc = nowIso
                };
                _sessions[session.SessionKey] = rec;
                _sessionOrder.Add(session.SessionKey);
            }

            rec.Turns = Math.Max(rec.Turns + 1, session.TurnCount);
            rec.ToolErrorCount += turnToolErrors;
            rec.LastSeenUtc = nowIso;

            if (timings != null)
            {
                // Track prefix cache % on Turns 2+ (or whenever cached tokens > 0) so Turn-1 cold prefills don't skew cache_pct
                if (timings.CachePct is { } cachePct && (rec.Turns >= 2 || timings.CachedTokens > 0))
                {
                    rec.CachePctSum += cachePct;
                    rec.CachePctSamples++;
                    rec.AvgPrefixCachePct = Math.Round(rec.CachePctSum / rec.CachePctSamples, 2);
                }
                if (timings.PredictedPerSecond is { } tg && tg > 0.0 && double.IsFinite(tg))
                {
                    rec.TgSum += tg;
                    rec.TgSamples++;
                    rec.AvgTg = Math.Round(rec.TgSum / rec.TgSamples, 2);
                }
            }

            // Check entity follow-through hits on this turn
            if (rec.HadRecall && !string.IsNullOrWhiteSpace(responseSurface))
            {
                bool hitAny = false;
                if (perMemoryEntities != null)
                {
                    foreach (var (memId, ents) in perMemoryEntities)
                    {
                        if (ContainsAnyTerm(responseSurface, ents))
                        {
                            hitAny = true;
                            if (!rec.FollowedThroughMemoryIds.Contains(memId, StringComparer.Ordinal))
                            {
                                rec.FollowedThroughMemoryIds.Add(memId);
                            }
                        }
                    }
                }
                else if (ContainsAnyTerm(responseSurface, rec.RecalledEntities))
                {
                    hitAny = true;
                }

                if (hitAny)
                {
                    rec.EntityFollowthroughHits++;
                }
            }

            SaveAllAtomicLocked();
        }
    }

    public HashSet<string> GetSuppressedLowUtilityMemoryIds()
    {
        List<SessionTelemetryRecord> withRecall;
        lock (_sync)
        {
            withRecall = _sessionOrder
                .Select(k => _sessions[k])
                .Where(s => s.HadRecall)
                .ToList();
        }

        var memStats = ComputeMemoryUtilityMap(withRecall);
        var suppressed = new HashSet<string>(StringComparer.Ordinal);

        foreach (var (memId, acc) in memStats)
        {
            double utilityScore = acc.TimesInjected > 0
                ? (acc.TimesFollowedThrough + 0.5 * acc.SessionsZeroError) / acc.TimesInjected
                : 0.0;

            if (acc.TimesInjected >= 2 && acc.TimesFollowedThrough == 0 && utilityScore < 0.25)
            {
                suppressed.Add(memId);
            }
        }

        return suppressed;
    }

    private static Dictionary<string, MemoryUtilityAccumulator> ComputeMemoryUtilityMap(List<SessionTelemetryRecord> withRecall)
    {
        var memStats = new Dictionary<string, MemoryUtilityAccumulator>(StringComparer.Ordinal);
        foreach (var sess in withRecall)
        {
            var followedSet = new HashSet<string>(sess.FollowedThroughMemoryIds, StringComparer.Ordinal);
            bool zeroErr = sess.ToolErrorCount == 0;

            foreach (string memId in sess.RecalledMemoryIds)
            {
                if (!memStats.TryGetValue(memId, out var acc))
                {
                    acc = new MemoryUtilityAccumulator { MemoryId = memId };
                    memStats[memId] = acc;
                }

                acc.TimesInjected++;
                if (followedSet.Contains(memId)) acc.TimesFollowedThrough++;
                if (zeroErr) acc.SessionsZeroError++;
                else acc.SessionsWithError++;
            }
        }
        return memStats;
    }

    public JsonObject BuildMetricsSnapshot()
    {
        MemExStoreCounts storeCounts = _store.GetCounts();
        IReadOnlyList<StoredMemoryRecord> allMemories = _store.GetAllRecordsSnapshot();
        var memById = new Dictionary<string, StoredMemoryRecord>(allMemories.Count, StringComparer.Ordinal);
        foreach (var m in allMemories) memById[m.Id] = m;

        List<SessionTelemetryRecord> allSessions;
        lock (_sync)
        {
            allSessions = _sessionOrder
                .Select(k => _sessions[k])
                .ToList();
        }

        var withRecall = allSessions.Where(s => s.HadRecall).ToList();
        var withoutRecall = allSessions.Where(s => !s.HadRecall).ToList();

        // Aggregate per-memory utility counters across all sessions
        var memStats = ComputeMemoryUtilityMap(withRecall);

        var memViews = memStats.Values.Select(acc =>
        {
            memById.TryGetValue(acc.MemoryId, out StoredMemoryRecord? m);
            double utilityScore = acc.TimesInjected > 0
                ? Math.Round((acc.TimesFollowedThrough + 0.5 * acc.SessionsZeroError) / acc.TimesInjected, 3)
                : 0.0;
            bool suppressed = acc.TimesInjected >= 2 && acc.TimesFollowedThrough == 0 && utilityScore < 0.25;
            string preview = m != null
                ? (m.Content.Length > 120 ? m.Content[..117] + "..." : m.Content)
                : "(pruned/unknown)";

            return (
                memory_id: acc.MemoryId,
                kind: m?.Kind ?? "unknown",
                base_importance: m?.BaseImportance ?? 0f,
                content_preview: preview,
                times_injected: acc.TimesInjected,
                times_followed_through: acc.TimesFollowedThrough,
                sessions_zero_error: acc.SessionsZeroError,
                sessions_with_error: acc.SessionsWithError,
                utility_score: utilityScore,
                suppressed
            );
        }).ToList();

        static JsonObject ToMemJson((
            string memory_id,
            string kind,
            float base_importance,
            string content_preview,
            int times_injected,
            int times_followed_through,
            int sessions_zero_error,
            int sessions_with_error,
            double utility_score,
            bool suppressed) v) => new()
        {
            ["memory_id"] = v.memory_id,
            ["kind"] = v.kind,
            ["base_importance"] = v.base_importance,
            ["content_preview"] = v.content_preview,
            ["times_injected"] = v.times_injected,
            ["times_followed_through"] = v.times_followed_through,
            ["sessions_zero_error"] = v.sessions_zero_error,
            ["sessions_with_error"] = v.sessions_with_error,
            ["utility_score"] = v.utility_score,
            ["suppressed"] = v.suppressed
        };

        var topUseful = new JsonArray();
        foreach (var v in memViews
            .OrderByDescending(v => v.times_followed_through)
            .ThenByDescending(v => v.utility_score)
            .ThenByDescending(v => v.times_injected)
            .Take(10))
        {
            topUseful.Add(ToMemJson(v));
        }

        var lowUtility = new JsonArray();
        foreach (var v in memViews
            .Where(v => v.times_injected >= 2 && v.times_followed_through == 0)
            .OrderByDescending(v => v.times_injected)
            .ThenBy(v => v.utility_score)
            .Take(10))
        {
            lowUtility.Add(ToMemJson(v));
        }

        var suppressedIds = new JsonArray();
        foreach (var id in memViews
            .Where(v => v.suppressed && memById.ContainsKey(v.memory_id))
            .Select(v => v.memory_id))
        {
            suppressedIds.Add(id);
        }

        double compressionRatio = storeCounts.DreamTotal > 0
            ? Math.Round((double)storeCounts.RawConsolidated / storeCounts.DreamTotal, 2)
            : 0.0;

        var recentSessions = new JsonArray();
        foreach (var s in allSessions.TakeLast(20))
        {
            var recIds = new JsonArray();
            foreach (string id in s.RecalledMemoryIds) recIds.Add(id);
            recentSessions.Add(new JsonObject
            {
                ["session_key"] = s.SessionKey.Length >= 12 ? s.SessionKey[..12] : s.SessionKey,
                ["had_recall"] = s.HadRecall,
                ["recalled_memory_ids"] = recIds,
                ["recalled_tokens"] = s.RecalledTokens,
                ["turns"] = s.Turns,
                ["tool_error_count"] = s.ToolErrorCount,
                ["entity_followthrough_hits"] = s.EntityFollowthroughHits,
                ["avg_prefix_cache_pct"] = s.AvgPrefixCachePct,
                ["avg_tg"] = s.AvgTg,
                ["first_seen_utc"] = s.FirstSeenUtc,
                ["last_seen_utc"] = s.LastSeenUtc
            });
        }

        return new JsonObject
        {
            ["telemetry_path"] = _telemetryPath,
            ["total_sessions"] = allSessions.Count,
            ["suppressed_low_utility_count"] = suppressedIds.Count,
            ["suppressed_low_utility_ids"] = suppressedIds,
            ["with_recall"] = SummarizeCohort(withRecall),
            ["without_recall"] = SummarizeCohort(withoutRecall),
            ["dream_compression"] = new JsonObject
            {
                ["raw_traces_consolidated"] = storeCounts.RawConsolidated,
                ["dream_rules_created"] = storeCounts.DreamTotal,
                ["compression_ratio"] = compressionRatio
            },
            ["top_useful_memories"] = topUseful,
            ["low_utility_memories"] = lowUtility,
            ["recent_sessions"] = recentSessions
        };
    }

    private static JsonObject SummarizeCohort(List<SessionTelemetryRecord> cohort)
    {
        if (cohort.Count == 0)
        {
            return new JsonObject
            {
                ["sessions"] = 0,
                ["avg_turns"] = 0.0,
                ["avg_tool_errors"] = 0.0,
                ["avg_cache_pct"] = 0.0,
                ["avg_tg"] = 0.0,
                ["avg_recalled_tokens"] = 0.0,
                ["total_followthrough_hits"] = 0
            };
        }

        var withCache = cohort.Where(s => s.CachePctSamples > 0).ToList();
        var withTg = cohort.Where(s => s.TgSamples > 0).ToList();

        return new JsonObject
        {
            ["sessions"] = cohort.Count,
            ["avg_turns"] = Math.Round(cohort.Average(s => s.Turns), 2),
            ["avg_tool_errors"] = Math.Round(cohort.Average(s => s.ToolErrorCount), 2),
            ["avg_cache_pct"] = withCache.Count > 0 ? Math.Round(withCache.Average(s => s.AvgPrefixCachePct), 2) : 0.0,
            ["avg_tg"] = withTg.Count > 0 ? Math.Round(withTg.Average(s => s.AvgTg), 2) : 0.0,
            ["avg_recalled_tokens"] = Math.Round(cohort.Average(s => s.RecalledTokens), 1),
            ["total_followthrough_hits"] = cohort.Sum(s => s.EntityFollowthroughHits)
        };
    }

    private static bool ContainsAnyTerm(string surface, IReadOnlyList<string> terms)
    {
        foreach (string term in terms)
        {
            if (string.IsNullOrWhiteSpace(term) || term.Length < 3) continue;
            if (surface.Contains(term, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    private void LoadFromDisk()
    {
        string? dir = Path.GetDirectoryName(_telemetryPath);
        if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);
        if (!File.Exists(_telemetryPath)) return;

        foreach (string line in File.ReadLines(_telemetryPath, Encoding.UTF8))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            try
            {
                var rec = JsonSerializer.Deserialize<SessionTelemetryRecord>(line, JsonLineOpts);
                if (rec == null || string.IsNullOrWhiteSpace(rec.SessionKey)) continue;
                rec.RecalledMemoryIds ??= [];
                rec.RecalledEntities ??= [];
                rec.FollowedThroughMemoryIds ??= [];

                if (!_sessions.ContainsKey(rec.SessionKey))
                {
                    _sessionOrder.Add(rec.SessionKey);
                }
                _sessions[rec.SessionKey] = rec;
            }
            catch (JsonException)
            {
            }
        }
    }

    private void SaveAllAtomicLocked()
    {
        string? dir = Path.GetDirectoryName(_telemetryPath);
        if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);

        string tmpPath = _telemetryPath + ".tmp";
        var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        using (var writer = new StreamWriter(tmpPath, append: false, encoding: utf8NoBom))
        {
            foreach (string key in _sessionOrder)
            {
                writer.WriteLine(JsonSerializer.Serialize(_sessions[key], JsonLineOpts));
            }
        }
        File.Move(tmpPath, _telemetryPath, overwrite: true);
    }

    private sealed class MemoryUtilityAccumulator
    {
        public string MemoryId { get; init; } = "";
        public int TimesInjected { get; set; }
        public int TimesFollowedThrough { get; set; }
        public int SessionsZeroError { get; set; }
        public int SessionsWithError { get; set; }
    }

    [GeneratedRegex(@"(?:error\s+CS\d+|Build\s+FAILED|CommandNotFound|Exit\s+code:\s*[1-9]|exit\s+status\s+[1-9]|Traceback\s*\(most\s+recent|Unhandled\s+exception|FATAL:|AssertionError|NullReferenceException|compilation\s+terminated)", RegexOptions.IgnoreCase)]
    private static partial Regex ToolErrorRegex();
}
