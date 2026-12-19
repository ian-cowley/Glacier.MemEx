using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using Glacier.Bundle.Budgeting;
using Glacier.MemEx;
using Glacier.MemEx.Budgeting;
using Glacier.MemEx.Models;
using Glacier.MemEx.Recall;
using Glacier.Rag.Embeddings;

namespace Glacier.MemEx.Gateway;

public sealed class StoredMemoryRecord
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = Guid.NewGuid().ToString("N");

    [JsonPropertyName("kind")]
    public string Kind { get; set; } = "raw"; // "raw" | "dream"

    [JsonPropertyName("content")]
    public string Content { get; set; } = "";

    [JsonPropertyName("timestamp_us")]
    public long TimestampUs { get; set; } = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() * 1000L;

    [JsonPropertyName("entities")]
    public List<string> Entities { get; set; } = [];

    [JsonPropertyName("breadcrumbs")]
    public List<string> Breadcrumbs { get; set; } = [];

    [JsonPropertyName("base_importance")]
    public float BaseImportance { get; set; } = 1.5f;

    [JsonPropertyName("session_id")]
    public string? SessionId { get; set; }

    [JsonPropertyName("consolidated")]
    public bool Consolidated { get; set; }

    [JsonPropertyName("metadata")]
    public Dictionary<string, string> Metadata { get; set; } = [];
}

public sealed record TurnCaptureData(
    string SessionId,
    int TurnCount,
    string UserText,
    string AssistantText,
    IReadOnlyList<string> ToolNames,
    string RecentToolSummary);

public sealed record DreamCandidateInput(
    string Content,
    IReadOnlyList<string> Entities,
    IReadOnlyList<string> Breadcrumbs,
    float Importance);

public sealed record MemExStoreCounts(
    int ActiveInEngine,
    int RawTotal,
    int RawUnconsolidated,
    int RawConsolidated,
    int DreamTotal);

public sealed partial class MemExStore : IDisposable
{
    private static readonly JsonSerializerOptions JsonLineOpts = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    private static readonly HashSet<string> StopWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "what", "when", "where",
        "which", "their", "there", "these", "those", "about", "would", "could", "should", "into",
        "your", "they", "them", "then", "than", "also", "just", "only", "some", "more", "most",
        "very", "much", "make", "made", "like", "need", "want", "please", "help", "give", "show",
        "tell", "create", "creating", "write", "writing", "using", "used", "uses", "does", "dont",
        "cant", "wont", "will", "been", "being", "were", "here", "over", "under", "after", "before",
        "between", "through", "during", "each", "other", "such", "both", "same", "well", "back",
        "still", "even", "take", "know", "runs", "running", "user", "users", "assistant", "coding",
        "code", "project", "projects", "tool", "tools", "file", "files", "build", "building",
        "test", "tests", "testing", "system", "host", "server", "local", "config", "configuration",
        "setup", "support", "supports", "prefers", "prefer", "lives", "located", "based", "default",
        "app", "apps", "application", "script", "scripts", "work", "working", "task", "tasks",
        "memory", "memories", "session", "sessions", "data", "info", "list", "check", "status"
    };

    private static readonly HashSet<string> GenericMetaEntities = new(StringComparer.OrdinalIgnoreCase)
    {
        "user", "users", "assistant", "host", "system", "server", "local", "project", "projects",
        "tool", "tools", "app", "apps", "file", "files", "code", "coding", "build", "building",
        "test", "tests", "testing", "running", "runs", "uses", "using", "prefers", "lives",
        "supports", "support", "configuration", "config", "setup", "default", "scripts", "script",
        "memory", "memories", "session", "sessions", "api", "id", "url", "ui", "sdk", "cli",
        "feature", "features", "request", "requests", "response", "responses", "management", "saved"
    };

    private static readonly HashSet<string> ShortDomainKeywords = new(StringComparer.OrdinalIgnoreCase)
    {
        "c#", "c++", "f#", ".net", "gpu", "cpu", "npu", "os", "uma", "sql", "sse", "mtp", "qsa",
        "radv", "gguf", "curl", "pwsh", "tmux", "wsl", "amd", "http", "xml", "json", "grpc",
        "jwt", "tls", "ssl", "tcp", "udp", "dns", "ssh", "git", "vim", "nix", "vk", "cuda", "rocm"
    };

    private static readonly HashSet<string> TrivialPings = new(StringComparer.OrdinalIgnoreCase)
    {
        "hi", "hey", "hello", "yo", "ping", "test", "ok", "okay", "thanks", "thank you", "thx", "yes", "no", "cool", "nice", "bye"
    };

    private readonly string _storePath;
    private readonly int _defaultMaxRecallTokens;
    private readonly bool _enableNoveltyGating;
    private readonly double _minConsolidationCompressionGain;
    private readonly object _sync = new();
    private readonly List<StoredMemoryRecord> _records = [];
    private readonly Dictionary<string, StoredMemoryRecord> _recordById = new(StringComparer.Ordinal);
    private readonly HashSet<string> _recentTurnFingerprints = new(StringComparer.Ordinal);
    private readonly FastHashEmbeddingModel _similarityEmbedder = new(384);
    private readonly HeuristicTokenEstimator _tokenEstimator = new();

    public MemExEngine Engine { get; }

    public string StorePath => _storePath;

    public bool EnableNoveltyGating => _enableNoveltyGating;

    public double MinConsolidationCompressionGain => _minConsolidationCompressionGain;

    public MemExStore(
        string storePath,
        int defaultMaxRecallTokens = 350,
        string? embeddingEndpoint = null,
        bool enableNoveltyGating = false,
        double minConsolidationCompressionGain = 0.45)
    {
        _storePath = Path.GetFullPath(storePath);
        _defaultMaxRecallTokens = Math.Clamp(defaultMaxRecallTokens, 64, 2048);
        _enableNoveltyGating = enableNoveltyGating;
        _minConsolidationCompressionGain = double.IsFinite(minConsolidationCompressionGain)
            ? Math.Clamp(minConsolidationCompressionGain, 0.0, 1.5)
            : 0.45;

        bool useRemoteEmb = !string.IsNullOrWhiteSpace(embeddingEndpoint);
        Engine = new MemExEngine(new MemExOptions
        {
            EnableNpuEmbeddings = useRemoteEmb,
            EmbeddingEndpoint = useRemoteEmb ? embeddingEndpoint!.Trim() : null,
            AutoEmbedMissingVectors = true,
            FallbackHashDimensions = 384,
            MaxPromptTokens = _defaultMaxRecallTokens,
            WeightDecay = 0.25f,
            WeightVector = 0.40f,
            WeightGraph = 0.20f,
            WeightImportance = 0.15f,
            FoldDeepSubtrees = false,
            EnableSurprisalNoveltyScoring = _enableNoveltyGating,
            NoveltyCompressionGainThreshold = _minConsolidationCompressionGain
        });

        LoadFromDisk();
    }

    public MemExStoreCounts GetCounts()
    {
        lock (_sync)
        {
            int rawTotal = 0;
            int rawUnconsolidated = 0;
            int rawConsolidated = 0;
            int dreamTotal = 0;

            foreach (var r in _records)
            {
                if (string.Equals(r.Kind, "dream", StringComparison.OrdinalIgnoreCase))
                {
                    dreamTotal++;
                }
                else
                {
                    rawTotal++;
                    if (r.Consolidated) rawConsolidated++;
                    else rawUnconsolidated++;
                }
            }

            return new MemExStoreCounts(
                ActiveInEngine: Engine.Count,
                RawTotal: rawTotal,
                RawUnconsolidated: rawUnconsolidated,
                RawConsolidated: rawConsolidated,
                DreamTotal: dreamTotal);
        }
    }

    public int UnconsolidatedRawCount => GetCounts().RawUnconsolidated;

    public IReadOnlyList<StoredMemoryRecord> GetAllRecordsSnapshot()
    {
        lock (_sync)
        {
            return _records.ToArray();
        }
    }

    public Dictionary<string, List<string>> GetEntitiesForMemoryIds(IReadOnlyList<string> ids)
    {
        var map = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        lock (_sync)
        {
            foreach (string id in ids)
            {
                if (_recordById.TryGetValue(id, out StoredMemoryRecord? rec))
                {
                    var terms = new List<string>(rec.Entities);
                    if (terms.Count == 0)
                    {
                        terms.AddRange(ExtractEntities(rec.Content));
                    }
                    map[id] = terms;
                }
            }
        }
        return map;
    }

    public async Task<RecallPayload> RecallForTurn1Async(
        string firstUserText,
        int? maxTokens = null,
        IReadOnlySet<string>? suppressedLowUtilityIds = null,
        CancellationToken cancellationToken = default)
    {
        RecallPreviewResult preview = await RecallWithDetailsAsync(
            firstUserText,
            maxTokens,
            suppressedLowUtilityIds,
            cancellationToken).ConfigureAwait(false);
        return preview.Payload;
    }

    public async Task<RecallPreviewResult> RecallWithDetailsAsync(
        string queryText,
        int? maxTokens = null,
        IReadOnlySet<string>? suppressedLowUtilityIds = null,
        CancellationToken cancellationToken = default)
    {
        var suppressedList = suppressedLowUtilityIds != null ? suppressedLowUtilityIds.ToList() : [];
        var queryEntities = ExtractEntities(queryText);
        var queryKeywords = ExtractSignificantTokens(queryText).ToList();

        if (Engine.Count == 0 || IsTrivialPrompt(queryText))
        {
            return new RecallPreviewResult(queryText, queryEntities, queryKeywords, suppressedList, RecallPayload.Empty, []);
        }

        int budget = maxTokens ?? _defaultMaxRecallTokens;
        int innerBudget = Math.Max(64, budget - 35);

        // Query a wide candidate pool from MemExEngine (ACT-R + Vector + HippoRAG PPR + Importance),
        // then apply strict Utility + Domain Relevance gating before final budget packing!
        int candidatePoolBudget = Math.Max(budget * 6, 2400);

        MemoryQueryResult result = await Engine.QueryAsync(
            queryText: queryText,
            queryEntities: queryEntities.Count > 0 ? queryEntities : null,
            maxTokens: candidatePoolBudget,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        if (result.SelectedTraces.Count == 0)
        {
            return new RecallPreviewResult(queryText, queryEntities, queryKeywords, suppressedList, RecallPayload.Empty, []);
        }

        float[] queryVec = new float[_similarityEmbedder.Dimensions];
        _similarityEmbedder.GenerateEmbedding(queryText.AsSpan(), queryVec);

        var queryEntitySet = new HashSet<string>(queryEntities, StringComparer.OrdinalIgnoreCase);
        var queryKeywordSet = new HashSet<string>(queryKeywords, StringComparer.OrdinalIgnoreCase);

        var candidates = new List<(EpisodicTrace Trace, RecallMatchDetail Detail, double Priority)>(result.SelectedTraces.Count);

        for (int idx = 0; idx < result.SelectedTraces.Count; idx++)
        {
            EpisodicTrace trace = result.SelectedTraces[idx];

            // 1. Utility Gate: suppress chronically unhelpful memories (times_injected >= 2, followthrough == 0, utility < 0.25)
            if (suppressedLowUtilityIds != null && suppressedLowUtilityIds.Contains(trace.Id))
            {
                continue;
            }

            bool isGlobalPref = IsGlobalPreference(trace);
            float cos = ComputeCosineIfCompatible(queryVec, trace.Embedding);

            FindDomainOverlaps(
                trace,
                queryEntitySet,
                queryKeywordSet,
                out List<string> matchedEntities,
                out List<string> matchedKeywords);

            // 2. Domain / Lexical / Entity Overlap Gate:
            //    Pass ONLY if:
            //      (a) >= 1 strong domain entity match (or >= 2 meaningful non-stopword keyword matches)
            //          AND clears vector/entity relevance floor, OR
            //      (b) Explicitly tagged "GlobalPreference" in Breadcrumbs.
            bool passesDomainGate =
                isGlobalPref ||
                (matchedEntities.Count >= 1 && (cos >= 0.02f || matchedEntities.Count >= 1)) ||
                (matchedKeywords.Count >= 2 && cos >= 0.05f);

            if (!passesDomainGate)
            {
                continue;
            }

            // Rank direct strong domain matches ahead of weaker matches while respecting MemExEngine order
            double rankBonus = (matchedEntities.Count * 2.0) + (matchedKeywords.Count * 0.5) + (isGlobalPref ? 0.8 : 0.0) + Math.Max(0.0, cos);
            double engineOrderScore = 1.0 / (1.0 + idx * 0.15);

            string kind = trace.Metadata.TryGetValue("kind", out string? k) ? k : "raw";
            var detail = new RecallMatchDetail(
                Id: trace.Id,
                Kind: kind,
                BaseImportance: trace.BaseImportance,
                Content: trace.Content,
                MatchedEntities: matchedEntities,
                MatchedKeywords: matchedKeywords,
                IsGlobalPreference: isGlobalPref,
                CosineSimilarity: MathF.Round(cos, 4));

            candidates.Add((trace, detail, rankBonus + engineOrderScore));
        }

        if (candidates.Count == 0)
        {
            return new RecallPreviewResult(queryText, queryEntities, queryKeywords, suppressedList, RecallPayload.Empty, []);
        }

        // Order by domain relevance + MemExEngine utility, then greedily select traces that fit innerBudget cleanly
        candidates.Sort((a, b) => b.Priority.CompareTo(a.Priority));

        var packedTraces = new List<EpisodicTrace>(candidates.Count);
        var packedDetails = new List<RecallMatchDetail>(candidates.Count);
        int runningTokens = 16; // header overhead

        foreach (var item in candidates)
        {
            int estCost = Math.Max(12, _tokenEstimator.EstimateTokens(item.Trace.Content) + 14);
            if (packedTraces.Count > 0 && runningTokens + estCost > innerBudget)
            {
                continue;
            }
            packedTraces.Add(item.Trace);
            packedDetails.Add(item.Detail);
            runningTokens += estCost;
            if (packedTraces.Count >= 5) break;
        }

        string formatted = BreadcrumbTreeFolder.FormatTraceContext(packedTraces, innerBudget, foldDeepSubtrees: false).Trim();
        if (string.IsNullOrWhiteSpace(formatted))
        {
            return new RecallPreviewResult(queryText, queryEntities, queryKeywords, suppressedList, RecallPayload.Empty, []);
        }

        string wrapped = "[Glacier MemEx Recalled Context]\n" +
                         "Relevant memories from previous sessions (use when applicable; ignore if unrelated):\n" +
                         formatted +
                         "\n[/Glacier MemEx Recalled Context]";

        var ids = packedTraces.Select(t => t.Id).ToList();
        var ents = packedTraces
            .SelectMany(t => t.Entities.Count > 0 ? t.Entities : ExtractEntities(t.Content))
            .Where(e => !string.IsNullOrWhiteSpace(e) && !GenericMetaEntities.Contains(e))
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Take(32)
            .ToList();
        int recalledTokens = Math.Max(1, _tokenEstimator.EstimateTokens(wrapped));

        var payload = new RecallPayload(wrapped, ids, ents, recalledTokens);
        return new RecallPreviewResult(queryText, queryEntities, queryKeywords, suppressedList, payload, packedDetails);
    }

    public bool DeleteMemory(string idOrPrefix, out StoredMemoryRecord? removed, out string error)
    {
        removed = null;
        error = string.Empty;
        if (string.IsNullOrWhiteSpace(idOrPrefix))
        {
            error = "Missing memory id.";
            return false;
        }

        string key = idOrPrefix.Trim();
        lock (_sync)
        {
            StoredMemoryRecord? target = null;
            if (_recordById.TryGetValue(key, out StoredMemoryRecord? exact))
            {
                target = exact;
            }
            else if (key.Length >= 6)
            {
                var matches = _records
                    .Where(r => r.Id.StartsWith(key, StringComparison.OrdinalIgnoreCase))
                    .ToList();
                if (matches.Count == 1)
                {
                    target = matches[0];
                }
                else if (matches.Count > 1)
                {
                    error = $"Ambiguous memory id prefix '{key}' ({matches.Count} matches).";
                    return false;
                }
            }

            if (target == null)
            {
                error = $"Memory '{key}' not found.";
                return false;
            }

            _records.Remove(target);
            _recordById.Remove(target.Id);
            Engine.PruneTraces([target.Id]);
            SaveAllAtomicLocked();
            removed = target;
            return true;
        }
    }

    public int DecayLowUtilityMemories(IReadOnlySet<string> lowUtilityIds)
    {
        if (lowUtilityIds.Count == 0) return 0;

        int updated = 0;
        string nowIso = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture);

        lock (_sync)
        {
            foreach (string id in lowUtilityIds)
            {
                if (!_recordById.TryGetValue(id, out StoredMemoryRecord? rec)) continue;
                if (rec.Breadcrumbs.Any(b => b.Equals("GlobalPreference", StringComparison.OrdinalIgnoreCase))) continue;

                float oldImp = rec.BaseImportance;
                float newImp = Math.Max(1.0f, MathF.Round(oldImp - 0.4f, 2));
                if (MathF.Abs(newImp - oldImp) < 0.01f && oldImp <= 1.01f)
                {
                    // Already at floor -> prune from active engine if still present
                    Engine.PruneTraces([rec.Id]);
                    continue;
                }

                rec.BaseImportance = newImp;
                rec.Metadata["low_utility_decayed_utc"] = nowIso;

                if (newImp <= 1.5f)
                {
                    Engine.PruneTraces([rec.Id]);
                }
                else
                {
                    Engine.StoreTrace(ToEpisodicTrace(rec));
                }
                updated++;
            }

            if (updated > 0)
            {
                SaveAllAtomicLocked();
            }
        }

        return updated;
    }

    public async Task<StoredMemoryRecord?> CaptureTurnAsync(
        TurnCaptureData turn,
        CancellationToken cancellationToken = default)
    {
        string userClean = NormalizeWhitespace(turn.UserText);
        string assistantClean = NormalizeWhitespace(StripThinkBlocks(turn.AssistantText));

        bool hasTools = turn.ToolNames.Count > 0 || !string.IsNullOrWhiteSpace(turn.RecentToolSummary);
        if (IsTrivialPrompt(userClean) && !hasTools)
        {
            return null;
        }
        if (string.IsNullOrWhiteSpace(assistantClean) && !hasTools)
        {
            return null;
        }
        if (userClean.Length < 8 && assistantClean.Length < 24 && !hasTools)
        {
            return null;
        }

        string fingerprint = ComputeFingerprint($"{turn.SessionId}|{turn.TurnCount}|{userClean}|{assistantClean}");
        lock (_sync)
        {
            if (!_recentTurnFingerprints.Add(fingerprint))
            {
                return null;
            }
            if (_recentTurnFingerprints.Count > 512)
            {
                _recentTurnFingerprints.Clear();
                _recentTurnFingerprints.Add(fingerprint);
            }
        }

        var sb = new StringBuilder(512);
        sb.Append("User: ").Append(Truncate(userClean, 240));
        if (turn.ToolNames.Count > 0)
        {
            sb.Append(" | Tools: ").Append(string.Join(", ", turn.ToolNames.Distinct(StringComparer.OrdinalIgnoreCase).Take(6)));
        }
        if (!string.IsNullOrWhiteSpace(turn.RecentToolSummary))
        {
            sb.Append(" | ToolOutcome: ").Append(Truncate(NormalizeWhitespace(turn.RecentToolSummary), 160));
        }
        if (!string.IsNullOrWhiteSpace(assistantClean))
        {
            sb.Append(" | Assistant: ").Append(Truncate(assistantClean, 300));
        }

        string content = sb.ToString();
        if (_enableNoveltyGating && Engine.Count > 0)
        {
            NoveltyScoreResult novelty = Engine.EvaluateNovelty(new EpisodicTrace
            {
                Id = "capture-preview",
                Content = content
            });
            if (!novelty.IsNovel)
            {
                return null;
            }
        }

        var entities = ExtractEntities(userClean + " " + assistantClean + " " + turn.RecentToolSummary);
        foreach (string tool in turn.ToolNames.Take(4))
        {
            if (!string.IsNullOrWhiteSpace(tool) && !entities.Contains(tool, StringComparer.OrdinalIgnoreCase))
            {
                entities.Add(tool);
            }
        }

        float importance = ScoreTurnImportance(userClean, assistantClean, turn.RecentToolSummary, hasTools);
        string shortSess = turn.SessionId.Length >= 8 ? turn.SessionId[..8] : turn.SessionId;
        string category = ClassifyCategory(userClean, assistantClean, turn.RecentToolSummary, hasTools);

        var record = new StoredMemoryRecord
        {
            Id = Guid.NewGuid().ToString("N"),
            Kind = "raw",
            Content = content,
            TimestampUs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() * 1000L,
            Entities = entities,
            Breadcrumbs = ["Session", shortSess, category],
            BaseImportance = importance,
            SessionId = turn.SessionId,
            Consolidated = false,
            Metadata = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["kind"] = "raw",
                ["session_id"] = turn.SessionId,
                ["turn"] = turn.TurnCount.ToString(CultureInfo.InvariantCulture),
                ["consolidated"] = "false"
            }
        };

        await StoreRecordAsync(record, appendOnly: true, cancellationToken).ConfigureAwait(false);
        return record;
    }

    public async Task<StoredMemoryRecord> RememberAsync(
        string content,
        IReadOnlyList<string>? entities = null,
        IReadOnlyList<string>? breadcrumbs = null,
        float importance = 3.5f,
        string kind = "raw",
        CancellationToken cancellationToken = default)
    {
        string clean = content.Trim();
        var finalEntities = entities is { Count: > 0 }
            ? entities.Where(e => !string.IsNullOrWhiteSpace(e)).Select(e => e.Trim()).Distinct(StringComparer.OrdinalIgnoreCase).Take(20).ToList()
            : ExtractEntities(clean);

        var finalBreadcrumbs = breadcrumbs is { Count: > 0 }
            ? breadcrumbs.Where(b => !string.IsNullOrWhiteSpace(b)).Select(b => b.Trim()).Take(6).ToList()
            : ["Manual", "Memory"];

        if (!float.IsFinite(importance))
        {
            throw new ArgumentOutOfRangeException(nameof(importance), importance, "Importance must be a finite number.");
        }
        float clampedImp = Math.Clamp(importance, 0.5f, 5.0f);
        string normKind = string.Equals(kind, "dream", StringComparison.OrdinalIgnoreCase) ? "dream" : "raw";

        var record = new StoredMemoryRecord
        {
            Id = Guid.NewGuid().ToString("N"),
            Kind = normKind,
            Content = clean,
            TimestampUs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() * 1000L,
            Entities = finalEntities,
            Breadcrumbs = finalBreadcrumbs,
            BaseImportance = clampedImp,
            Consolidated = false,
            Metadata = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["kind"] = normKind,
                ["source"] = "manual",
                ["consolidated"] = "false"
            }
        };

        await StoreRecordAsync(record, appendOnly: true, cancellationToken).ConfigureAwait(false);
        return record;
    }

    public IReadOnlyList<StoredMemoryRecord> GetUnconsolidatedCandidates(int maxCount = 32)
    {
        // Use MemExEngine's native ACT-R + importance ranking first
        IReadOnlyList<EpisodicTrace> exported = Engine.ExportConsolidationCandidates(maxCount: Math.Max(maxCount * 2, 64));

        lock (_sync)
        {
            var result = new List<StoredMemoryRecord>(Math.Min(maxCount, exported.Count));
            var seen = new HashSet<string>(StringComparer.Ordinal);

            foreach (EpisodicTrace trace in exported)
            {
                if (result.Count >= maxCount) break;
                if (_recordById.TryGetValue(trace.Id, out StoredMemoryRecord? rec) &&
                    !string.Equals(rec.Kind, "dream", StringComparison.OrdinalIgnoreCase) &&
                    !rec.Consolidated &&
                    seen.Add(rec.Id))
                {
                    result.Add(rec);
                }
            }

            if (result.Count < maxCount)
            {
                for (int i = _records.Count - 1; i >= 0 && result.Count < maxCount; i--)
                {
                    var rec = _records[i];
                    if (!string.Equals(rec.Kind, "dream", StringComparison.OrdinalIgnoreCase) &&
                        !rec.Consolidated &&
                        seen.Add(rec.Id))
                    {
                        result.Add(rec);
                    }
                }
            }

            return result;
        }
    }

    /// <summary>
    /// Selects unconsolidated raw episodic traces for Sleep Consolidation using MDL marginal
    /// information gain (<see cref="MemExEngine.RankConsolidationByInformationGain"/>), conditioning
    /// on existing consolidated <c>dream</c> traces as background so already-known rules and
    /// near-duplicate boilerplate turns are filtered before dreaming.
    /// </summary>
    public IReadOnlyList<StoredMemoryRecord> GetUnconsolidatedCandidatesByInformationGain(
        int maxCount = 32,
        double? minCompressionGainRatio = null)
    {
        if (maxCount <= 0)
        {
            return [];
        }

        double effectiveMinGain = minCompressionGainRatio ?? _minConsolidationCompressionGain;

        List<EpisodicTrace> existingDreamTraces;
        lock (_sync)
        {
            existingDreamTraces = new List<EpisodicTrace>();
            for (int i = 0; i < _records.Count; i++)
            {
                StoredMemoryRecord rec = _records[i];
                if (string.Equals(rec.Kind, "dream", StringComparison.OrdinalIgnoreCase))
                {
                    existingDreamTraces.Add(ToEpisodicTrace(rec));
                }
            }
        }

        // Use MemExEngine's ACT-R + greedy submodular MDL information-gain ranking conditioned on existing dreams.
        IReadOnlyList<RankedConsolidationCandidate> ranked = Engine.RankConsolidationByInformationGain(
            maxCount: Math.Max(maxCount * 2, 64),
            minCompressionGainRatio: effectiveMinGain > 0.0 ? effectiveMinGain : null,
            existingBackground: existingDreamTraces);

        lock (_sync)
        {
            var result = new List<StoredMemoryRecord>(Math.Min(maxCount, ranked.Count));
            var seen = new HashSet<string>(StringComparer.Ordinal);
            for (int i = 0; i < ranked.Count && result.Count < maxCount; i++)
            {
                string id = ranked[i].Trace.Id;
                if (_recordById.TryGetValue(id, out StoredMemoryRecord? rec) &&
                    !string.Equals(rec.Kind, "dream", StringComparison.OrdinalIgnoreCase) &&
                    !rec.Consolidated &&
                    seen.Add(rec.Id))
                {
                    result.Add(rec);
                }
            }

            return result;
        }
    }

    public IReadOnlyList<StoredMemoryRecord> GetExistingDreams()
    {
        lock (_sync)
        {
            return _records
                .Where(r => string.Equals(r.Kind, "dream", StringComparison.OrdinalIgnoreCase))
                .ToArray();
        }
    }

    public async Task<IReadOnlyList<StoredMemoryRecord>> CommitDreamsAsync(
        IReadOnlyList<DreamCandidateInput> dreams,
        IReadOnlyList<string> sourceTraceIds,
        CancellationToken cancellationToken = default)
    {
        var created = new List<StoredMemoryRecord>(dreams.Count);
        string dreamedUtc = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture);

        // Deduplicate against existing dreams
        HashSet<string> existingNorm;
        lock (_sync)
        {
            existingNorm = _records
                .Where(r => string.Equals(r.Kind, "dream", StringComparison.OrdinalIgnoreCase))
                .Select(r => NormalizeForDedup(r.Content))
                .ToHashSet(StringComparer.Ordinal);
        }

        foreach (DreamCandidateInput d in dreams)
        {
            string clean = NormalizeWhitespace(d.Content);
            if (clean.Length < 12) continue;

            string norm = NormalizeForDedup(clean);
            if (!existingNorm.Add(norm)) continue;

            var entities = d.Entities
                .Where(e => !string.IsNullOrWhiteSpace(e))
                .Select(e => e.Trim())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .Take(16)
                .ToList();

            foreach (string extracted in ExtractEntities(clean))
            {
                if (entities.Count >= 16) break;
                if (!entities.Contains(extracted, StringComparer.OrdinalIgnoreCase))
                {
                    entities.Add(extracted);
                }
            }

            var breadcrumbs = new List<string> { "Dream", "Consolidated" };
            foreach (string b in d.Breadcrumbs)
            {
                string bt = b.Trim();
                if (!string.IsNullOrWhiteSpace(bt) &&
                    !bt.Equals("Dream", StringComparison.OrdinalIgnoreCase) &&
                    !bt.Equals("Consolidated", StringComparison.OrdinalIgnoreCase) &&
                    breadcrumbs.Count < 5)
                {
                    breadcrumbs.Add(bt);
                }
            }

            float imp = float.IsFinite(d.Importance) ? Math.Clamp(d.Importance, 3.5f, 4.5f) : 4.0f;

            var dreamRec = new StoredMemoryRecord
            {
                Id = Guid.NewGuid().ToString("N"),
                Kind = "dream",
                Content = clean,
                TimestampUs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() * 1000L,
                Entities = entities,
                Breadcrumbs = breadcrumbs,
                BaseImportance = imp,
                Consolidated = false,
                Metadata = new Dictionary<string, string>(StringComparer.Ordinal)
                {
                    ["kind"] = "dream",
                    ["dreamed_utc"] = dreamedUtc,
                    ["source_count"] = sourceTraceIds.Count.ToString(CultureInfo.InvariantCulture)
                }
            };

            EpisodicTrace trace = ToEpisodicTrace(dreamRec);
            await Engine.StoreTraceAsync(trace, cancellationToken).ConfigureAwait(false);
            created.Add(dreamRec);
        }

        // Mark source raw traces consolidated & prune them from volatile fast memory (Synaptic Pruning)
        lock (_sync)
        {
            foreach (var dreamRec in created)
            {
                _records.Add(dreamRec);
                _recordById[dreamRec.Id] = dreamRec;
            }

            foreach (string id in sourceTraceIds)
            {
                if (_recordById.TryGetValue(id, out StoredMemoryRecord? src))
                {
                    src.Consolidated = true;
                    src.Metadata["consolidated"] = "true";
                    src.Metadata["consolidated_utc"] = dreamedUtc;
                }
            }

            if (sourceTraceIds.Count > 0)
            {
                Engine.PruneTraces(sourceTraceIds);
            }

            SaveAllAtomicLocked();
        }

        return created;
    }

    private async Task StoreRecordAsync(StoredMemoryRecord record, bool appendOnly, CancellationToken cancellationToken)
    {
        EpisodicTrace trace = ToEpisodicTrace(record);
        await Engine.StoreTraceAsync(trace, cancellationToken).ConfigureAwait(false);

        lock (_sync)
        {
            _records.Add(record);
            _recordById[record.Id] = record;

            if (appendOnly)
            {
                AppendSingleLocked(record);
            }
            else
            {
                SaveAllAtomicLocked();
            }
        }
    }

    private void LoadFromDisk()
    {
        EnsureDirectory();
        if (!File.Exists(_storePath))
        {
            return;
        }

        int loaded = 0;
        int active = 0;
        foreach (string line in File.ReadLines(_storePath, Encoding.UTF8))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            try
            {
                StoredMemoryRecord? rec = JsonSerializer.Deserialize<StoredMemoryRecord>(line, JsonLineOpts);
                if (rec == null || string.IsNullOrWhiteSpace(rec.Content)) continue;

                rec.Entities ??= [];
                rec.Breadcrumbs ??= [];
                rec.Metadata ??= new Dictionary<string, string>(StringComparer.Ordinal);

                _records.Add(rec);
                _recordById[rec.Id] = rec;
                loaded++;

                bool isDream = string.Equals(rec.Kind, "dream", StringComparison.OrdinalIgnoreCase);
                if (isDream || !rec.Consolidated)
                {
                    Engine.StoreTrace(ToEpisodicTrace(rec));
                    active++;
                }
            }
            catch (JsonException)
            {
                // Skip malformed partial lines safely
            }
        }

        Console.WriteLine($"[memex-store] Loaded {loaded} records ({active} active in MemExEngine) from {_storePath}");
        Console.Out.Flush();
    }

    private void EnsureDirectory()
    {
        string? dir = Path.GetDirectoryName(_storePath);
        if (!string.IsNullOrWhiteSpace(dir))
        {
            Directory.CreateDirectory(dir);
        }
    }

    private void AppendSingleLocked(StoredMemoryRecord record)
    {
        EnsureDirectory();
        string line = JsonSerializer.Serialize(record, JsonLineOpts) + "\n";
        File.AppendAllText(_storePath, line, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
    }

    private void SaveAllAtomicLocked()
    {
        EnsureDirectory();
        string tmpPath = _storePath + ".tmp";
        var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
        using (var writer = new StreamWriter(tmpPath, append: false, encoding: utf8NoBom))
        {
            foreach (var rec in _records)
            {
                writer.WriteLine(JsonSerializer.Serialize(rec, JsonLineOpts));
            }
        }
        File.Move(tmpPath, _storePath, overwrite: true);
    }

    private static EpisodicTrace ToEpisodicTrace(StoredMemoryRecord rec)
    {
        return new EpisodicTrace
        {
            Id = rec.Id,
            Content = rec.Content,
            TimestampUs = rec.TimestampUs,
            Entities = new List<string>(rec.Entities),
            Breadcrumbs = new List<string>(rec.Breadcrumbs),
            BaseImportance = float.IsFinite(rec.BaseImportance) ? Math.Clamp(rec.BaseImportance, 0.1f, 5.0f) : 1.5f,
            Metadata = new Dictionary<string, string>(rec.Metadata, StringComparer.Ordinal)
        };
    }

    private static bool IsGlobalPreference(EpisodicTrace trace)
    {
        foreach (string b in trace.Breadcrumbs)
        {
            if (b.Equals("GlobalPreference", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    private static void FindDomainOverlaps(
        EpisodicTrace trace,
        HashSet<string> queryEntitySet,
        HashSet<string> queryKeywordSet,
        out List<string> matchedEntities,
        out List<string> matchedKeywords)
    {
        matchedEntities = [];
        matchedKeywords = [];

        var traceEntities = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string e in trace.Entities)
        {
            AddNormalizedEntityVariants(e, traceEntities);
        }
        foreach (string e in ExtractEntities(trace.Content))
        {
            AddNormalizedEntityVariants(e, traceEntities);
        }

        var matchedEntSeen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string qe in queryEntitySet)
        {
            if (GenericMetaEntities.Contains(qe) || StopWords.Contains(qe)) continue;
            if (traceEntities.Contains(qe) && matchedEntSeen.Add(qe))
            {
                matchedEntities.Add(qe);
                continue;
            }
            // Prefix/compound match for strong project stems >= 4 chars (e.g. "curl" <-> "CurlClone", "strix" <-> "strix-serve")
            if (qe.Length >= 4)
            {
                foreach (string te in traceEntities)
                {
                    if (GenericMetaEntities.Contains(te) || StopWords.Contains(te)) continue;
                    if (te.Length >= 4 &&
                        (te.StartsWith(qe, StringComparison.OrdinalIgnoreCase) ||
                         qe.StartsWith(te, StringComparison.OrdinalIgnoreCase)))
                    {
                        if (matchedEntSeen.Add(te)) matchedEntities.Add(te);
                        break;
                    }
                }
            }
        }

        var traceKeywords = ExtractSignificantTokens(trace.Content);
        foreach (string b in trace.Breadcrumbs)
        {
            foreach (string bt in ExtractSignificantTokens(b)) traceKeywords.Add(bt);
        }

        foreach (string qk in queryKeywordSet)
        {
            if (traceKeywords.Contains(qk) && !matchedEntSeen.Contains(qk))
            {
                matchedKeywords.Add(qk);
            }
        }
    }

    private static void AddNormalizedEntityVariants(string raw, HashSet<string> dest)
    {
        if (string.IsNullOrWhiteSpace(raw)) return;
        string trimmed = raw.Trim();
        if (trimmed.Length < 2 || GenericMetaEntities.Contains(trimmed) || StopWords.Contains(trimmed)) return;
        dest.Add(trimmed);

        // Normalize .NET / dotnet / net10.0 family aliases
        if (trimmed.Contains(".net", StringComparison.OrdinalIgnoreCase) ||
            trimmed.Equals("dotnet", StringComparison.OrdinalIgnoreCase) ||
            trimmed.StartsWith("net10", StringComparison.OrdinalIgnoreCase) ||
            trimmed.StartsWith("net9", StringComparison.OrdinalIgnoreCase) ||
            trimmed.StartsWith("net8", StringComparison.OrdinalIgnoreCase))
        {
            dest.Add(".net");
            dest.Add("dotnet");
        }

        // Split multi-word entity tags like "Fedora 45" or "AMD Radeon 890M" so individual domain words also match
        if (trimmed.Contains(' '))
        {
            foreach (string part in trimmed.Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                string p = part.Trim('.', ',', ':', ';', '(', ')');
                if (p.Length >= 2 && !GenericMetaEntities.Contains(p) && !StopWords.Contains(p) &&
                    (ShortDomainKeywords.Contains(p) || p.Length >= 4))
                {
                    dest.Add(p);
                }
            }
        }
    }

    private static float ComputeCosineIfCompatible(float[] queryVec, float[]? traceVec)
    {
        if (traceVec == null || traceVec.Length != queryVec.Length || traceVec.Length == 0)
        {
            return 0f;
        }

        double dot = 0.0, normQ = 0.0, normT = 0.0;
        for (int i = 0; i < queryVec.Length; i++)
        {
            double q = queryVec[i];
            double t = traceVec[i];
            dot += q * t;
            normQ += q * q;
            normT += t * t;
        }

        if (normQ <= 1e-12 || normT <= 1e-12) return 0f;
        return (float)(dot / (Math.Sqrt(normQ) * Math.Sqrt(normT)));
    }

    public static bool IsTrivialPrompt(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return true;
        string trimmed = text.Trim().TrimEnd('!', '?', '.', ',');
        if (trimmed.Length < 4) return true;
        return TrivialPings.Contains(trimmed);
    }

    public static List<string> ExtractEntities(string? text)
    {
        var entities = new List<string>();
        if (string.IsNullOrWhiteSpace(text)) return entities;

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void TryAdd(string val)
        {
            string clean = val.Trim(',', ':', ';', '(', ')', '[', ']', '"', '\'', '`', '?', '!');
            while (clean.EndsWith('.')) clean = clean[..^1];
            if (clean.Length < 2 || clean.Length > 64) return;
            if (StopWords.Contains(clean) || GenericMetaEntities.Contains(clean)) return;
            if (seen.Add(clean))
            {
                entities.Add(clean);
            }
        }

        // 1. Structured domain entities: IPs, C#/C++/.NET/net10.0, file paths, dotted/hyphenated/PascalCase/snake_case IDs
        foreach (Match m in EntityRegex().Matches(text))
        {
            TryAdd(m.Value);
            if (m.Value.Contains(".net", StringComparison.OrdinalIgnoreCase) ||
                m.Value.StartsWith("net10", StringComparison.OrdinalIgnoreCase) ||
                m.Value.Equals("dotnet", StringComparison.OrdinalIgnoreCase))
            {
                TryAdd(".net");
                TryAdd("dotnet");
            }
            if (entities.Count >= 20) return entities;
        }

        // 2. Short domain keywords (c#, gpu, os, curl, sql, etc.) and specific tech words
        foreach (Match m in ShortTokenRegex().Matches(text))
        {
            string tok = m.Value;
            if (ShortDomainKeywords.Contains(tok))
            {
                TryAdd(tok);
                if (entities.Count >= 20) return entities;
            }
        }

        // 3. Fallback: significant non-stopword domain words (e.g. "fedora", "vulkan", "sqlite", "console", "postman")
        if (entities.Count < 10)
        {
            foreach (string tok in ExtractSignificantTokens(text))
            {
                if (!GenericMetaEntities.Contains(tok))
                {
                    TryAdd(tok);
                    if (entities.Count >= 16) break;
                }
            }
        }

        return entities;
    }

    private static HashSet<string> ExtractSignificantTokens(string text)
    {
        var tokens = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrWhiteSpace(text)) return tokens;

        foreach (Match m in WordRegex().Matches(text))
        {
            string w = m.Value;
            if ((w.Length >= 4 || ShortDomainKeywords.Contains(w)) && !StopWords.Contains(w))
            {
                tokens.Add(w.ToLowerInvariant());
            }
        }
        foreach (Match m in ShortTokenRegex().Matches(text))
        {
            string w = m.Value;
            if (ShortDomainKeywords.Contains(w))
            {
                tokens.Add(w.ToLowerInvariant());
            }
        }
        return tokens;
    }

    private static float ScoreTurnImportance(string user, string assistant, string toolSummary, bool hasTools)
    {
        float score = 1.5f;
        string combined = user + " " + assistant + " " + toolSummary;

        if (hasTools) score += 0.5f;
        if (combined.Contains("error", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("exception", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("failed", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("fixed", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("bug", StringComparison.OrdinalIgnoreCase))
        {
            score += 0.7f;
        }
        if (user.Contains("always", StringComparison.OrdinalIgnoreCase) ||
            user.Contains("prefer", StringComparison.OrdinalIgnoreCase) ||
            user.Contains("remember", StringComparison.OrdinalIgnoreCase) ||
            user.Contains("never", StringComparison.OrdinalIgnoreCase) ||
            user.Contains("convention", StringComparison.OrdinalIgnoreCase) ||
            user.Contains("architecture", StringComparison.OrdinalIgnoreCase))
        {
            score += 0.6f;
        }

        return Math.Clamp(score, 1.0f, 3.5f);
    }

    private static string ClassifyCategory(string user, string assistant, string toolSummary, bool hasTools)
    {
        string combined = user + " " + assistant + " " + toolSummary;
        if (combined.Contains("error", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("exception", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("fix", StringComparison.OrdinalIgnoreCase))
        {
            return "DebugFix";
        }
        if (user.Contains("prefer", StringComparison.OrdinalIgnoreCase) ||
            user.Contains("always", StringComparison.OrdinalIgnoreCase) ||
            user.Contains("remember", StringComparison.OrdinalIgnoreCase))
        {
            return "Preference";
        }
        return hasTools ? "CodingTask" : "Conversation";
    }

    public static string StripThinkBlocks(string text)
        => StreamingToolCallSanitizer.StripThinkBlocks(text);

    private static string NormalizeWhitespace(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return string.Empty;
        return MultiWhitespaceRegex().Replace(text, " ").Trim();
    }

    private static string NormalizeForDedup(string text)
    {
        return MultiWhitespaceRegex().Replace(text.Trim().ToLowerInvariant(), " ");
    }

    private static string Truncate(string text, int maxChars)
    {
        if (text.Length <= maxChars) return text;
        return text[..(maxChars - 3)] + "...";
    }

    private static string ComputeFingerprint(string input)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(input));
        return Convert.ToHexStringLower(hash.AsSpan(0, 12));
    }

    public void Dispose()
    {
        Engine.Dispose();
        _similarityEmbedder.Dispose();
    }

    [GeneratedRegex(@"(?:\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?\b|[A-Za-z0-9_.\-/\\]+\.(?:cs|csproj|cpp|h|hpp|comp|py|json|jsonl|gguf|md|sh|ps1|yaml|yml|sql|db|ts|js|rs|go)|\.NET(?:\s*\d+(?:\.\d+)?)?|\bnet\d+\.\d+\b|\bdotnet\b|\bC#|\bF#|\bC\+\+|[A-Z][a-zA-Z0-9]+(?:\.[A-Z][a-zA-Z0-9]+)+|[A-Z][a-z]+[A-Z][a-zA-Z0-9]*|[a-zA-Z0-9]+(?:_[a-zA-Z0-9]+)+|[a-zA-Z]+-[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*|\b[A-Z]{2,}[0-9]*(?:-[A-Z0-9]+)*\b)")]
    private static partial Regex EntityRegex();

    [GeneratedRegex(@"(?:\.net\b|[A-Za-z][#+]{1,2}|\b[A-Za-z0-9]{2,8}\b)", RegexOptions.IgnoreCase)]
    private static partial Regex ShortTokenRegex();

    [GeneratedRegex(@"[A-Za-z][A-Za-z0-9_\-]{3,}")]
    private static partial Regex WordRegex();

    [GeneratedRegex(@"\s+")]
    private static partial Regex MultiWhitespaceRegex();
}
