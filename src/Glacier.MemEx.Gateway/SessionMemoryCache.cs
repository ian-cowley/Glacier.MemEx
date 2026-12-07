using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;

namespace Glacier.MemEx.Gateway;

public sealed record ExtractedSessionInfo(
    string SessionKey,
    string SystemText,
    string FirstUserText,
    string LatestUserText,
    string RecentToolSummary,
    IReadOnlyList<string> RecentToolOutputs,
    int TurnCount,
    string SystemHash = "",
    bool HasCompactionMarker = false);

public sealed record FrozenRecallResult(
    RecallPayload Payload,
    bool CacheHit,
    int ActiveCachedSessions,
    string RootSessionKey = "",
    int Epoch = 1,
    bool EpochLinked = false)
{
    public string FrozenContext => Payload.FormattedContext;
}

public sealed class SessionMemoryCache
{
    private sealed class SessionEntry
    {
        public required string SessionKey { get; init; }
        public required string RootSessionKey { get; init; }
        public required string SystemHash { get; init; }
        public required int Epoch { get; init; }
        public required RecallPayload FrozenPayload { get; init; }
        public DateTimeOffset CreatedUtc { get; init; }
        public DateTimeOffset LastAccessUtc { get; set; }
        public int TurnHits { get; set; } = 1;
    }

    private readonly int _capacity;
    private readonly TimeSpan _epochLinkWindow;
    private readonly object _lock = new();
    private readonly Dictionary<string, LinkedListNode<SessionEntry>> _map = new(StringComparer.Ordinal);
    private readonly LinkedList<SessionEntry> _lru = new();
    private readonly Dictionary<string, int> _maxEpochByRoot = new(StringComparer.Ordinal);
    private long _linkedEpochsCount;

    public SessionMemoryCache(int capacity = 64, TimeSpan? epochLinkWindow = null)
    {
        _capacity = Math.Max(4, capacity);
        _epochLinkWindow = epochLinkWindow ?? TimeSpan.FromMinutes(30);
    }

    public int ActiveSessionCount
    {
        get
        {
            lock (_lock)
            {
                return _map.Count;
            }
        }
    }

    public long LinkedEpochsCount => Volatile.Read(ref _linkedEpochsCount);

    public static ExtractedSessionInfo ExtractSessionInfo(JsonArray messages)
    {
        var systemParts = new List<string>();
        string firstUserText = string.Empty;
        string latestUserText = string.Empty;
        var recentTools = new List<string>();
        var recentToolOutputsFull = new List<string>();
        int turnCount = 0;
        int nonSystemSeen = 0;
        bool hasCompactionMarker = false;

        foreach (JsonNode? node in messages)
        {
            if (node is not JsonObject msgObj) continue;
            string role = msgObj["role"]?.GetValue<string>() ?? string.Empty;
            string content = ExtractContentText(msgObj["content"]);

            if (role.Equals("system", StringComparison.OrdinalIgnoreCase) ||
                role.Equals("developer", StringComparison.OrdinalIgnoreCase))
            {
                if (!string.IsNullOrWhiteSpace(content))
                {
                    systemParts.Add(content);
                }
            }
            else if (role.Equals("user", StringComparison.OrdinalIgnoreCase))
            {
                nonSystemSeen++;
                turnCount++;
                if (turnCount == 1)
                {
                    firstUserText = content;
                }
                latestUserText = content;

                if (!hasCompactionMarker && nonSystemSeen <= 3 && ContainsCompactionMarker(content))
                {
                    hasCompactionMarker = true;
                }
            }
            else if (role.Equals("assistant", StringComparison.OrdinalIgnoreCase))
            {
                nonSystemSeen++;
                if (!hasCompactionMarker && nonSystemSeen <= 3 && ContainsCompactionMarker(content))
                {
                    hasCompactionMarker = true;
                }

                // Reset tool outputs once the assistant has replied so only NEW tool results since last assistant turn are counted
                recentTools.Clear();
                recentToolOutputsFull.Clear();
            }
            else if (role.Equals("tool", StringComparison.OrdinalIgnoreCase))
            {
                nonSystemSeen++;
                if (!string.IsNullOrWhiteSpace(content))
                {
                    string snippet = content.Length > 180 ? content[..180] : content;
                    recentTools.Add(snippet);
                    recentToolOutputsFull.Add(content.Length > 2048 ? content[..2048] : content);
                }
            }
        }

        string systemText = string.Join("\n", systemParts);
        string systemHash = string.IsNullOrWhiteSpace(systemText)
            ? string.Empty
            : Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(systemText)));
        string keyMaterial = systemText + "\0" + firstUserText;
        string sessionKey = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(keyMaterial)));
        string toolSummary = recentTools.Count > 0 ? string.Join(" ; ", recentTools.TakeLast(2)) : string.Empty;

        return new ExtractedSessionInfo(
            SessionKey: sessionKey,
            SystemText: systemText,
            FirstUserText: firstUserText,
            LatestUserText: latestUserText,
            RecentToolSummary: toolSummary,
            RecentToolOutputs: recentToolOutputsFull,
            TurnCount: Math.Max(1, turnCount),
            SystemHash: systemHash,
            HasCompactionMarker: hasCompactionMarker);
    }

    /// <summary>
    /// Detects OpenCode compaction checkpoint tags (<c>&lt;conversation-checkpoint&gt;</c> or standalone <c>&lt;summary&gt;</c>)
    /// while ignoring C# XML documentation comments (<c>/// &lt;summary&gt;</c>).
    /// </summary>
    internal static bool ContainsCompactionMarker(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return false;
        }

        if (text.Contains("<conversation-checkpoint>", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        int idx = 0;
        while ((idx = text.IndexOf("<summary>", idx, StringComparison.OrdinalIgnoreCase)) >= 0)
        {
            int lineStart = text.LastIndexOf('\n', idx);
            string linePrefix = lineStart >= 0 ? text[(lineStart + 1)..idx] : text[..idx];
            if (!linePrefix.Contains("///", StringComparison.Ordinal))
            {
                return true;
            }
            idx += "<summary>".Length;
        }

        return false;
    }

    public Task<FrozenRecallResult> GetOrFreezeRecallAsync(
        string sessionKey,
        string firstUserText,
        Func<string, CancellationToken, Task<RecallPayload>> recallFactory,
        CancellationToken cancellationToken = default)
    {
        var minimal = new ExtractedSessionInfo(
            SessionKey: sessionKey,
            SystemText: string.Empty,
            FirstUserText: firstUserText,
            LatestUserText: firstUserText,
            RecentToolSummary: string.Empty,
            RecentToolOutputs: [],
            TurnCount: 1,
            SystemHash: string.Empty,
            HasCompactionMarker: false);

        return GetOrFreezeRecallAsync(minimal, recallFactory, nowUtc: null, cancellationToken);
    }

    public async Task<FrozenRecallResult> GetOrFreezeRecallAsync(
        ExtractedSessionInfo sessionInfo,
        Func<string, CancellationToken, Task<RecallPayload>> recallFactory,
        DateTimeOffset? nowUtc = null,
        CancellationToken cancellationToken = default)
    {
        DateTimeOffset now = nowUtc ?? DateTimeOffset.UtcNow;
        string sessionKey = sessionInfo.SessionKey;

        lock (_lock)
        {
            if (_map.TryGetValue(sessionKey, out LinkedListNode<SessionEntry>? node))
            {
                node.Value.LastAccessUtc = now;
                node.Value.TurnHits++;
                _lru.Remove(node);
                _lru.AddFirst(node);
                return new FrozenRecallResult(
                    Payload: node.Value.FrozenPayload,
                    CacheHit: true,
                    ActiveCachedSessions: _map.Count,
                    RootSessionKey: node.Value.RootSessionKey,
                    Epoch: node.Value.Epoch,
                    EpochLinked: node.Value.Epoch > 1);
            }

            // Safe Compaction Epoch Linking:
            // Link ONLY when BOTH (a) non-empty systemHash matches an active session seen within <= _epochLinkWindow,
            // AND (b) incoming messages carry a verified compaction checkpoint/summary marker.
            if (sessionInfo.HasCompactionMarker && !string.IsNullOrEmpty(sessionInfo.SystemHash))
            {
                SessionEntry? parent = FindRecentActiveParentLocked(sessionInfo.SystemHash, now);
                if (parent != null)
                {
                    int nextEpoch = _maxEpochByRoot.TryGetValue(parent.RootSessionKey, out int currentMax)
                        ? currentMax + 1
                        : parent.Epoch + 1;
                    _maxEpochByRoot[parent.RootSessionKey] = nextEpoch;

                    var linkedEntry = new SessionEntry
                    {
                        SessionKey = sessionKey,
                        RootSessionKey = parent.RootSessionKey,
                        SystemHash = sessionInfo.SystemHash,
                        Epoch = nextEpoch,
                        FrozenPayload = parent.FrozenPayload,
                        CreatedUtc = now,
                        LastAccessUtc = now
                    };
                    AddEntryLocked(linkedEntry);
                    Interlocked.Increment(ref _linkedEpochsCount);

                    return new FrozenRecallResult(
                        Payload: linkedEntry.FrozenPayload,
                        CacheHit: true,
                        ActiveCachedSessions: _map.Count,
                        RootSessionKey: linkedEntry.RootSessionKey,
                        Epoch: linkedEntry.Epoch,
                        EpochLinked: true);
                }
            }
        }

        // Turn 1 for this fresh root sessionKey: query MemEx ONCE and freeze the exact recalled block
        RecallPayload recalled = await recallFactory(sessionInfo.FirstUserText, cancellationToken).ConfigureAwait(false);

        lock (_lock)
        {
            if (_map.TryGetValue(sessionKey, out LinkedListNode<SessionEntry>? existing))
            {
                existing.Value.LastAccessUtc = now;
                existing.Value.TurnHits++;
                _lru.Remove(existing);
                _lru.AddFirst(existing);
                return new FrozenRecallResult(
                    Payload: existing.Value.FrozenPayload,
                    CacheHit: true,
                    ActiveCachedSessions: _map.Count,
                    RootSessionKey: existing.Value.RootSessionKey,
                    Epoch: existing.Value.Epoch,
                    EpochLinked: existing.Value.Epoch > 1);
            }

            var entry = new SessionEntry
            {
                SessionKey = sessionKey,
                RootSessionKey = sessionKey,
                SystemHash = sessionInfo.SystemHash,
                Epoch = 1,
                FrozenPayload = recalled,
                CreatedUtc = now,
                LastAccessUtc = now
            };
            _maxEpochByRoot[sessionKey] = 1;
            AddEntryLocked(entry);

            return new FrozenRecallResult(
                Payload: recalled,
                CacheHit: false,
                ActiveCachedSessions: _map.Count,
                RootSessionKey: entry.RootSessionKey,
                Epoch: 1,
                EpochLinked: false);
        }
    }

    private SessionEntry? FindRecentActiveParentLocked(string systemHash, DateTimeOffset now)
    {
        for (LinkedListNode<SessionEntry>? cur = _lru.First; cur != null; cur = cur.Next)
        {
            SessionEntry candidate = cur.Value;
            if (!string.Equals(candidate.SystemHash, systemHash, StringComparison.Ordinal))
            {
                continue;
            }

            TimeSpan age = now - candidate.LastAccessUtc;
            if (age >= TimeSpan.Zero && age <= _epochLinkWindow)
            {
                return candidate;
            }
        }

        return null;
    }

    private void AddEntryLocked(SessionEntry entry)
    {
        var newNode = new LinkedListNode<SessionEntry>(entry);
        _lru.AddFirst(newNode);
        _map[entry.SessionKey] = newNode;

        while (_map.Count > _capacity && _lru.Last is { } tail)
        {
            _map.Remove(tail.Value.SessionKey);
            _lru.RemoveLast();
        }
    }

    /// <summary>
    /// Deterministically injects the frozen Turn-1 recalled memory block into the exact same
    /// prefix position on every turn 1..N (appended to first system/developer message, or
    /// prepended to first user message if no system message exists).
    /// Supports both string and OpenAI array-of-parts content formats.
    /// </summary>
    public static bool InjectFrozenMemory(JsonArray messages, string frozenContext)
    {
        if (string.IsNullOrWhiteSpace(frozenContext) || messages.Count == 0)
        {
            return false;
        }

        // 1. Prefer appending to the first system/developer message
        foreach (JsonNode? node in messages)
        {
            if (node is not JsonObject msgObj) continue;
            string role = msgObj["role"]?.GetValue<string>() ?? string.Empty;
            if (role.Equals("system", StringComparison.OrdinalIgnoreCase) ||
                role.Equals("developer", StringComparison.OrdinalIgnoreCase))
            {
                return AppendToContent(msgObj, "\n\n" + frozenContext);
            }
        }

        // 2. Otherwise prepend to the first user message
        foreach (JsonNode? node in messages)
        {
            if (node is not JsonObject msgObj) continue;
            string role = msgObj["role"]?.GetValue<string>() ?? string.Empty;
            if (role.Equals("user", StringComparison.OrdinalIgnoreCase))
            {
                return PrependToContent(msgObj, frozenContext + "\n\n");
            }
        }

        return false;
    }

    private static bool AppendToContent(JsonObject msgObj, string suffix)
    {
        JsonNode? contentNode = msgObj["content"];
        if (contentNode is JsonValue val && val.TryGetValue<string>(out string? str))
        {
            msgObj["content"] = str + suffix;
            return true;
        }

        if (contentNode is JsonArray arr)
        {
            // Append to the last text part if present so prefix tokenization stays compact, else add a text part
            for (int i = arr.Count - 1; i >= 0; i--)
            {
                if (arr[i] is JsonObject part &&
                    string.Equals(part["type"]?.GetValue<string>(), "text", StringComparison.OrdinalIgnoreCase) &&
                    part["text"] is JsonValue tv &&
                    tv.TryGetValue<string>(out string? existing))
                {
                    part["text"] = existing + suffix;
                    return true;
                }
            }

            arr.Add(new JsonObject
            {
                ["type"] = "text",
                ["text"] = suffix.TrimStart()
            });
            return true;
        }

        if (contentNode == null)
        {
            msgObj["content"] = suffix.TrimStart();
            return true;
        }

        return false;
    }

    private static bool PrependToContent(JsonObject msgObj, string prefix)
    {
        JsonNode? contentNode = msgObj["content"];
        if (contentNode is JsonValue val && val.TryGetValue<string>(out string? str))
        {
            msgObj["content"] = prefix + str;
            return true;
        }

        if (contentNode is JsonArray arr)
        {
            for (int i = 0; i < arr.Count; i++)
            {
                if (arr[i] is JsonObject part &&
                    string.Equals(part["type"]?.GetValue<string>(), "text", StringComparison.OrdinalIgnoreCase) &&
                    part["text"] is JsonValue tv &&
                    tv.TryGetValue<string>(out string? existing))
                {
                    part["text"] = prefix + existing;
                    return true;
                }
            }

            arr.Insert(0, new JsonObject
            {
                ["type"] = "text",
                ["text"] = prefix.TrimEnd()
            });
            return true;
        }

        if (contentNode == null)
        {
            msgObj["content"] = prefix.TrimEnd();
            return true;
        }

        return false;
    }

    public static string ExtractContentText(JsonNode? contentNode)
    {
        if (contentNode == null) return string.Empty;

        if (contentNode is JsonValue val && val.TryGetValue<string>(out string? str))
        {
            return str;
        }

        if (contentNode is JsonArray arr)
        {
            var sb = new StringBuilder();
            foreach (JsonNode? item in arr)
            {
                if (item is JsonObject obj &&
                    obj["text"] is JsonValue tv &&
                    tv.TryGetValue<string>(out string? text))
                {
                    if (sb.Length > 0) sb.Append('\n');
                    sb.Append(text);
                }
            }
            return sb.ToString();
        }

        return string.Empty;
    }
}
