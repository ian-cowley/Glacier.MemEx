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
    int TurnCount);

public sealed record FrozenRecallResult(
    RecallPayload Payload,
    bool CacheHit,
    int ActiveCachedSessions)
{
    public string FrozenContext => Payload.FormattedContext;
}

public sealed class SessionMemoryCache
{
    private sealed class SessionEntry
    {
        public required string SessionKey { get; init; }
        public required RecallPayload FrozenPayload { get; init; }
        public DateTimeOffset CreatedUtc { get; init; } = DateTimeOffset.UtcNow;
        public DateTimeOffset LastAccessUtc { get; set; } = DateTimeOffset.UtcNow;
        public int TurnHits { get; set; } = 1;
    }

    private readonly int _capacity;
    private readonly object _lock = new();
    private readonly Dictionary<string, LinkedListNode<SessionEntry>> _map = new(StringComparer.Ordinal);
    private readonly LinkedList<SessionEntry> _lru = new();

    public SessionMemoryCache(int capacity = 64)
    {
        _capacity = Math.Max(4, capacity);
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

    public static ExtractedSessionInfo ExtractSessionInfo(JsonArray messages)
    {
        var systemParts = new List<string>();
        string firstUserText = string.Empty;
        string latestUserText = string.Empty;
        var recentTools = new List<string>();
        var recentToolOutputsFull = new List<string>();
        int turnCount = 0;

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
                turnCount++;
                if (turnCount == 1)
                {
                    firstUserText = content;
                }
                latestUserText = content;
            }
            else if (role.Equals("assistant", StringComparison.OrdinalIgnoreCase))
            {
                // Reset tool outputs once the assistant has replied so only NEW tool results since last assistant turn are counted
                recentTools.Clear();
                recentToolOutputsFull.Clear();
            }
            else if (role.Equals("tool", StringComparison.OrdinalIgnoreCase))
            {
                if (!string.IsNullOrWhiteSpace(content))
                {
                    string snippet = content.Length > 180 ? content[..180] : content;
                    recentTools.Add(snippet);
                    recentToolOutputsFull.Add(content.Length > 2048 ? content[..2048] : content);
                }
            }
        }

        string systemText = string.Join("\n", systemParts);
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
            TurnCount: Math.Max(1, turnCount));
    }

    public async Task<FrozenRecallResult> GetOrFreezeRecallAsync(
        string sessionKey,
        string firstUserText,
        Func<string, CancellationToken, Task<RecallPayload>> recallFactory,
        CancellationToken cancellationToken = default)
    {
        lock (_lock)
        {
            if (_map.TryGetValue(sessionKey, out LinkedListNode<SessionEntry>? node))
            {
                node.Value.LastAccessUtc = DateTimeOffset.UtcNow;
                node.Value.TurnHits++;
                _lru.Remove(node);
                _lru.AddFirst(node);
                return new FrozenRecallResult(node.Value.FrozenPayload, CacheHit: true, ActiveCachedSessions: _map.Count);
            }
        }

        // Turn 1 for this sessionKey: query MemEx ONCE and freeze the exact recalled block
        RecallPayload recalled = await recallFactory(firstUserText, cancellationToken).ConfigureAwait(false);

        lock (_lock)
        {
            if (_map.TryGetValue(sessionKey, out LinkedListNode<SessionEntry>? existing))
            {
                existing.Value.LastAccessUtc = DateTimeOffset.UtcNow;
                existing.Value.TurnHits++;
                _lru.Remove(existing);
                _lru.AddFirst(existing);
                return new FrozenRecallResult(existing.Value.FrozenPayload, CacheHit: true, ActiveCachedSessions: _map.Count);
            }

            var entry = new SessionEntry
            {
                SessionKey = sessionKey,
                FrozenPayload = recalled
            };
            var newNode = new LinkedListNode<SessionEntry>(entry);
            _lru.AddFirst(newNode);
            _map[sessionKey] = newNode;

            while (_map.Count > _capacity && _lru.Last is { } tail)
            {
                _map.Remove(tail.Value.SessionKey);
                _lru.RemoveLast();
            }

            return new FrozenRecallResult(recalled, CacheHit: false, ActiveCachedSessions: _map.Count);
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
