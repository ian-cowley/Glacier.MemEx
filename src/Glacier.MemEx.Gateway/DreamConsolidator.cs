using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Glacier.MemEx.Gateway;

public sealed record DreamCycleResult(
    bool Ran,
    string Reason,
    int SourceTracesConsolidated,
    int DreamsCreated,
    long DurationMs,
    IReadOnlyList<StoredMemoryRecord> CreatedDreams);

public sealed class DreamConsolidator : BackgroundService
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        PropertyNameCaseInsensitive = true
    };

    private readonly MemExStore _store;
    private readonly MemExMetrics _metrics;
    private readonly HttpClient _upstreamHttp;
    private readonly string _upstreamChatUrl;
    private readonly TimeSpan _idleThreshold;
    private readonly SemaphoreSlim _dreamLock = new(1, 1);

    private long _lastUserActivityTicks = DateTimeOffset.UtcNow.UtcTicks;
    private long _lastDreamTicks = 0;
    private int _activeUserRequests = 0;
    private int _totalDreamCycles = 0;
    private int _totalDreamsCreated = 0;
    private int _isDreaming = 0;

    public DreamConsolidator(
        MemExStore store,
        MemExMetrics metrics,
        HttpClient upstreamHttp,
        string upstreamBaseUrl,
        int dreamIdleSeconds)
    {
        _store = store;
        _metrics = metrics;
        _upstreamHttp = upstreamHttp;
        _upstreamChatUrl = upstreamBaseUrl.TrimEnd('/') + "/v1/chat/completions";
        _idleThreshold = TimeSpan.FromSeconds(Math.Max(15, dreamIdleSeconds));
    }

    public DateTimeOffset LastUserActivityUtc => new(Interlocked.Read(ref _lastUserActivityTicks), TimeSpan.Zero);

    public DateTimeOffset? LastDreamUtc
    {
        get
        {
            long ticks = Interlocked.Read(ref _lastDreamTicks);
            return ticks > 0 ? new DateTimeOffset(ticks, TimeSpan.Zero) : null;
        }
    }

    public double IdleSeconds => Math.Max(0.0, (DateTimeOffset.UtcNow - LastUserActivityUtc).TotalSeconds);

    public int TotalDreamCycles => Volatile.Read(ref _totalDreamCycles);

    public int TotalDreamsCreated => Volatile.Read(ref _totalDreamsCreated);

    public bool IsDreaming => Volatile.Read(ref _isDreaming) != 0;

    public int ActiveUserRequests => Volatile.Read(ref _activeUserRequests);

    public TimeSpan IdleThreshold => _idleThreshold;

    public void BeginUserRequest()
    {
        Interlocked.Increment(ref _activeUserRequests);
        Interlocked.Exchange(ref _lastUserActivityTicks, DateTimeOffset.UtcNow.UtcTicks);
    }

    public void EndUserRequest()
    {
        Interlocked.Exchange(ref _lastUserActivityTicks, DateTimeOffset.UtcNow.UtcTicks);
        Interlocked.Decrement(ref _activeUserRequests);
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromSeconds(15));
        try
        {
            while (await timer.WaitForNextTickAsync(stoppingToken).ConfigureAwait(false))
            {
                if (Volatile.Read(ref _activeUserRequests) > 0) continue;
                if (Volatile.Read(ref _isDreaming) != 0) continue;
                if (IdleSeconds < _idleThreshold.TotalSeconds) continue;
                if (_store.UnconsolidatedRawCount < 2) continue;

                try
                {
                    await RunDreamCycleAsync(manualTrigger: false, stoppingToken).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (stoppingToken.IsCancellationRequested)
                {
                    break;
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[memex-dream] Idle dream cycle error: {ex.Message}");
                    Console.Out.Flush();
                }
            }
        }
        catch (OperationCanceledException)
        {
            // Clean shutdown
        }
    }

    public async Task<DreamCycleResult> RunDreamCycleAsync(bool manualTrigger, CancellationToken cancellationToken)
    {
        if (!await _dreamLock.WaitAsync(manualTrigger ? TimeSpan.FromSeconds(5) : TimeSpan.Zero, cancellationToken).ConfigureAwait(false))
        {
            return new DreamCycleResult(false, "dream_already_in_progress", 0, 0, 0, []);
        }

        Interlocked.Exchange(ref _isDreaming, 1);
        var sw = Stopwatch.StartNew();
        try
        {
            IReadOnlyList<StoredMemoryRecord> candidates = _store.GetUnconsolidatedCandidatesByInformationGain(maxCount: 32);
            int minNeeded = manualTrigger ? 1 : 2;
            if (candidates.Count < minNeeded)
            {
                return new DreamCycleResult(false, $"insufficient_unconsolidated_traces ({candidates.Count} < {minNeeded})", 0, 0, sw.ElapsedMilliseconds, []);
            }

            IReadOnlyList<StoredMemoryRecord> existingDreams = _store.GetExistingDreams();
            string prompt = BuildConsolidationPrompt(candidates, existingDreams);

            var payload = new JsonObject
            {
                ["model"] = "qwen4-35b-a3b",
                ["stream"] = false,
                ["temperature"] = 0.2,
                ["max_tokens"] = 1024,
                ["messages"] = new JsonArray
                {
                    new JsonObject
                    {
                        ["role"] = "system",
                        ["content"] = "You are a sleep-consolidation memory distiller for an engineering coding assistant. " +
                                      "Distill raw session traces into concise, durable, deduplicated engineering facts, user preferences, architectural decisions, and bug-fix lessons. " +
                                      "Return ONLY a valid JSON array of objects with schema: " +
                                      "[{\"content\":\"...\",\"entities\":[\"...\"],\"breadcrumbs\":[\"Topic\",\"Subtopic\"],\"importance\":4.0}]. " +
                                      "Keep each content item 1-2 crisp sentences. Importance must be between 3.5 and 4.5. Output no markdown prose outside the JSON array."
                    },
                    new JsonObject
                    {
                        ["role"] = "user",
                        ["content"] = prompt
                    }
                }
            };

            using var req = new HttpRequestMessage(HttpMethod.Post, _upstreamChatUrl)
            {
                Content = new StringContent(payload.ToJsonString(JsonOpts), Encoding.UTF8, "application/json")
            };

            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(120));

            using HttpResponseMessage resp = await _upstreamHttp.SendAsync(req, HttpCompletionOption.ResponseContentRead, timeoutCts.Token).ConfigureAwait(false);
            string respBody = await resp.Content.ReadAsStringAsync(timeoutCts.Token).ConfigureAwait(false);

            if (!resp.IsSuccessStatusCode)
            {
                Console.WriteLine($"[memex-dream] Upstream returned {(int)resp.StatusCode}: {respBody}");
                Console.Out.Flush();
                return new DreamCycleResult(false, $"upstream_http_{(int)resp.StatusCode}", 0, 0, sw.ElapsedMilliseconds, []);
            }

            string llmText = ExtractAssistantContent(respBody);
            List<DreamCandidateInput> parsedDreams = ParseDreamOutputs(llmText);

            if (parsedDreams.Count == 0)
            {
                Console.WriteLine($"[memex-dream] No valid dream memories parsed from upstream response ({llmText.Length} chars).");
                Console.Out.Flush();
                return new DreamCycleResult(false, "no_dreams_parsed", 0, 0, sw.ElapsedMilliseconds, []);
            }

            List<string> sourceIds = candidates.Select(c => c.Id).ToList();
            IReadOnlyList<StoredMemoryRecord> created = await _store.CommitDreamsAsync(parsedDreams, sourceIds, cancellationToken).ConfigureAwait(false);

            // Gently decay/prune chronically low-utility memories during Sleep Consolidation
            int decayedLowUtil = _store.DecayLowUtilityMemories(_metrics.GetSuppressedLowUtilityMemoryIds());

            int cycleNum = Interlocked.Increment(ref _totalDreamCycles);
            Interlocked.Add(ref _totalDreamsCreated, created.Count);
            Interlocked.Exchange(ref _lastDreamTicks, DateTimeOffset.UtcNow.UtcTicks);

            sw.Stop();
            Console.WriteLine(
                $"[memex-dream] cycle#{cycleNum} trigger={(manualTrigger ? "manual" : "idle")} " +
                $"consolidated={sourceIds.Count} raw -> {created.Count} dreams, decayed_low_util={decayedLowUtil} ({sw.ElapsedMilliseconds}ms)");
            Console.Out.Flush();

            return new DreamCycleResult(
                Ran: true,
                Reason: "ok",
                SourceTracesConsolidated: sourceIds.Count,
                DreamsCreated: created.Count,
                DurationMs: sw.ElapsedMilliseconds,
                CreatedDreams: created);
        }
        finally
        {
            Interlocked.Exchange(ref _isDreaming, 0);
            _dreamLock.Release();
        }
    }

    private static string BuildConsolidationPrompt(
        IReadOnlyList<StoredMemoryRecord> candidates,
        IReadOnlyList<StoredMemoryRecord> existingDreams)
    {
        var sb = new StringBuilder(2048);

        if (existingDreams.Count > 0)
        {
            sb.AppendLine("Existing consolidated memories (DO NOT duplicate these):");
            foreach (var d in existingDreams.TakeLast(15))
            {
                sb.Append("- ").AppendLine(d.Content);
            }
            sb.AppendLine();
        }

        sb.AppendLine("Raw episodic traces to consolidate:");
        for (int i = 0; i < candidates.Count; i++)
        {
            var c = candidates[i];
            string ents = c.Entities.Count > 0 ? $" [entities: {string.Join(", ", c.Entities.Take(8))}]" : "";
            sb.Append(i + 1).Append(". ").Append(c.Content).AppendLine(ents);
        }

        sb.AppendLine();
        sb.AppendLine("Distill the raw traces into 1 to 6 concise, high-signal, durable memories (JSON array only).");
        return sb.ToString();
    }

    private static string ExtractAssistantContent(string responseJson)
    {
        try
        {
            JsonNode? root = JsonNode.Parse(responseJson);
            JsonNode? msg = (root?["choices"] is JsonArray choices && choices.Count > 0)
                ? choices[0]?["message"]
                : null;
            string? content = msg?["content"]?.GetValue<string>();
            if (!string.IsNullOrWhiteSpace(content))
            {
                return MemExStore.StripThinkBlocks(content);
            }
        }
        catch (JsonException)
        {
        }
        return string.Empty;
    }

    private sealed class DreamJsonDto
    {
        [JsonPropertyName("content")]
        public string? Content { get; set; }

        [JsonPropertyName("entities")]
        public List<string>? Entities { get; set; }

        [JsonPropertyName("breadcrumbs")]
        public List<string>? Breadcrumbs { get; set; }

        [JsonPropertyName("importance")]
        public float? Importance { get; set; }
    }

    private static List<DreamCandidateInput> ParseDreamOutputs(string rawText)
    {
        var results = new List<DreamCandidateInput>();
        if (string.IsNullOrWhiteSpace(rawText)) return results;

        string cleaned = rawText.Trim();

        // Strip markdown code fences if wrapped
        if (cleaned.StartsWith("```", StringComparison.Ordinal))
        {
            int firstNewline = cleaned.IndexOf('\n');
            if (firstNewline >= 0) cleaned = cleaned[(firstNewline + 1)..];
            int lastFence = cleaned.LastIndexOf("```", StringComparison.Ordinal);
            if (lastFence >= 0) cleaned = cleaned[..lastFence];
            cleaned = cleaned.Trim();
        }

        // Try direct JSON array or object containing an array
        string? jsonSlice = ExtractJsonArraySlice(cleaned);
        if (jsonSlice != null)
        {
            try
            {
                List<DreamJsonDto>? dtos = JsonSerializer.Deserialize<List<DreamJsonDto>>(jsonSlice, JsonOpts);
                if (dtos != null)
                {
                    foreach (DreamJsonDto dto in dtos)
                    {
                        if (string.IsNullOrWhiteSpace(dto.Content)) continue;
                        results.Add(new DreamCandidateInput(
                            Content: dto.Content.Trim(),
                            Entities: dto.Entities ?? [],
                            Breadcrumbs: dto.Breadcrumbs ?? ["Engineering"],
                            Importance: dto.Importance is float di && float.IsFinite(di) ? Math.Clamp(di, 3.5f, 4.5f) : 4.0f));
                    }
                    if (results.Count > 0) return results;
                }
            }
            catch (JsonException)
            {
            }
        }

        // Graceful fallback: extract bullet lines if model returned markdown bullets instead of JSON
        foreach (string line in cleaned.Split('\n'))
        {
            string trimmed = line.Trim();
            if (trimmed.StartsWith("- ", StringComparison.Ordinal) || trimmed.StartsWith("* ", StringComparison.Ordinal))
            {
                string body = trimmed[2..].Trim();
                if (body.Length >= 16)
                {
                    results.Add(new DreamCandidateInput(
                        Content: body,
                        Entities: MemExStore.ExtractEntities(body),
                        Breadcrumbs: ["Engineering"],
                        Importance: 3.8f));
                }
            }
        }

        return results.Take(6).ToList();
    }

    private static string? ExtractJsonArraySlice(string text)
    {
        int start = text.IndexOf('[');
        int end = text.LastIndexOf(']');
        if (start >= 0 && end > start)
        {
            return text[start..(end + 1)];
        }
        return null;
    }
}
