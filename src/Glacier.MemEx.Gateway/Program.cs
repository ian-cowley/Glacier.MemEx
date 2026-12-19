using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using Glacier.MemEx;
using Glacier.MemEx.Gateway;
using Microsoft.AspNetCore.Http.Features;

// Parse CLI arguments cleanly before building WebApplication
string listenHost = GatewaySecurityPolicy.DefaultListenHost;
int listenPort = 8085;
string upstreamUrl = "http://127.0.0.1:8086";
string storePath = "./memex_store.jsonl";
int dreamIdleSec = 300;
int maxRecallTokens = 350;
string? embeddingEndpoint = null;
bool enableSymbolicVerifier = false;
string? verifierPythonPath = null;
int verifierTimeoutMs = 3000;
bool enableNoveltyGating = false;
double dreamMinGain = 0.45;
string? apiKey = Environment.GetEnvironmentVariable(GatewaySecurityPolicy.ApiKeyEnvVar);
bool allowUnauthenticatedLan = false;
var allowedCorsOrigins = new List<string>();

for (int i = 0; i < args.Length; i++)
{
    string a = args[i];
    if (a == "--host" && i + 1 < args.Length) listenHost = args[++i];
    else if (a == "--port" && i + 1 < args.Length && int.TryParse(args[++i], out int p)) listenPort = p;
    else if (a == "--upstream" && i + 1 < args.Length) upstreamUrl = args[++i].TrimEnd('/');
    else if (a == "--store" && i + 1 < args.Length) storePath = args[++i];
    else if (a == "--dream-idle-sec" && i + 1 < args.Length && int.TryParse(args[++i], out int d)) dreamIdleSec = d;
    else if (a == "--max-recall-tokens" && i + 1 < args.Length && int.TryParse(args[++i], out int m)) maxRecallTokens = m;
    else if (a == "--embedding-endpoint" && i + 1 < args.Length) embeddingEndpoint = args[++i];
    else if (a == "--enable-symbolic-verifier") enableSymbolicVerifier = true;
    else if (a == "--verifier-python" && i + 1 < args.Length) verifierPythonPath = args[++i];
    else if (a == "--verifier-timeout-ms" && i + 1 < args.Length && int.TryParse(args[++i], out int vt) && vt > 0) verifierTimeoutMs = vt;
    else if (a == "--enable-novelty-gating") enableNoveltyGating = true;
    else if (a == "--dream-min-gain" && i + 1 < args.Length && double.TryParse(args[++i], NumberStyles.Float, CultureInfo.InvariantCulture, out double dmg) && double.IsFinite(dmg) && dmg >= 0.0) dreamMinGain = dmg;
    else if (a == "--api-key" && i + 1 < args.Length) apiKey = args[++i];
    else if (a == "--allow-unauthenticated-lan") allowUnauthenticatedLan = true;
    else if (a == "--cors-origin" && i + 1 < args.Length) allowedCorsOrigins.Add(args[++i]);
    else if (a is "-h" or "--help")
    {
        Console.WriteLine("Glacier.MemEx.Gateway — Transparent Memory & Idle Sleep Consolidation Gateway");
        Console.WriteLine($"  --host <ip>                  Bind address (default: {GatewaySecurityPolicy.DefaultListenHost})");
        Console.WriteLine("  --port <port>                Listen port (default: 8085)");
        Console.WriteLine("  --upstream <url>             Upstream OpenAI/strix-serve URL (default: http://127.0.0.1:8086)");
        Console.WriteLine("  --store <path>               JSONL persistence file (default: ./memex_store.jsonl)");
        Console.WriteLine("  --dream-idle-sec <sec>       Idle seconds before Sleep Consolidation runs (default: 300)");
        Console.WriteLine("  --max-recall-tokens <N>      Max Turn-1 frozen recall token budget (default: 350)");
        Console.WriteLine("  --embedding-endpoint <url>   Optional NPU/OpenAI embedding endpoint (default: built-in FastHash 384d)");
        Console.WriteLine("  --enable-symbolic-verifier   Enable Pattern B+ cache-preserving fenced-Python fail-open verifier (default: off)");
        Console.WriteLine("  --verifier-python <path>     Python 3 executable for symbolic sandbox (default: auto-detect python3/python)");
        Console.WriteLine("  --verifier-timeout-ms <ms>   Per-execution sandbox timeout in milliseconds (default: 3000)");
        Console.WriteLine("  --enable-novelty-gating      Filter near-duplicate turns on capture via MDL surprisal novelty (default: off)");
        Console.WriteLine("  --dream-min-gain <ratio>     Minimum MDL compression-gain ratio for Sleep Consolidation (default: 0.45; 0 disables)");
        Console.WriteLine($"  --api-key <key>              Require Bearer/X-API-Key auth (or env {GatewaySecurityPolicy.ApiKeyEnvVar})");
        Console.WriteLine("  --allow-unauthenticated-lan  Explicitly permit unauthenticated non-loopback bind");
        Console.WriteLine("  --cors-origin <origin>       Allow explicit CORS origin (repeatable; loopback-only by default)");
        return;
    }
}

if (!GatewaySecurityPolicy.TryResolveBindAddress(listenHost, out IPAddress? bindAddress, out bool listenAnyIp, out string? bindError) || bindAddress is null)
{
    Console.Error.WriteLine($"[SECURITY] {bindError}");
    Environment.ExitCode = 2;
    return;
}

string? securityError = GatewaySecurityPolicy.ValidateStartupSecurity(bindAddress, listenAnyIp, apiKey, allowUnauthenticatedLan);
if (securityError is not null)
{
    Console.Error.WriteLine($"[SECURITY] {securityError}");
    Environment.ExitCode = 2;
    return;
}

var jsonResponseOpts = new JsonSerializerOptions
{
    Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    WriteIndented = false,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    TypeInfoResolver = GatewayJsonContext.Default
};

// Low-latency TCP_NODELAY upstream HTTP client
var socketsHandler = new SocketsHttpHandler
{
    PooledConnectionLifetime = TimeSpan.FromMinutes(10),
    PooledConnectionIdleTimeout = TimeSpan.FromMinutes(5),
    MaxConnectionsPerServer = 32,
    AutomaticDecompression = DecompressionMethods.None,
    ConnectCallback = async (ctx, ct) =>
    {
        var socket = new Socket(SocketType.Stream, ProtocolType.Tcp) { NoDelay = true };
        try
        {
            await socket.ConnectAsync(ctx.DnsEndPoint, ct).ConfigureAwait(false);
            return new NetworkStream(socket, ownsSocket: true);
        }
        catch
        {
            socket.Dispose();
            throw;
        }
    }
};

var upstreamClient = new HttpClient(socketsHandler)
{
    Timeout = Timeout.InfiniteTimeSpan
};

var builder = WebApplication.CreateBuilder(Array.Empty<string>());
builder.Logging.ClearProviders();

builder.WebHost.ConfigureKestrel(kestrel =>
{
    kestrel.Limits.MaxRequestBodySize = 32L * 1024L * 1024L; // 32 MB
    kestrel.Limits.MinResponseDataRate = null; // Preserve slow SSE LLM token streams.
    kestrel.Limits.MinRequestBodyDataRate = new Microsoft.AspNetCore.Server.Kestrel.Core.MinDataRate(
        bytesPerSecond: 100,
        gracePeriod: TimeSpan.FromSeconds(10));
    kestrel.Limits.RequestHeadersTimeout = TimeSpan.FromSeconds(30);
    kestrel.Limits.KeepAliveTimeout = TimeSpan.FromMinutes(2);

    if (listenAnyIp)
    {
        kestrel.ListenAnyIP(listenPort);
    }
    else
    {
        kestrel.Listen(bindAddress, listenPort);
    }
});

var memExStore = new MemExStore(storePath, maxRecallTokens, embeddingEndpoint, enableNoveltyGating, dreamMinGain);
var memExMetrics = new MemExMetrics(storePath, memExStore);
var sessionCache = new SessionMemoryCache(capacity: 64);
var sessionArchive = new SessionArchiveStore(storePath, memExStore);
var mcpHandler = new McpEndpointHandler(sessionArchive, allowedCorsOrigins);
using var proxyGate = new SemaphoreSlim(16, 16);
var dreamConsolidator = new DreamConsolidator(memExStore, memExMetrics, upstreamClient, upstreamUrl, dreamIdleSec);
string resolvedVerifierPython = enableSymbolicVerifier
    ? PythonSandboxRunner.ResolvePythonExecutable(verifierPythonPath)
    : (verifierPythonPath ?? (OperatingSystem.IsWindows() ? "python" : "python3"));
var symbolicOptions = new SymbolicVerifierOptions(
    Enabled: enableSymbolicVerifier,
    PythonExecutable: resolvedVerifierPython,
    TimeoutMs: verifierTimeoutMs);
var pythonSandbox = new PythonSandboxRunner(symbolicOptions.PythonExecutable, symbolicOptions.TimeoutMs);
var symbolicVerifier = new SymbolicVerifierMiddleware(symbolicOptions, pythonSandbox, upstreamClient, upstreamUrl);

builder.Services.AddSingleton(memExStore);
builder.Services.AddSingleton(memExMetrics);
builder.Services.AddSingleton(sessionCache);
builder.Services.AddSingleton(sessionArchive);
builder.Services.AddSingleton(mcpHandler);
builder.Services.AddSingleton(dreamConsolidator);
builder.Services.AddSingleton(pythonSandbox);
builder.Services.AddSingleton(symbolicVerifier);
builder.Services.AddSingleton<IHostedService>(dreamConsolidator);

var app = builder.Build();
long reqCounter = 0;

// Loopback-scoped CORS + optional constant-time API key authentication middleware
app.Use(async (context, next) =>
{
    string? requestOrigin = context.Request.Headers.Origin.ToString();
    string? allowedOrigin = GatewaySecurityPolicy.ResolveAllowedCorsOrigin(requestOrigin, allowedCorsOrigins);
    if (allowedOrigin is not null)
    {
        context.Response.Headers["Access-Control-Allow-Origin"] = allowedOrigin;
        context.Response.Headers["Vary"] = "Origin";
        context.Response.Headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS";
        context.Response.Headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-API-Key, X-Requested-With, Mcp-Session-Id, MCP-Protocol-Version";
        context.Response.Headers["Access-Control-Expose-Headers"] = "Mcp-Session-Id, MCP-Protocol-Version";
    }

    if (HttpMethods.IsOptions(context.Request.Method))
    {
        context.Response.StatusCode = allowedOrigin is not null
            ? StatusCodes.Status204NoContent
            : StatusCodes.Status403Forbidden;
        return;
    }

    bool isHealthGet = HttpMethods.IsGet(context.Request.Method) &&
                       string.Equals(context.Request.Path.Value, "/health", StringComparison.OrdinalIgnoreCase);
    if (!isHealthGet && !string.IsNullOrEmpty(apiKey))
    {
        string? authHeader = context.Request.Headers.Authorization.ToString();
        string? xApiKey = context.Request.Headers["X-API-Key"].ToString();
        if (!GatewaySecurityPolicy.VerifyBearerOrApiKey(authHeader, xApiKey, apiKey))
        {
            context.Response.StatusCode = StatusCodes.Status401Unauthorized;
            context.Response.Headers["WWW-Authenticate"] = "Bearer";
            context.Response.ContentType = "application/json";
            await context.Response.WriteAsync("{\"error\":{\"message\":\"Unauthorized\",\"type\":\"authentication_error\"}}").ConfigureAwait(false);
            return;
        }
    }

    await next(context).ConfigureAwait(false);
});

// ============================================================================
// Transparent Upstream Proxied Endpoints (/health, /v1/models, /v1/chat/completions)
// ============================================================================
app.MapGet("/health", async (HttpContext ctx) =>
{
    await ProxySimpleGetAsync(ctx, upstreamClient, upstreamUrl + "/health").ConfigureAwait(false);
});

app.MapGet("/v1/models", async (HttpContext ctx) =>
{
    await ProxySimpleGetAsync(ctx, upstreamClient, upstreamUrl + "/v1/models").ConfigureAwait(false);
});

Func<string, CancellationToken, Task<RecallPayload>> turn1RecallFactory =
    (firstUser, ct) => memExStore.RecallForTurn1Async(
        firstUser,
        maxRecallTokens,
        memExMetrics.GetSuppressedLowUtilityMemoryIds(),
        ct);

app.MapPost("/v1/chat/completions", async (HttpContext ctx) =>
{
    if (!await proxyGate.WaitAsync(TimeSpan.FromSeconds(5), ctx.RequestAborted).ConfigureAwait(false))
    {
        ctx.Response.StatusCode = StatusCodes.Status429TooManyRequests;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync("{\"error\":{\"message\":\"Gateway busy; retry later.\",\"type\":\"rate_limit_error\"}}", ctx.RequestAborted).ConfigureAwait(false);
        return;
    }

    long reqId = Interlocked.Increment(ref reqCounter);
    var sw = Stopwatch.StartNew();
    dreamConsolidator.BeginUserRequest();

    try
    {
        // 1. Read incoming OpenAI JSON body (up to 32 MB)
        byte[] rawBody;
        using (var ms = new MemoryStream())
        {
            await ctx.Request.Body.CopyToAsync(ms, ctx.RequestAborted).ConfigureAwait(false);
            rawBody = ms.ToArray();
        }

        ExtractedSessionInfo? sessionInfo = null;
        FrozenRecallResult? recallResult = null;
        JsonObject? parsedRequestRoot = null;
        bool isStreamingRequest = false;
        byte[] forwardBody = rawBody;

        try
        {
            JsonNode? parsed = JsonNode.Parse(rawBody);
            if (parsed is JsonObject root)
            {
                parsedRequestRoot = root;
                if (root["stream"] is JsonValue sv && sv.TryGetValue<bool>(out bool streamFlag))
                {
                    isStreamingRequest = streamFlag;
                }

                if (root["messages"] is JsonArray messages && messages.Count > 0)
                {
                    sessionInfo = SessionMemoryCache.ExtractSessionInfo(messages);
                    recallResult = await sessionCache.GetOrFreezeRecallAsync(
                        sessionInfo,
                        turn1RecallFactory,
                        cancellationToken: ctx.RequestAborted).ConfigureAwait(false);

                    if (!string.IsNullOrWhiteSpace(recallResult.FrozenContext))
                    {
                        if (SessionMemoryCache.InjectFrozenMemory(messages, recallResult.FrozenContext))
                        {
                            forwardBody = Encoding.UTF8.GetBytes(root.ToJsonString(jsonResponseOpts));
                        }
                    }
                }
            }
        }
        catch (JsonException)
        {
            // Forward malformed JSON untouched so upstream reports standard OpenAI error
        }

        // 2. Forward to upstream strix-serve with zero buffering
        using var upReq = new HttpRequestMessage(HttpMethod.Post, upstreamUrl + "/v1/chat/completions")
        {
            Content = new ByteArrayContent(forwardBody)
        };
        upReq.Content.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue("application/json")
        {
            CharSet = "utf-8"
        };
        string? authHeader = null;
        if (ctx.Request.Headers.TryGetValue("Authorization", out var authVal) && !string.IsNullOrWhiteSpace(authVal))
        {
            authHeader = authVal.ToString();
            upReq.Headers.TryAddWithoutValidation("Authorization", authHeader);
        }

        using HttpResponseMessage upResp = await upstreamClient.SendAsync(
            upReq,
            HttpCompletionOption.ResponseHeadersRead,
            ctx.RequestAborted).ConfigureAwait(false);

        ctx.Response.StatusCode = (int)upResp.StatusCode;
        string contentType = upResp.Content.Headers.ContentType?.ToString()
            ?? (isStreamingRequest ? "text/event-stream; charset=utf-8" : "application/json; charset=utf-8");
        ctx.Response.ContentType = contentType;

        bool isSse = contentType.Contains("text/event-stream", StringComparison.OrdinalIgnoreCase) || isStreamingRequest;
        if (isSse)
        {
            ctx.Response.Headers["Cache-Control"] = "no-cache";
            ctx.Response.Headers["X-Accel-Buffering"] = "no";
            ctx.Features.Get<IHttpResponseBodyFeature>()?.DisableBuffering();
        }

        string assistantText = string.Empty;
        string toolArgsText = string.Empty;
        List<string> toolNames = [];
        UpstreamTimingsInfo? upstreamTimings = null;
        SymbolicVerificationResult? symResult = null;

        if (isSse)
        {
            var tee = new SseResponseTee();
            await using Stream upStream = await upResp.Content.ReadAsStreamAsync(ctx.RequestAborted).ConfigureAwait(false);
            byte[] buffer = new byte[4096];
            int bytesRead;

            bool useSseDoneHold = symbolicVerifier.Enabled
                && parsedRequestRoot != null
                && !SymbolicTrigger.HasClientTools(parsedRequestRoot);

            if (!useSseDoneHold)
            {
                while ((bytesRead = await upStream.ReadAsync(buffer, ctx.RequestAborted).ConfigureAwait(false)) > 0)
                {
                    await ctx.Response.Body.WriteAsync(buffer.AsMemory(0, bytesRead), ctx.RequestAborted).ConfigureAwait(false);
                    await ctx.Response.Body.FlushAsync(ctx.RequestAborted).ConfigureAwait(false);
                    tee.Feed(buffer.AsSpan(0, bytesRead));
                }
                tee.FlushPending();
                assistantText = tee.GetAssistantText();
                toolNames = tee.GetToolNames();
                toolArgsText = tee.GetToolArgsText();
                upstreamTimings = tee.GetTimings();
            }
            else
            {
                // Stream Turn 1 immediately at full speed; hold ONLY terminal `data: [DONE]` for optional Pattern B+ check.
                var relay = new SseDoneHoldRelay();
                while ((bytesRead = await upStream.ReadAsync(buffer, ctx.RequestAborted).ConfigureAwait(false)) > 0)
                {
                    await relay.FeedAndForwardAsync(
                        buffer.AsMemory(0, bytesRead),
                        ctx.Response.Body,
                        span => tee.Feed(span),
                        ctx.RequestAborted).ConfigureAwait(false);
                }
                await relay.FlushTrailingAsync(ctx.Response.Body, span => tee.Feed(span), ctx.RequestAborted).ConfigureAwait(false);
                tee.FlushPending();
                toolNames = tee.GetToolNames();
                toolArgsText = tee.GetToolArgsText();
                upstreamTimings = tee.GetTimings();

                if (upResp.IsSuccessStatusCode && parsedRequestRoot != null && toolNames.Count == 0)
                {
                    symResult = await symbolicVerifier.VerifyAsync(
                        parsedRequestRoot,
                        relay.RawTurn1Content,
                        relay.FinishReason,
                        authHeader,
                        ctx.RequestAborted).ConfigureAwait(false);

                    if (symResult.Overridden)
                    {
                        byte[] corrChunk = SymbolicVerifierMiddleware.BuildSseVerifiedCorrectionChunk(
                            relay.StreamId,
                            relay.StreamModel,
                            symResult.FinalContent);
                        await ctx.Response.Body.WriteAsync(corrChunk, ctx.RequestAborted).ConfigureAwait(false);
                        await ctx.Response.Body.FlushAsync(ctx.RequestAborted).ConfigureAwait(false);
                    }
                }

                if (relay.SawDoneMarker)
                {
                    await ctx.Response.Body.WriteAsync("data: [DONE]\n\n"u8.ToArray(), ctx.RequestAborted).ConfigureAwait(false);
                    await ctx.Response.Body.FlushAsync(ctx.RequestAborted).ConfigureAwait(false);
                }

                assistantText = symResult?.Overridden == true
                    ? StreamingToolCallSanitizer.StripReasoningAndToolCallXml(symResult.FinalContent)
                    : tee.GetAssistantText();
            }
        }
        else
        {
            byte[] respBytes = await upResp.Content.ReadAsByteArrayAsync(ctx.RequestAborted).ConfigureAwait(false);
            ExtractNonStreamingAssistant(
                respBytes,
                out assistantText,
                out string rawAssistantContent,
                out string? finishReason,
                out toolNames,
                out toolArgsText,
                out upstreamTimings);

            if (symbolicVerifier.Enabled && upResp.IsSuccessStatusCode && parsedRequestRoot != null && toolNames.Count == 0)
            {
                symResult = await symbolicVerifier.VerifyAsync(
                    parsedRequestRoot,
                    rawAssistantContent,
                    finishReason,
                    authHeader,
                    ctx.RequestAborted).ConfigureAwait(false);

                if (symResult.Overridden)
                {
                    respBytes = SymbolicVerifierMiddleware.RewriteNonStreamingResponse(respBytes, symResult.FinalContent);
                    assistantText = StreamingToolCallSanitizer.StripReasoningAndToolCallXml(symResult.FinalContent);
                }
            }

            await ctx.Response.Body.WriteAsync(respBytes, ctx.RequestAborted).ConfigureAwait(false);
            await ctx.Response.Body.FlushAsync(ctx.RequestAborted).ConfigureAwait(false);
        }

        // 3. Automatically capture high-signal episodic trace + lossless out-of-band archive + telemetry after successful turn
        bool captured = false;
        int archivedCount = 0;
        if (upResp.IsSuccessStatusCode && sessionInfo != null)
        {
            try
            {
                string rootSessKey = !string.IsNullOrEmpty(recallResult?.RootSessionKey)
                    ? recallResult.RootSessionKey
                    : sessionInfo.SessionKey;
                archivedCount = sessionArchive.ArchiveExchange(
                    rootSessionKey: rootSessKey,
                    epochSessionKey: sessionInfo.SessionKey,
                    epoch: recallResult?.Epoch ?? 1,
                    requestMessages: parsedRequestRoot?["messages"] as JsonArray,
                    assistantText: assistantText,
                    assistantToolNames: toolNames,
                    assistantToolArgs: toolArgsText);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[memex-gw] Archive warning: {ex.Message}");
            }

            try
            {
                memExMetrics.RecordTurn(
                    session: sessionInfo,
                    recall: recallResult?.Payload ?? RecallPayload.Empty,
                    assistantText: assistantText,
                    toolNames: toolNames,
                    toolArgsText: toolArgsText,
                    recentToolOutputs: sessionInfo.RecentToolOutputs,
                    timings: upstreamTimings);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[memex-gw] Metrics warning: {ex.Message}");
            }

            try
            {
                var turnData = new TurnCaptureData(
                    SessionId: sessionInfo.SessionKey,
                    TurnCount: sessionInfo.TurnCount,
                    UserText: sessionInfo.LatestUserText,
                    AssistantText: assistantText,
                    ToolNames: toolNames,
                    RecentToolSummary: sessionInfo.RecentToolSummary);

                StoredMemoryRecord? rec = await memExStore.CaptureTurnAsync(turnData, CancellationToken.None).ConfigureAwait(false);
                captured = rec != null;
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[memex-gw] Trace capture warning: {ex.Message}");
            }
        }

        sw.Stop();
        string sessShort = sessionInfo != null && sessionInfo.SessionKey.Length >= 8 ? sessionInfo.SessionKey[..8] : "none";
        string recallTag = recallResult == null ? "none"
            : string.IsNullOrEmpty(recallResult.FrozenContext) ? (recallResult.CacheHit ? "hit-empty" : "miss-empty")
            : (recallResult.CacheHit ? $"hit({recallResult.FrozenContext.Length}c)" : $"miss({recallResult.FrozenContext.Length}c)");

        string epochTag = recallResult is { Epoch: > 1 }
            ? $" root={(recallResult.RootSessionKey.Length >= 8 ? recallResult.RootSessionKey[..8] : recallResult.RootSessionKey)} ep={recallResult.Epoch}"
            : string.Empty;
        string symTag = symResult is { Triggered: true } ? $" sym={symResult.Outcome}" : string.Empty;
        Console.WriteLine(
            $"[memex-gw] req#{reqId} sess={sessShort}{epochTag} turn={sessionInfo?.TurnCount ?? 0} " +
            $"recall={recallTag} stream={(isSse ? 1 : 0)} status={(int)upResp.StatusCode} " +
            $"dur={sw.ElapsedMilliseconds}ms captured={(captured ? 1 : 0)} arch={archivedCount}{symTag}");
        Console.Out.Flush();
    }
    catch (HttpRequestException ex)
    {
        Console.WriteLine($"[memex-gw] req#{reqId} upstream HTTP error: {ex.Message}");
        Console.Out.Flush();
        if (!ctx.Response.HasStarted)
        {
            ctx.Response.StatusCode = StatusCodes.Status502BadGateway;
            ctx.Response.ContentType = "application/json";
            var errObj = new JsonObject
            {
                ["error"] = new JsonObject
                {
                    ["message"] = "Upstream server unreachable.",
                    ["type"] = "bad_gateway"
                }
            };
            await ctx.Response.WriteAsync(errObj.ToJsonString(jsonResponseOpts)).ConfigureAwait(false);
        }
    }
    catch (OperationCanceledException) when (ctx.RequestAborted.IsCancellationRequested)
    {
        Console.WriteLine($"[memex-gw] req#{reqId} client disconnected.");
        Console.Out.Flush();
    }
    catch (Exception ex)
    {
        Console.WriteLine($"[memex-gw] req#{reqId} unexpected error: {ex}");
        Console.Out.Flush();
        if (!ctx.Response.HasStarted)
        {
            ctx.Response.StatusCode = StatusCodes.Status500InternalServerError;
            ctx.Response.ContentType = "application/json";
            var errObj = new JsonObject
            {
                ["error"] = new JsonObject
                {
                    ["message"] = "Internal gateway error.",
                    ["type"] = "gateway_error"
                }
            };
            await ctx.Response.WriteAsync(errObj.ToJsonString(jsonResponseOpts)).ConfigureAwait(false);
        }
    }
    finally
    {
        dreamConsolidator.EndUserRequest();
        proxyGate.Release();
    }
});

// ============================================================================
// Streamable-HTTP MCP Endpoint (POST /mcp, GET /mcp, DELETE /mcp)
// ============================================================================
app.MapPost("/mcp", async (HttpContext ctx) =>
{
    await mcpHandler.HandleHttpPostAsync(ctx).ConfigureAwait(false);
});

app.MapGet("/mcp", async (HttpContext ctx) =>
{
    await mcpHandler.HandleHttpGetAsync(ctx).ConfigureAwait(false);
});

app.MapDelete("/mcp", (HttpContext ctx) =>
{
    ctx.Response.StatusCode = StatusCodes.Status204NoContent;
    return Task.CompletedTask;
});

// ============================================================================
// Glacier.MemEx Inspection & Control Endpoints
// ============================================================================
app.MapGet("/memex/status", () =>
{
    MemExStoreCounts counts = memExStore.GetCounts();
    var payload = new JsonObject
    {
        ["status"] = "ok",
        ["upstream"] = upstreamUrl,
        ["store_path"] = memExStore.StorePath,
        ["active_in_engine"] = counts.ActiveInEngine,
        ["raw_traces_total"] = counts.RawTotal,
        ["raw_traces_unconsolidated"] = counts.RawUnconsolidated,
        ["raw_traces_consolidated"] = counts.RawConsolidated,
        ["dream_memories"] = counts.DreamTotal,
        ["active_cached_sessions"] = sessionCache.ActiveSessionCount,
        ["max_recall_tokens"] = maxRecallTokens,
        ["dream_idle_sec"] = dreamIdleSec,
        ["idle_seconds"] = Math.Round(dreamConsolidator.IdleSeconds, 1),
        ["active_user_requests"] = dreamConsolidator.ActiveUserRequests,
        ["is_dreaming"] = dreamConsolidator.IsDreaming,
        ["total_dream_cycles"] = dreamConsolidator.TotalDreamCycles,
        ["total_dreams_created"] = dreamConsolidator.TotalDreamsCreated,
        ["last_user_activity_utc"] = dreamConsolidator.LastUserActivityUtc.ToString("O", CultureInfo.InvariantCulture),
        ["last_dream_utc"] = dreamConsolidator.LastDreamUtc?.ToString("O", CultureInfo.InvariantCulture),
        ["session_archive"] = new JsonObject
        {
            ["sessions_archived"] = sessionArchive.SessionsArchived,
            ["turns_archived"] = sessionArchive.TurnsArchived,
            ["linked_epochs"] = sessionCache.LinkedEpochsCount,
            ["archive_dir"] = sessionArchive.SessionsDirectory
        },
        ["mcp_calls"] = mcpHandler.TotalCalls,
        ["symbolic_verifier"] = symbolicVerifier.GetStatusJsonObject()
    };
    return Results.Json(payload, GatewayJsonContext.Default.JsonObject);
});

app.MapGet("/memex/memories", () =>
{
    IReadOnlyList<StoredMemoryRecord> all = memExStore.GetAllRecordsSnapshot();
    MemExStoreCounts counts = memExStore.GetCounts();
    var memoriesArr = new JsonArray();
    for (int i = 0; i < all.Count; i++)
    {
        memoriesArr.Add(JsonSerializer.SerializeToNode(all[i], GatewayJsonContext.Default.StoredMemoryRecord));
    }
    var payload = new JsonObject
    {
        ["total"] = all.Count,
        ["dream_count"] = counts.DreamTotal,
        ["raw_unconsolidated"] = counts.RawUnconsolidated,
        ["raw_consolidated"] = counts.RawConsolidated,
        ["memories"] = memoriesArr
    };
    return Results.Json(payload, GatewayJsonContext.Default.JsonObject);
});

app.MapGet("/memex/metrics", () =>
{
    return Results.Json(memExMetrics.BuildMetricsSnapshot(), GatewayJsonContext.Default.JsonObject);
});

app.MapGet("/memex/recall-preview", async (HttpContext ctx) =>
{
    string q = ctx.Request.Query["q"].ToString();
    if (string.IsNullOrWhiteSpace(q))
    {
        return Results.Json(new JsonObject { ["error"] = "Missing required query parameter 'q'." }, GatewayJsonContext.Default.JsonObject, statusCode: StatusCodes.Status400BadRequest);
    }

    int? budget = int.TryParse(ctx.Request.Query["max_tokens"].ToString(), out int parsedMax) && parsedMax > 0
        ? parsedMax
        : maxRecallTokens;

    RecallPreviewResult preview = await memExStore.RecallWithDetailsAsync(
        queryText: q,
        maxTokens: budget,
        suppressedLowUtilityIds: memExMetrics.GetSuppressedLowUtilityMemoryIds(),
        cancellationToken: ctx.RequestAborted).ConfigureAwait(false);

    static JsonArray ToStringArray(IReadOnlyList<string> items)
    {
        var arr = new JsonArray();
        for (int i = 0; i < items.Count; i++) arr.Add(items[i]);
        return arr;
    }

    var recalledArr = new JsonArray();
    foreach (var m in preview.Matches)
    {
        recalledArr.Add(new JsonObject
        {
            ["id"] = m.Id,
            ["kind"] = m.Kind,
            ["base_importance"] = m.BaseImportance,
            ["matched_entities"] = ToStringArray(m.MatchedEntities),
            ["matched_keywords"] = ToStringArray(m.MatchedKeywords),
            ["is_global_preference"] = m.IsGlobalPreference,
            ["cosine"] = m.CosineSimilarity,
            ["content"] = m.Content
        });
    }

    var payload = new JsonObject
    {
        ["query"] = preview.Query,
        ["extracted_entities"] = ToStringArray(preview.QueryEntities),
        ["extracted_keywords"] = ToStringArray(preview.QueryKeywords),
        ["suppressed_low_utility_count"] = preview.SuppressedLowUtilityIds.Count,
        ["suppressed_low_utility_ids"] = ToStringArray(preview.SuppressedLowUtilityIds),
        ["recalled_count"] = preview.Matches.Count,
        ["recalled_tokens"] = preview.Payload.RecalledTokens,
        ["recalled_memories"] = recalledArr,
        ["formatted_context"] = preview.Payload.FormattedContext
    };
    return Results.Json(payload, GatewayJsonContext.Default.JsonObject);
});

app.MapDelete("/memex/memories/{id}", (string id) =>
{
    if (!memExStore.DeleteMemory(id, out StoredMemoryRecord? removed, out string err))
    {
        return Results.Json(new JsonObject { ["error"] = err }, GatewayJsonContext.Default.JsonObject, statusCode: StatusCodes.Status404NotFound);
    }

    string shortId = removed!.Id.Length > 8 ? removed.Id[..8] : removed.Id;
    Console.WriteLine($"[memex-gw] Deleted memory id={shortId} kind={removed.Kind}");
    Console.Out.Flush();

    var payload = new JsonObject
    {
        ["status"] = "deleted",
        ["id"] = removed.Id,
        ["kind"] = removed.Kind,
        ["content"] = removed.Content
    };
    return Results.Json(payload, GatewayJsonContext.Default.JsonObject);
});

app.MapPost("/memex/remember", async (HttpContext ctx) =>
{
    try
    {
        RememberRequest? req = await JsonSerializer.DeserializeAsync(ctx.Request.Body, GatewayJsonContext.Default.RememberRequest, ctx.RequestAborted).ConfigureAwait(false);
        if (req == null || string.IsNullOrWhiteSpace(req.Content))
        {
            return Results.Json(new JsonObject { ["error"] = "Missing non-empty 'content' field." }, GatewayJsonContext.Default.JsonObject, statusCode: StatusCodes.Status400BadRequest);
        }

        float importance = req.Importance ?? 3.5f;
        if (!float.IsFinite(importance))
        {
            return Results.Json(new JsonObject { ["error"] = "Field 'importance' must be a finite number." }, GatewayJsonContext.Default.JsonObject, statusCode: StatusCodes.Status400BadRequest);
        }

        StoredMemoryRecord stored = await memExStore.RememberAsync(
            content: req.Content,
            entities: req.Entities,
            breadcrumbs: req.Breadcrumbs,
            importance: importance,
            kind: req.Kind ?? "raw",
            cancellationToken: ctx.RequestAborted).ConfigureAwait(false);

        string shortId = stored.Id.Length > 8 ? stored.Id[..8] : stored.Id;
        Console.WriteLine($"[memex-gw] Remembered manual memory id={shortId} imp={stored.BaseImportance:F1} len={stored.Content.Length}");
        Console.Out.Flush();

        var payload = new JsonObject
        {
            ["status"] = "stored",
            ["memory"] = JsonSerializer.SerializeToNode(stored, GatewayJsonContext.Default.StoredMemoryRecord)
        };
        return Results.Json(payload, GatewayJsonContext.Default.JsonObject);
    }
    catch (ArgumentOutOfRangeException ex)
    {
        return Results.Json(new JsonObject { ["error"] = ex.Message }, GatewayJsonContext.Default.JsonObject, statusCode: StatusCodes.Status400BadRequest);
    }
    catch (JsonException ex)
    {
        return Results.Json(new JsonObject { ["error"] = $"Invalid JSON: {ex.Message}" }, GatewayJsonContext.Default.JsonObject, statusCode: StatusCodes.Status400BadRequest);
    }
});

app.MapPost("/memex/dream", async (HttpContext ctx) =>
{
    DreamCycleResult res = await dreamConsolidator.RunDreamCycleAsync(manualTrigger: true, ctx.RequestAborted).ConfigureAwait(false);
    var dreamsArr = new JsonArray();
    for (int i = 0; i < res.CreatedDreams.Count; i++)
    {
        dreamsArr.Add(JsonSerializer.SerializeToNode(res.CreatedDreams[i], GatewayJsonContext.Default.StoredMemoryRecord));
    }
    var payload = new JsonObject
    {
        ["ran"] = res.Ran,
        ["reason"] = res.Reason,
        ["source_traces_consolidated"] = res.SourceTracesConsolidated,
        ["dreams_created"] = res.DreamsCreated,
        ["duration_ms"] = res.DurationMs,
        ["created_dreams"] = dreamsArr
    };
    return Results.Json(payload, GatewayJsonContext.Default.JsonObject);
});

Console.WriteLine(
    $"[memex-gw] Listening on http://{listenHost}:{listenPort} -> upstream {upstreamUrl} " +
    $"(Store={memExStore.StorePath}, ActiveMem={memExStore.Engine.Count}, ArchivedSess={sessionArchive.SessionsArchived}, " +
    $"RecallBudget={maxRecallTokens}t, DreamIdle={dreamIdleSec}s, MCP=/mcp, " +
    $"SymVerifier={(enableSymbolicVerifier ? $"on:{pythonSandbox.PythonExecutable}/{verifierTimeoutMs}ms" : "off")})");
Console.Out.Flush();

app.Run();

// ============================================================================
// Local Helpers
// ============================================================================
static async Task ProxySimpleGetAsync(HttpContext ctx, HttpClient upstream, string targetUrl)
{
    const long maxProxyGetBytes = 4L * 1024L * 1024L;
    try
    {
        using HttpResponseMessage resp = await upstream.GetAsync(targetUrl, HttpCompletionOption.ResponseHeadersRead, ctx.RequestAborted).ConfigureAwait(false);
        if (resp.Content.Headers.ContentLength is > maxProxyGetBytes)
        {
            ctx.Response.StatusCode = StatusCodes.Status502BadGateway;
            ctx.Response.ContentType = "application/json";
            await ctx.Response.WriteAsync("{\"status\":\"upstream_response_too_large\"}", ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        ctx.Response.StatusCode = (int)resp.StatusCode;
        ctx.Response.ContentType = resp.Content.Headers.ContentType?.ToString() ?? "application/json; charset=utf-8";
        await using Stream stream = await resp.Content.ReadAsStreamAsync(ctx.RequestAborted).ConfigureAwait(false);
        byte[] buf = new byte[8192];
        long total = 0;
        while (true)
        {
            int n = await stream.ReadAsync(buf.AsMemory(0, buf.Length), ctx.RequestAborted).ConfigureAwait(false);
            if (n == 0) break;
            total += n;
            if (total > maxProxyGetBytes)
                break;
            await ctx.Response.Body.WriteAsync(buf.AsMemory(0, n), ctx.RequestAborted).ConfigureAwait(false);
        }
    }
    catch (HttpRequestException)
    {
        ctx.Response.StatusCode = StatusCodes.Status503ServiceUnavailable;
        ctx.Response.ContentType = "application/json";
        await ctx.Response.WriteAsync("{\"status\":\"upstream_unavailable\"}", ctx.RequestAborted)
            .ConfigureAwait(false);
    }
}

static void ExtractNonStreamingAssistant(
    byte[] respBytes,
    out string assistantText,
    out string rawAssistantContent,
    out string? finishReason,
    out List<string> toolNames,
    out string toolArgsText,
    out UpstreamTimingsInfo? timings)
{
    assistantText = string.Empty;
    rawAssistantContent = string.Empty;
    finishReason = null;
    toolNames = [];
    toolArgsText = string.Empty;
    timings = null;
    try
    {
        JsonNode? root = JsonNode.Parse(respBytes);
        if (root == null) return;

        timings = SseResponseTee.TryExtractTimings(root);

        JsonNode? choice0 = (root["choices"] is JsonArray choices && choices.Count > 0)
            ? choices[0]
            : null;
        if (choice0 == null) return;

        finishReason = choice0["finish_reason"]?.GetValue<string>();
        JsonNode? msg = choice0["message"];
        if (msg == null) return;

        string rawContent = msg["content"]?.GetValue<string>() ?? string.Empty;
        rawAssistantContent = rawContent;
        var argsSb = new StringBuilder();
        StreamingToolCallSanitizer.ExtractXmlToolCalls(rawContent, toolNames, argsSb);
        assistantText = StreamingToolCallSanitizer.StripReasoningAndToolCallXml(rawContent);

        if (msg["tool_calls"] is JsonArray tcs)
        {
            foreach (JsonNode? tc in tcs)
            {
                string? fn = tc?["function"]?["name"]?.GetValue<string>();
                if (!string.IsNullOrWhiteSpace(fn) && !toolNames.Contains(fn, StringComparer.OrdinalIgnoreCase))
                    toolNames.Add(fn);
                string? fnArgs = tc?["function"]?["arguments"]?.GetValue<string>();
                if (!string.IsNullOrWhiteSpace(fnArgs) && argsSb.Length < 1024)
                {
                    if (argsSb.Length > 0) argsSb.Append(' ');
                    argsSb.Append(fnArgs);
                }
            }
        }
        toolArgsText = argsSb.ToString();
    }
    catch (JsonException)
    {
    }
}

sealed class RememberRequest
{
    [JsonPropertyName("content")]
    public string? Content { get; set; }

    [JsonPropertyName("entities")]
    public List<string>? Entities { get; set; }

    [JsonPropertyName("breadcrumbs")]
    public List<string>? Breadcrumbs { get; set; }

    [JsonPropertyName("importance")]
    public float? Importance { get; set; }

    [JsonPropertyName("kind")]
    public string? Kind { get; set; }
}

sealed class SseResponseTee
{
    private const string OpenToolCallTag = "<tool_call>";
    private const string CloseToolCallTag = "</tool_call>";

    private readonly StringBuilder _lineBuf = new(512);
    private readonly StringBuilder _assistantContent = new(1024);
    private readonly StringBuilder _toolArgs = new(512);
    private readonly List<string> _toolNames = [];
    private readonly Decoder _utf8Decoder = Encoding.UTF8.GetDecoder();
    private readonly char[] _charBuf = new char[8192];
    private string _holdBuf = string.Empty;
    private readonly StringBuilder _xmlToolBuf = new(512);
    private bool _inToolCall;
    private UpstreamTimingsInfo? _timings;

    public void Feed(ReadOnlySpan<byte> chunk)
    {
        while (!chunk.IsEmpty)
        {
            int sliceLen = Math.Min(chunk.Length, 4096);
            int chars = _utf8Decoder.GetChars(chunk[..sliceLen], _charBuf, flush: false);
            if (chars > 0)
                ConsumeChars(_charBuf.AsSpan(0, chars));
            chunk = chunk[sliceLen..];
        }
    }

    public void FlushPending()
    {
        int tailChars = _utf8Decoder.GetChars(ReadOnlySpan<byte>.Empty, _charBuf, flush: true);
        if (tailChars > 0)
            ConsumeChars(_charBuf.AsSpan(0, tailChars));

        if (_lineBuf.Length > 0)
        {
            ProcessLine(_lineBuf.ToString());
            _lineBuf.Clear();
        }

        if (!_inToolCall && _holdBuf.Length > 0)
        {
            AppendAssistantProse(_holdBuf);
            _holdBuf = string.Empty;
        }
        else if (_inToolCall && _xmlToolBuf.Length > 0)
        {
            StreamingToolCallSanitizer.ExtractXmlToolCalls(_xmlToolBuf.ToString(), _toolNames, _toolArgs);
            _xmlToolBuf.Clear();
        }
    }

    private void ConsumeChars(ReadOnlySpan<char> chars)
    {
        for (int i = 0; i < chars.Length; i++)
        {
            char c = chars[i];
            if (c == '\n')
            {
                ProcessLine(_lineBuf.ToString());
                _lineBuf.Clear();
            }
            else if (c != '\r')
            {
                _lineBuf.Append(c);
            }
        }
    }

    public string GetAssistantText() => _assistantContent.ToString();

    public List<string> GetToolNames() => _toolNames;

    public string GetToolArgsText() => _toolArgs.ToString();

    public UpstreamTimingsInfo? GetTimings() => _timings;

    public static UpstreamTimingsInfo? TryExtractTimings(JsonNode root)
    {
        JsonNode? timingsNode = root["timings"];
        JsonNode? usageNode = root["usage"];
        if (timingsNode == null && usageNode == null) return null;

        int cacheN = 0;
        int promptTotal = 0;
        double? tg = null;

        if (timingsNode?["cache_n"] is JsonValue cn && cn.TryGetValue<int>(out int cVal))
        {
            cacheN = cVal;
        }
        else if (usageNode?["prompt_tokens_details"]?["cached_tokens"] is JsonValue ct && ct.TryGetValue<int>(out int ctVal))
        {
            cacheN = ctVal;
        }

        if (usageNode?["prompt_tokens"] is JsonValue pt && pt.TryGetValue<int>(out int ptVal))
        {
            promptTotal = ptVal;
        }
        else if (timingsNode?["prompt_n"] is JsonValue pn && pn.TryGetValue<int>(out int pnVal))
        {
            promptTotal = pnVal + cacheN;
        }

        if (timingsNode?["predicted_per_second"] is JsonValue pps && pps.TryGetValue<double>(out double ppsVal))
        {
            tg = ppsVal;
        }

        if (promptTotal == 0 && tg == null) return null;
        return new UpstreamTimingsInfo(promptTotal, cacheN, tg);
    }

    private void ProcessLine(string line)
    {
        if (!line.StartsWith("data:", StringComparison.Ordinal)) return;
        string payload = line[5..].Trim();
        if (payload.Length == 0 || payload == "[DONE]") return;

        try
        {
            JsonNode? root = JsonNode.Parse(StreamingToolCallSanitizer.SanitizeLoneSurrogates(payload));
            if (root == null) return;

            UpstreamTimingsInfo? t = TryExtractTimings(root);
            if (t != null) _timings = t;

            if (root["choices"] is not JsonArray choices || choices.Count == 0) return;
            JsonNode? delta = choices[0]?["delta"];
            if (delta == null) return;

            if (delta["content"] is JsonValue cv && cv.TryGetValue<string>(out string? piece) && !string.IsNullOrEmpty(piece))
            {
                FilterAndAccumulateContent(piece);
            }

            if (delta["tool_calls"] is JsonArray tcs)
            {
                foreach (JsonNode? tc in tcs)
                {
                    string? fn = tc?["function"]?["name"]?.GetValue<string>();
                    if (!string.IsNullOrWhiteSpace(fn) && !_toolNames.Contains(fn, StringComparer.OrdinalIgnoreCase))
                    {
                        _toolNames.Add(fn);
                    }
                    string? argsChunk = tc?["function"]?["arguments"]?.GetValue<string>();
                    if (!string.IsNullOrWhiteSpace(argsChunk) && _toolArgs.Length < 1024)
                    {
                        _toolArgs.Append(argsChunk);
                    }
                }
            }
        }
        catch (JsonException)
        {
        }
    }

    private void FilterAndAccumulateContent(string piece)
    {
        _holdBuf += piece;
        while (_holdBuf.Length > 0)
        {
            if (_inToolCall)
            {
                int endP = _holdBuf.IndexOf(CloseToolCallTag, StringComparison.Ordinal);
                if (endP < 0)
                {
                    int keep = Math.Min(_holdBuf.Length, CloseToolCallTag.Length - 1);
                    int appendLen = _holdBuf.Length - keep;
                    if (appendLen > 0)
                    {
                        if (_xmlToolBuf.Length < 16384)
                            _xmlToolBuf.Append(_holdBuf, 0, Math.Min(appendLen, 16384 - _xmlToolBuf.Length));
                        _holdBuf = _holdBuf[appendLen..];
                    }
                    break;
                }

                if (_xmlToolBuf.Length < 16384)
                    _xmlToolBuf.Append(_holdBuf, 0, Math.Min(endP, 16384 - _xmlToolBuf.Length));
                _xmlToolBuf.Append(CloseToolCallTag);
                StreamingToolCallSanitizer.ExtractXmlToolCalls(_xmlToolBuf.ToString(), _toolNames, _toolArgs);
                _xmlToolBuf.Clear();
                _holdBuf = _holdBuf[(endP + CloseToolCallTag.Length)..];
                _inToolCall = false;
            }
            else
            {
                int startP = _holdBuf.IndexOf(OpenToolCallTag, StringComparison.Ordinal);
                if (startP >= 0)
                {
                    if (startP > 0)
                        AppendAssistantProse(_holdBuf[..startP]);
                    _xmlToolBuf.Clear();
                    _xmlToolBuf.Append(OpenToolCallTag);
                    _holdBuf = _holdBuf[(startP + OpenToolCallTag.Length)..];
                    _inToolCall = true;
                }
                else
                {
                    int keep = StreamingToolCallSanitizer.PartialTagSuffixLen(_holdBuf, OpenToolCallTag);
                    int emitLen = _holdBuf.Length - keep;
                    if (emitLen > 0)
                    {
                        AppendAssistantProse(_holdBuf[..emitLen]);
                        _holdBuf = _holdBuf[emitLen..];
                    }
                    break;
                }
            }
        }
    }

    private void AppendAssistantProse(string prose)
    {
        if (string.IsNullOrEmpty(prose) || _assistantContent.Length >= 4096)
            return;
        int take = Math.Min(prose.Length, 4096 - _assistantContent.Length);
        _assistantContent.Append(prose, 0, take);
    }
}
