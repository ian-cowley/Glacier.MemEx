using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Glacier.MemEx.Gateway;

public sealed record McpHttpResult(
    int StatusCode,
    string? JsonBody,
    string ProtocolVersion = McpEndpointHandler.DefaultProtocolVersion);

/// <summary>
/// Zero-dependency, NativeAOT-clean JSON-RPC 2.0 Streamable-HTTP MCP endpoint handler (POST /mcp)
/// exposing read-only pull tools backed by <see cref="SessionArchiveStore"/> with a strict 4,000-char output cap.
/// </summary>
public sealed class McpEndpointHandler
{
    public const string DefaultProtocolVersion = "2025-03-26";
    public const string ServerName = "glacier-memex";
    public const string ServerVersion = "1.5.0";
    public const int MaxRequestBodyBytes = 256 * 1024;
    public const int MaxBatchSize = 16;

    private static readonly HashSet<string> SupportedProtocolVersions = new(StringComparer.Ordinal)
    {
        "2025-06-18",
        "2025-03-26",
        "2024-11-05"
    };

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        WriteIndented = false
    };

    private readonly SessionArchiveStore _archive;
    private readonly IReadOnlyCollection<string>? _allowedOrigins;
    private long _totalCalls;

    public long TotalCalls => Volatile.Read(ref _totalCalls);

    public McpEndpointHandler(SessionArchiveStore archive)
        : this(archive, allowedOrigins: null)
    {
    }

    public McpEndpointHandler(SessionArchiveStore archive, IReadOnlyCollection<string>? allowedOrigins)
    {
        _archive = archive ?? throw new ArgumentNullException(nameof(archive));
        _allowedOrigins = allowedOrigins;
    }

    public async Task HandleHttpPostAsync(HttpContext ctx)
    {
        // Enforce MCP 2025-03-26 Origin validation & DNS-rebinding Host protection.
        string? origin = ctx.Request.Headers.Origin.ToString();
        if (!string.IsNullOrWhiteSpace(origin) &&
            GatewaySecurityPolicy.ResolveAllowedCorsOrigin(origin, _allowedOrigins) is null)
        {
            ctx.Response.StatusCode = StatusCodes.Status403Forbidden;
            ctx.Response.ContentType = "application/json; charset=utf-8";
            await ctx.Response.WriteAsync(BuildError(null, -32600, "Forbidden: disallowed Origin header."), Encoding.UTF8, ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        if (ctx.Connection.LocalIpAddress is { } localIp &&
            GatewaySecurityPolicy.IsLoopbackBind(localIp, listenAnyIp: false))
        {
            string reqHost = ctx.Request.Host.Host;
            if (!string.IsNullOrEmpty(reqHost) && !IsLoopbackHostHeader(reqHost))
            {
                ctx.Response.StatusCode = StatusCodes.Status403Forbidden;
                ctx.Response.ContentType = "application/json; charset=utf-8";
                await ctx.Response.WriteAsync(BuildError(null, -32600, "Forbidden: non-loopback Host header rejected (DNS-rebinding protection)."), Encoding.UTF8, ctx.RequestAborted).ConfigureAwait(false);
                return;
            }
        }

        if (ctx.Request.ContentLength is > MaxRequestBodyBytes)
        {
            ctx.Response.StatusCode = StatusCodes.Status413PayloadTooLarge;
            ctx.Response.ContentType = "application/json; charset=utf-8";
            await ctx.Response.WriteAsync(BuildError(null, -32600, $"Payload Too Large: maximum MCP body size is {MaxRequestBodyBytes} bytes."), Encoding.UTF8, ctx.RequestAborted).ConfigureAwait(false);
            return;
        }

        string rawBody;
        using (var ms = new MemoryStream())
        {
            byte[] buf = new byte[4096];
            long totalRead = 0;
            while (true)
            {
                int read = await ctx.Request.Body.ReadAsync(buf.AsMemory(0, buf.Length), ctx.RequestAborted).ConfigureAwait(false);
                if (read == 0)
                    break;
                totalRead += read;
                if (totalRead > MaxRequestBodyBytes)
                {
                    ctx.Response.StatusCode = StatusCodes.Status413PayloadTooLarge;
                    ctx.Response.ContentType = "application/json; charset=utf-8";
                    await ctx.Response.WriteAsync(BuildError(null, -32600, $"Payload Too Large: maximum MCP body size is {MaxRequestBodyBytes} bytes."), Encoding.UTF8, ctx.RequestAborted).ConfigureAwait(false);
                    return;
                }
                ms.Write(buf, 0, read);
            }
            rawBody = Encoding.UTF8.GetString(ms.GetBuffer(), 0, (int)ms.Length);
        }

        McpHttpResult result = HandlePostJson(rawBody);
        ctx.Response.StatusCode = result.StatusCode;
        ctx.Response.Headers["MCP-Protocol-Version"] = result.ProtocolVersion;

        if (result.JsonBody != null)
        {
            ctx.Response.ContentType = "application/json; charset=utf-8";
            await ctx.Response.WriteAsync(result.JsonBody, Encoding.UTF8, ctx.RequestAborted).ConfigureAwait(false);
        }
    }

    private static bool IsLoopbackHostHeader(string host)
    {
        if (string.Equals(host, "localhost", StringComparison.OrdinalIgnoreCase))
            return true;
        return System.Net.IPAddress.TryParse(host.Trim('[', ']'), out var ip)
               && GatewaySecurityPolicy.IsLoopbackBind(ip, listenAnyIp: false);
    }

    public async Task HandleHttpGetAsync(HttpContext ctx)
    {
        ctx.Response.StatusCode = StatusCodes.Status405MethodNotAllowed;
        ctx.Response.Headers["Allow"] = "POST, DELETE, OPTIONS";
        ctx.Response.Headers["MCP-Protocol-Version"] = DefaultProtocolVersion;
        ctx.Response.ContentType = "application/json; charset=utf-8";

        var payload = new JsonObject
        {
            ["error"] = "Method Not Allowed: send JSON-RPC 2.0 MCP requests via POST /mcp.",
            ["server"] = ServerName,
            ["version"] = ServerVersion,
            ["protocol_version"] = DefaultProtocolVersion,
            ["tools"] = new JsonArray("search_history", "get_turn", "get_session_summary", "list_sessions")
        };

        await ctx.Response.WriteAsync(payload.ToJsonString(JsonOpts), Encoding.UTF8, ctx.RequestAborted).ConfigureAwait(false);
    }

    public McpHttpResult HandlePostJson(string rawJson)
    {
        if (string.IsNullOrWhiteSpace(rawJson))
        {
            return new McpHttpResult(
                StatusCodes.Status400BadRequest,
                BuildError(null, -32700, "Parse error: empty request body."));
        }

        JsonNode? parsed;
        try
        {
            parsed = JsonNode.Parse(rawJson);
        }
        catch (JsonException ex)
        {
            return new McpHttpResult(
                StatusCodes.Status400BadRequest,
                BuildError(null, -32700, $"Parse error: {ex.Message}"));
        }

        if (parsed is JsonArray batch)
        {
            if (batch.Count == 0)
            {
                return new McpHttpResult(
                    StatusCodes.Status400BadRequest,
                    BuildError(null, -32600, "Invalid Request: empty JSON-RPC batch."));
            }
            if (batch.Count > MaxBatchSize)
            {
                return new McpHttpResult(
                    StatusCodes.Status400BadRequest,
                    BuildError(null, -32600, $"Invalid Request: JSON-RPC batch exceeds maximum size of {MaxBatchSize}."));
            }

            var responses = new JsonArray();
            string negotiatedVersion = DefaultProtocolVersion;
            foreach (JsonNode? item in batch)
            {
                if (item is not JsonObject obj)
                {
                    responses.Add(JsonNode.Parse(BuildError(null, -32600, "Invalid Request: batch item must be an object.")));
                    continue;
                }

                McpHttpResult single = HandleSingleObject(obj);
                negotiatedVersion = single.ProtocolVersion;
                if (single.JsonBody != null)
                {
                    responses.Add(JsonNode.Parse(single.JsonBody));
                }
            }

            return responses.Count == 0
                ? new McpHttpResult(StatusCodes.Status202Accepted, null, negotiatedVersion)
                : new McpHttpResult(StatusCodes.Status200OK, responses.ToJsonString(JsonOpts), negotiatedVersion);
        }

        if (parsed is not JsonObject root)
        {
            return new McpHttpResult(
                StatusCodes.Status400BadRequest,
                BuildError(null, -32600, "Invalid Request: JSON-RPC payload must be an object."));
        }

        return HandleSingleObject(root);
    }

    private McpHttpResult HandleSingleObject(JsonObject root)
    {
        JsonNode? idNode = root["id"];
        bool hasId = root.ContainsKey("id");
        string? jsonrpc = TryReadStringNode(root["jsonrpc"]);
        string? method = TryReadStringNode(root["method"]);

        if (!string.Equals(jsonrpc, "2.0", StringComparison.Ordinal) || string.IsNullOrWhiteSpace(method))
        {
            return new McpHttpResult(
                StatusCodes.Status400BadRequest,
                BuildError(idNode, -32600, "Invalid Request: requires jsonrpc='2.0' and non-empty string 'method'."));
        }

        // JSON-RPC notifications (no id) -> 202 Accepted with empty body per Streamable HTTP MCP spec
        if (!hasId || method.StartsWith("notifications/", StringComparison.Ordinal))
        {
            return new McpHttpResult(StatusCodes.Status202Accepted, null);
        }

        JsonObject? paramsObj = root["params"] as JsonObject;

        try
        {
            switch (method)
            {
                case "initialize":
                {
                    string? requestedVersion = TryReadStringNode(paramsObj?["protocolVersion"]);
                    string protocolVersion = requestedVersion != null && SupportedProtocolVersions.Contains(requestedVersion)
                        ? requestedVersion
                        : DefaultProtocolVersion;

                    var result = new JsonObject
                    {
                        ["protocolVersion"] = protocolVersion,
                        ["capabilities"] = new JsonObject
                        {
                            ["tools"] = new JsonObject
                            {
                                ["listChanged"] = false
                            }
                        },
                        ["serverInfo"] = new JsonObject
                        {
                            ["name"] = ServerName,
                            ["version"] = ServerVersion
                        }
                    };

                    return new McpHttpResult(StatusCodes.Status200OK, BuildSuccess(idNode, result), protocolVersion);
                }

                case "ping":
                    return new McpHttpResult(StatusCodes.Status200OK, BuildSuccess(idNode, new JsonObject()));

                case "tools/list":
                    return new McpHttpResult(StatusCodes.Status200OK, BuildSuccess(idNode, BuildToolsListResult()));

                case "tools/call":
                    return HandleToolCall(idNode, paramsObj);

                default:
                    return new McpHttpResult(
                        StatusCodes.Status200OK,
                        BuildError(idNode, -32601, $"Method not found: '{method}'."));
            }
        }
        catch (ArgumentException ex)
        {
            return new McpHttpResult(
                StatusCodes.Status200OK,
                BuildError(idNode, -32602, ex.Message));
        }
        catch (Exception ex)
        {
            return new McpHttpResult(
                StatusCodes.Status200OK,
                BuildError(idNode, -32603, $"Internal error: {ex.Message}"));
        }
    }

    private McpHttpResult HandleToolCall(JsonNode? idNode, JsonObject? paramsObj)
    {
        if (paramsObj == null)
        {
            return new McpHttpResult(
                StatusCodes.Status200OK,
                BuildError(idNode, -32602, "Invalid params: tools/call requires a params object with 'name'."));
        }

        string? toolName = TryReadStringNode(paramsObj["name"]);
        if (string.IsNullOrWhiteSpace(toolName))
        {
            return new McpHttpResult(
                StatusCodes.Status200OK,
                BuildError(idNode, -32602, "Invalid params: missing tool 'name'."));
        }

        JsonNode? rawArgs = paramsObj["arguments"];
        if (rawArgs != null && rawArgs is not JsonObject)
        {
            return new McpHttpResult(
                StatusCodes.Status200OK,
                BuildError(idNode, -32602, "Invalid params: 'arguments' must be a JSON object."));
        }

        JsonObject args = rawArgs as JsonObject ?? new JsonObject();

        string output;
        switch (toolName)
        {
            case "search_history":
            {
                string? query = TryGetString(args, "query");
                if (string.IsNullOrWhiteSpace(query))
                {
                    return new McpHttpResult(
                        StatusCodes.Status200OK,
                        BuildError(idNode, -32602, "Invalid params: 'search_history' requires non-empty string 'query'."));
                }

                string? sessionId = TryGetString(args, "session_id");
                string? toolFilter = TryGetString(args, "tool_filter");
                int topK = TryGetInt(args, "top_k", defaultValue: 5);
                output = _archive.SearchHistory(query, sessionId, topK, toolFilter);
                Interlocked.Increment(ref _totalCalls);
                break;
            }

            case "get_turn":
            {
                if (!TryGetRequiredInt(args, "turn_number", out int turnNumber))
                {
                    return new McpHttpResult(
                        StatusCodes.Status200OK,
                        BuildError(idNode, -32602, "Invalid params: 'get_turn' requires integer 'turn_number' >= 1."));
                }

                string? sessionId = TryGetString(args, "session_id");
                int maxChars = TryGetInt(args, "max_chars", defaultValue: SessionArchiveStore.MaxOutputChars);
                output = _archive.GetTurn(turnNumber, sessionId, maxChars);
                Interlocked.Increment(ref _totalCalls);
                break;
            }

            case "get_session_summary":
            {
                string? sessionId = TryGetString(args, "session_id");
                output = _archive.GetSessionSummary(sessionId);
                Interlocked.Increment(ref _totalCalls);
                break;
            }

            case "list_sessions":
            {
                int limit = TryGetInt(args, "limit", defaultValue: 10);
                output = _archive.ListSessions(limit);
                Interlocked.Increment(ref _totalCalls);
                break;
            }

            default:
                return new McpHttpResult(
                    StatusCodes.Status200OK,
                    BuildError(idNode, -32602, $"Unknown tool: '{toolName}'."));
        }

        string capped = SessionArchiveStore.EnforceMaxChars(output, SessionArchiveStore.MaxOutputChars);
        var callResult = new JsonObject
        {
            ["content"] = new JsonArray
            {
                new JsonObject
                {
                    ["type"] = "text",
                    ["text"] = capped
                }
            },
            ["isError"] = false
        };

        return new McpHttpResult(StatusCodes.Status200OK, BuildSuccess(idNode, callResult));
    }

    private static JsonObject BuildToolsListResult()
    {
        return new JsonObject
        {
            ["tools"] = new JsonArray
            {
                new JsonObject
                {
                    ["name"] = "search_history",
                    ["description"] = "Hybrid BM25+path+vector search over full evicted session turns and MemEx dreams (<=4000 chars).",
                    ["inputSchema"] = new JsonObject
                    {
                        ["type"] = "object",
                        ["properties"] = new JsonObject
                        {
                            ["query"] = new JsonObject { ["type"] = "string", ["description"] = "Search query, error code, symbol, or file path." },
                            ["session_id"] = new JsonObject { ["type"] = "string", ["description"] = "Optional session ID/prefix; defaults to latest active session." },
                            ["top_k"] = new JsonObject { ["type"] = "integer", ["description"] = "Max results (1-15, default 5)." },
                            ["tool_filter"] = new JsonObject { ["type"] = "string", ["description"] = "Optional tool name filter (e.g. bash, edit, read)." }
                        },
                        ["required"] = new JsonArray("query")
                    }
                },
                new JsonObject
                {
                    ["name"] = "get_turn",
                    ["description"] = "Fetch exact archived turn output, diff, or error by turn number (<=4000 chars).",
                    ["inputSchema"] = new JsonObject
                    {
                        ["type"] = "object",
                        ["properties"] = new JsonObject
                        {
                            ["turn_number"] = new JsonObject { ["type"] = "integer", ["description"] = "1-based turn number from search_history or get_session_summary." },
                            ["session_id"] = new JsonObject { ["type"] = "string", ["description"] = "Optional session ID/prefix; defaults to latest active session." },
                            ["max_chars"] = new JsonObject { ["type"] = "integer", ["description"] = "Max chars to return (100-4000, default 4000)." }
                        },
                        ["required"] = new JsonArray("turn_number")
                    }
                },
                new JsonObject
                {
                    ["name"] = "get_session_summary",
                    ["description"] = "Compact ledger of files touched, tool counts, errors, and compaction epochs for a session.",
                    ["inputSchema"] = new JsonObject
                    {
                        ["type"] = "object",
                        ["properties"] = new JsonObject
                        {
                            ["session_id"] = new JsonObject { ["type"] = "string", ["description"] = "Optional session ID/prefix; defaults to latest active session." }
                        }
                    }
                },
                new JsonObject
                {
                    ["name"] = "list_sessions",
                    ["description"] = "List recent archived root sessions with turn/epoch counts and top files.",
                    ["inputSchema"] = new JsonObject
                    {
                        ["type"] = "object",
                        ["properties"] = new JsonObject
                        {
                            ["limit"] = new JsonObject { ["type"] = "integer", ["description"] = "Max sessions to return (1-25, default 10)." }
                        }
                    }
                }
            }
        };
    }

    private static string? TryReadStringNode(JsonNode? node)
        => node is JsonValue val && val.TryGetValue<string>(out string? str) ? str : null;

    private static string? TryGetString(JsonObject args, string key)
    {
        if (!args.TryGetPropertyValue(key, out JsonNode? node) || node == null)
        {
            return null;
        }
        if (node is JsonValue val && val.TryGetValue<string>(out string? str))
        {
            return str;
        }
        throw new ArgumentException($"Invalid params: '{key}' must be a string.");
    }

    private static int TryGetInt(JsonObject args, string key, int defaultValue)
    {
        if (!args.TryGetPropertyValue(key, out JsonNode? node) || node == null)
        {
            return defaultValue;
        }
        if (node is JsonValue val && val.TryGetValue<int>(out int num))
        {
            return num;
        }
        throw new ArgumentException($"Invalid params: '{key}' must be an integer.");
    }

    private static bool TryGetRequiredInt(JsonObject args, string key, out int value)
    {
        value = 0;
        if (!args.TryGetPropertyValue(key, out JsonNode? node) || node == null)
        {
            return false;
        }
        if (node is JsonValue val && val.TryGetValue<int>(out int num))
        {
            value = num;
            return true;
        }
        return false;
    }

    private static string BuildSuccess(JsonNode? idNode, JsonNode result)
    {
        var resp = new JsonObject
        {
            ["jsonrpc"] = "2.0",
            ["id"] = idNode?.DeepClone(),
            ["result"] = result
        };
        return resp.ToJsonString(JsonOpts);
    }

    private static string BuildError(JsonNode? idNode, int code, string message)
    {
        var resp = new JsonObject
        {
            ["jsonrpc"] = "2.0",
            ["id"] = idNode?.DeepClone(),
            ["error"] = new JsonObject
            {
                ["code"] = code,
                ["message"] = message
            }
        };
        return resp.ToJsonString(JsonOpts);
    }
}
