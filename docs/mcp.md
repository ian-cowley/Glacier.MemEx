# Glacier.MemEx Streamable-HTTP MCP Setup (`POST /mcp`)

`Glacier.MemEx.Gateway` hosts a Streamable-HTTP JSON-RPC 2.0 MCP server (`McpEndpointHandler`) alongside its OpenAI-compatible proxy, exposing read-only session archive pull tools backed by `SessionArchiveStore`.

## 1. Build and Run the Gateway Host

```powershell
dotnet build src/Glacier.MemEx.Gateway/Glacier.MemEx.Gateway.csproj -c Release
```

Start the gateway pointing at an upstream OpenAI-compatible server:

```powershell
dotnet run --project src/Glacier.MemEx.Gateway/Glacier.MemEx.Gateway.csproj -c Release -- `
  --host 127.0.0.1 --port 8085 `
  --upstream http://127.0.0.1:8086 `
  --store ./memex_store.jsonl `
  --dream-idle-sec 300
```

## 2. Configure an MCP Client

Connect remote Streamable-HTTP MCP clients (such as OpenCode or Claude Desktop HTTP bridges) to `http://<gateway-host>:8085/mcp`:

```json
{
  "mcpServers": {
    "glacier-memex": {
      "type": "http",
      "url": "http://127.0.0.1:8085/mcp"
    }
  }
}
```

`McpEndpointHandler` negotiates protocol versions `2025-06-18`, `2025-03-26` (default), and `2024-11-05` via the `MCP-Protocol-Version` header, returns `202 Accepted` for JSON-RPC notifications, returns `405 Method Not Allowed` with tool discovery JSON on `GET /mcp`, and returns `204 No Content` on `DELETE /mcp`.

## 3. Exposed Tools (Hard-Capped `<= 4,000` Chars)

| Tool Name | Required Args | Optional Args | Purpose |
| :--- | :--- | :--- | :--- |
| `search_history` | `query` (`string`) | `session_id`, `top_k` (`1–15`, default `5`), `tool_filter` | Hybrid BM25 + file-path/symbol boost + `FastHash` search across archived turns and MemEx dreams |
| `get_turn` | `turn_number` (`integer >= 1`) | `session_id`, `max_chars` (`100–4000`, default `4000`) | Fetch exact archived turn output, diff, or error trace by turn number |
| `get_session_summary` | — | `session_id` | Return touched files, tool counts, errors, and compaction epochs for a session |
| `list_sessions` | — | `limit` (`1–25`, default `10`) | List recent archived root sessions with turn/epoch counts and top files |

## 4. Diagnostics

Inspect `GET /memex/status` on the gateway host to track `session_archive` (`sessions_archived`, `turns_archived`, `linked_epochs`) and `mcp_calls` counters in real time.
