using System.Text.Json.Nodes;
using System.Text.Json.Serialization;

namespace Glacier.MemEx.Gateway;

[JsonSourceGenerationOptions(
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    WriteIndented = false)]
[JsonSerializable(typeof(JsonObject))]
[JsonSerializable(typeof(JsonArray))]
[JsonSerializable(typeof(RememberRequest))]
[JsonSerializable(typeof(StoredMemoryRecord))]
[JsonSerializable(typeof(List<StoredMemoryRecord>))]
[JsonSerializable(typeof(IReadOnlyList<StoredMemoryRecord>))]
[JsonSerializable(typeof(string))]
internal sealed partial class GatewayJsonContext : JsonSerializerContext
{
}
