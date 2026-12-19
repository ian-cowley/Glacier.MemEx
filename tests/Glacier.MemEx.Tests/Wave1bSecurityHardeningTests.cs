using Glacier.MemEx.Gateway;
using Microsoft.AspNetCore.Http;
using Xunit;

namespace Glacier.MemEx.Tests;

public sealed class Wave1bSecurityHardeningTests
{
    [Fact]
    public async Task McpEndpointHandler_RejectsDisallowedOriginAndDnsRebindingHost()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"memex-sec-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var archive = new SessionArchiveStore(Path.Combine(tempDir, "store.jsonl"));
            var handler = new McpEndpointHandler(archive, allowedOrigins: ["https://allowed.example"]);

            var badOriginCtx = new DefaultHttpContext();
            badOriginCtx.Request.Method = "POST";
            badOriginCtx.Request.Headers.Origin = "https://evil.example";
            badOriginCtx.Response.Body = new MemoryStream();
            await handler.HandleHttpPostAsync(badOriginCtx);
            Assert.Equal(StatusCodes.Status403Forbidden, badOriginCtx.Response.StatusCode);

            var badHostCtx = new DefaultHttpContext();
            badHostCtx.Request.Method = "POST";
            badHostCtx.Connection.LocalIpAddress = System.Net.IPAddress.Loopback;
            badHostCtx.Request.Host = new HostString("evil-rebind.example", 8080);
            badHostCtx.Response.Body = new MemoryStream();
            await handler.HandleHttpPostAsync(badHostCtx);
            Assert.Equal(StatusCodes.Status403Forbidden, badHostCtx.Response.StatusCode);
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public async Task MemExStore_RememberAsync_RejectsNonFiniteImportance(float importance)
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"memex-imp-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            using var store = new MemExStore(Path.Combine(tempDir, "store.jsonl"));
            await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() =>
                store.RememberAsync(
                    content: "test memory",
                    entities: null,
                    breadcrumbs: null,
                    importance: importance));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }
}
