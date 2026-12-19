using System.Net;
using Glacier.MemEx.Gateway;
using Xunit;

namespace Glacier.MemEx.Tests;

public sealed class GatewaySecurityPolicyTests
{
    [Fact]
    public void DefaultListenHost_IsLoopback()
    {
        Assert.Equal("127.0.0.1", GatewaySecurityPolicy.DefaultListenHost);
        Assert.True(GatewaySecurityPolicy.TryResolveBindAddress(
            GatewaySecurityPolicy.DefaultListenHost,
            out IPAddress? addr,
            out bool anyIp,
            out string? err));
        Assert.Null(err);
        Assert.NotNull(addr);
        Assert.False(anyIp);
        Assert.True(GatewaySecurityPolicy.IsLoopbackBind(addr!, anyIp));
    }

    [Theory]
    [InlineData("0.0.0.0", true)]
    [InlineData("*", true)]
    [InlineData("::", true)]
    [InlineData("192.168.1.50", false)]
    public void NonLoopbackBind_RequiresApiKeyOrExplicitOverride(string host, bool expectAnyIp)
    {
        Assert.True(GatewaySecurityPolicy.TryResolveBindAddress(host, out IPAddress? addr, out bool anyIp, out string? err));
        Assert.Null(err);
        Assert.Equal(expectAnyIp, anyIp);
        Assert.False(GatewaySecurityPolicy.IsLoopbackBind(addr!, anyIp));

        Assert.NotNull(GatewaySecurityPolicy.ValidateStartupSecurity(addr!, anyIp, apiKey: null, allowUnauthenticatedLan: false));
        Assert.NotNull(GatewaySecurityPolicy.ValidateStartupSecurity(addr!, anyIp, apiKey: "   ", allowUnauthenticatedLan: false));
        string configuredValue = Convert.ToHexString(System.Security.Cryptography.RandomNumberGenerator.GetBytes(12));
        Assert.Null(GatewaySecurityPolicy.ValidateStartupSecurity(addr!, anyIp, apiKey: configuredValue, allowUnauthenticatedLan: false));
        Assert.Null(GatewaySecurityPolicy.ValidateStartupSecurity(addr!, anyIp, apiKey: null, allowUnauthenticatedLan: true));
    }

    [Theory]
    [InlineData("localhost")]
    [InlineData("127.0.0.1")]
    [InlineData("::1")]
    [InlineData("::ffff:127.0.0.1")]
    public void LoopbackBind_AllowedWithoutApiKey(string host)
    {
        Assert.True(GatewaySecurityPolicy.TryResolveBindAddress(host, out IPAddress? addr, out bool anyIp, out string? err));
        Assert.Null(err);
        Assert.True(GatewaySecurityPolicy.IsLoopbackBind(addr!, anyIp));
        Assert.Null(GatewaySecurityPolicy.ValidateStartupSecurity(addr!, anyIp, apiKey: null, allowUnauthenticatedLan: false));
    }

    [Fact]
    public void InvalidHost_FailsResolution()
    {
        Assert.False(GatewaySecurityPolicy.TryResolveBindAddress("not-an-ip-host", out _, out _, out string? err));
        Assert.NotNull(err);
        Assert.False(GatewaySecurityPolicy.TryResolveBindAddress("   ", out _, out _, out err));
        Assert.NotNull(err);
    }

    [Fact]
    public void VerifyBearerOrApiKey_ConstantTimeChecksBothHeaders()
    {
        const string expected = "tok_test_value_12345";
        Assert.True(GatewaySecurityPolicy.VerifyBearerOrApiKey($"Bearer {expected}", null, expected));
        Assert.True(GatewaySecurityPolicy.VerifyBearerOrApiKey($"bearer {expected}", null, expected));
        Assert.True(GatewaySecurityPolicy.VerifyBearerOrApiKey(null, expected, expected));
        Assert.False(GatewaySecurityPolicy.VerifyBearerOrApiKey($"Bearer wrong", null, expected));
        Assert.False(GatewaySecurityPolicy.VerifyBearerOrApiKey(null, "wrong", expected));
        Assert.False(GatewaySecurityPolicy.VerifyBearerOrApiKey($"Basic {expected}", null, expected));
        Assert.False(GatewaySecurityPolicy.VerifyBearerOrApiKey(null, null, expected));
    }

    [Fact]
    public void ResolveAllowedCorsOrigin_DefaultsToLoopbackOnly()
    {
        Assert.Equal("http://127.0.0.1:8085", GatewaySecurityPolicy.ResolveAllowedCorsOrigin("http://127.0.0.1:8085", null));
        Assert.Equal("http://localhost:3000", GatewaySecurityPolicy.ResolveAllowedCorsOrigin("http://localhost:3000", null));
        Assert.Equal("https://[::1]:5173", GatewaySecurityPolicy.ResolveAllowedCorsOrigin("https://[::1]:5173", null));
        Assert.Null(GatewaySecurityPolicy.ResolveAllowedCorsOrigin("https://evil.example", null));
        Assert.Null(GatewaySecurityPolicy.ResolveAllowedCorsOrigin("null", null));

        string[] explicitOrigins = ["https://app.internal.local"];
        Assert.Equal("https://app.internal.local", GatewaySecurityPolicy.ResolveAllowedCorsOrigin("https://app.internal.local", explicitOrigins));
        Assert.Null(GatewaySecurityPolicy.ResolveAllowedCorsOrigin("http://localhost:3000", explicitOrigins));
    }
}
