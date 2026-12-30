namespace Glacier.MemEx.Tests;

using Glacier.MemEx.Routing;
using Xunit;

public sealed class MemoryTierRouterTests
{
    [Fact]
    public void Classify_SeparatesExactFactsFromConventionLoraCandidates()
    {
        var router = new MemoryTierRouter();

        var exact = router.Classify("Server listens on https://node.example.invalid:8088 with timeout=30000ms.");
        Assert.Equal(MemoryStorageTier.ExactFact, exact.Tier);

        var conv = router.Classify("Always prefer concise terse naming style and avoid verbose comments.");
        Assert.Equal(MemoryStorageTier.ConventionLora, conv.Tier);

        var catFact = router.Classify("Keep this item.", category: "benchmark");
        Assert.Equal(MemoryStorageTier.ExactFact, catFact.Tier);

        var catConv = router.Classify("Keep this item.", category: "style");
        Assert.Equal(MemoryStorageTier.ConventionLora, catConv.Tier);
    }

    [Fact]
    public void Classify_HonorsCustomOverrideClassifier()
    {
        var router = new MemoryTierRouter(text =>
            text.Contains("force-lora", System.StringComparison.Ordinal)
                ? new MemoryTierDecision(MemoryStorageTier.ConventionLora, "custom", 1.0)
                : null);

        var res = router.Classify("force-lora https://example.com:8443");
        Assert.Equal(MemoryStorageTier.ConventionLora, res.Tier);
        Assert.Equal("custom", res.Reason);
    }
}
