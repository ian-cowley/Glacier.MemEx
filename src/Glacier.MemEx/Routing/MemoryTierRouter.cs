namespace Glacier.MemEx.Routing;

using System;

/// <summary>
/// Pillar 26 split between exact factual retrieval memory and style/convention LoRA consolidation.
/// </summary>
public enum MemoryStorageTier : byte
{
    /// <summary>Exact facts, identifiers, paths, numbers, versions, or API contracts kept in verbatim retrieval storage.</summary>
    ExactFact = 0,

    /// <summary>Recurring conventions, coding style preferences, and behavioral norms eligible for LoRA weight consolidation.</summary>
    ConventionLora = 1,
}

public sealed record MemoryTierDecision(
    MemoryStorageTier Tier,
    string Reason,
    double Confidence);

/// <summary>
/// Deterministic router classifying memory entries into <see cref="MemoryStorageTier.ExactFact"/>
/// vs <see cref="MemoryStorageTier.ConventionLora"/> (with an optional custom classifier hook).
/// </summary>
public sealed class MemoryTierRouter
{
    private static readonly string[] ExactFactMarkers =
    [
        "version ", "port ", "http://", "https://", "file://", "pr #", "sha ", "commit ",
        "api key", "endpoint", "timeout", "threshold", "equals ", "=", "0x", ".csproj", ".cs", ".py"
    ];

    private static readonly string[] ConventionMarkers =
    [
        "always ", "never ", "prefer ", "avoid ", "convention", "style", "tone", "format ",
        "workflow", "habit", "naming ", "indent", "concise", "terse", "rule of thumb", "pattern"
    ];

    private readonly Func<string, MemoryTierDecision?>? _customClassifier;

    public MemoryTierRouter(Func<string, MemoryTierDecision?>? customClassifier = null)
    {
        _customClassifier = customClassifier;
    }

    public MemoryTierDecision Classify(string? content, string? category = null)
    {
        string text = content?.Trim() ?? string.Empty;
        if (text.Length == 0)
            return new MemoryTierDecision(MemoryStorageTier.ExactFact, "empty-defaults-exact", 0.5);

        if (_customClassifier is not null)
        {
            MemoryTierDecision? custom = _customClassifier(text);
            if (custom is not null)
                return custom;
        }

        if (!string.IsNullOrWhiteSpace(category))
        {
            string cat = category.Trim().ToLowerInvariant();
            if (cat is "convention" or "style" or "preference" or "workflow" or "behavior" or "lora")
                return new MemoryTierDecision(MemoryStorageTier.ConventionLora, $"category:{cat}", 0.9);
            if (cat is "fact" or "exact" or "config" or "endpoint" or "credential" or "measurement" or "benchmark")
                return new MemoryTierDecision(MemoryStorageTier.ExactFact, $"category:{cat}", 0.9);
        }

        string lower = text.ToLowerInvariant();
        int exactScore = CountHits(lower, ExactFactMarkers);
        int convScore = CountHits(lower, ConventionMarkers);

        // Digit-dense entries (ports, versions, benchmark numbers, IDs) always stay exact.
        int digits = 0;
        for (int i = 0; i < text.Length; i++)
            if (text[i] is >= '0' and <= '9') digits++;
        if (digits >= 4)
            exactScore += 2;

        if (convScore > exactScore && convScore > 0)
        {
            double conf = Math.Min(0.95, 0.6 + 0.1 * (convScore - exactScore));
            return new MemoryTierDecision(MemoryStorageTier.ConventionLora, "convention-signal", conf);
        }

        double exactConf = exactScore > 0 ? Math.Min(0.95, 0.65 + 0.1 * exactScore) : 0.55;
        return new MemoryTierDecision(MemoryStorageTier.ExactFact, exactScore > 0 ? "exact-fact-signal" : "conservative-default", exactConf);
    }

    private static int CountHits(string lower, string[] markers)
    {
        int hits = 0;
        for (int i = 0; i < markers.Length; i++)
        {
            if (lower.Contains(markers[i], StringComparison.Ordinal))
                hits++;
        }
        return hits;
    }
}
