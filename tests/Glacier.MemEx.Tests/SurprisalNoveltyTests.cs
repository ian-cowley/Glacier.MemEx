namespace Glacier.MemEx.Tests;

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Glacier.Bundle.Budgeting;
using Glacier.MemEx.Models;
using Glacier.MemEx.Recall;
using Xunit;

public sealed class SurprisalNoveltyTests
{
    [Fact]
    public void SurprisalNoveltyScorer_SeparatesNovelArchitecturalFactsFromRedundantBoilerplate()
    {
        var scorer = new SurprisalNoveltyScorer();
        string[] existing =
        [
            "User checked build status: dotnet test -c Release passed with 0 warnings and 0 errors.",
            "User checked build status: dotnet test -c Release passed with 0 warnings and 0 errors.",
            "User checked build status: dotnet test -c Release passed with 0 warnings and 0 errors.",
            "[INFO] HealthCheck worker-01 status=200 latency=1.2ms active_jobs=0",
            "[INFO] HealthCheck worker-01 status=200 latency=1.4ms active_jobs=0"
        ];

        NoveltyScoreResult dupBuild = scorer.ScoreNovelty(
            "User checked build status: dotnet test -c Release passed with 0 warnings and 0 errors.",
            existing);

        NoveltyScoreResult nearDupHeartbeat = scorer.ScoreNovelty(
            "[INFO] HealthCheck worker-01 status=200 latency=1.3ms active_jobs=0",
            existing);

        NoveltyScoreResult lowEntropySpam = scorer.ScoreNovelty(
            new string('a', 80),
            existing);

        NoveltyScoreResult novelArchitecture = scorer.ScoreNovelty(
            "Invariant: ClockProBufferPool must verify CRC32C page checksums on cold promotion to prevent silent corruption.",
            existing);

        Assert.False(dupBuild.IsNovel, $"Expected exact duplicate not novel (gain={dupBuild.CompressionGainRatio:F3}, bpb={dupBuild.BitsPerByte:F3})");
        Assert.False(nearDupHeartbeat.IsNovel, $"Expected near-duplicate not novel (gain={nearDupHeartbeat.CompressionGainRatio:F3}, bpb={nearDupHeartbeat.BitsPerByte:F3})");
        Assert.False(lowEntropySpam.IsNovel, $"Expected repetitive spam not novel (bpb={lowEntropySpam.BitsPerByte:F3})");

        Assert.True(novelArchitecture.IsNovel, $"Expected novel rule to be flagged novel (gain={novelArchitecture.CompressionGainRatio:F3}, bpb={novelArchitecture.BitsPerByte:F3})");
        Assert.True(novelArchitecture.CompressionGainRatio > dupBuild.CompressionGainRatio * 2.0);
        Assert.True(novelArchitecture.BitsPerByte > nearDupHeartbeat.BitsPerByte * 2.0);
    }

    [Fact]
    public async Task MemExEngine_OptInNoveltyScoring_StampsTracesAndBoostsNovelRecall()
    {
        // Default engine has novelty scoring disabled (zero regression on existing behavior)
        using (var defaultEngine = new MemExEngine(new MemExOptions
        {
            EnableNpuEmbeddings = false,
            AutoEmbedMissingVectors = false
        }))
        {
            var t = new EpisodicTrace { Id = "t0", Content = "Some episodic memory trace." };
            defaultEngine.StoreTrace(t);
            Assert.False(t.HasNoveltyScore);
            Assert.True(t.IsNovel);
        }

        // Opt-in engine stamps novelty on ingestion and supports WeightNovelty boost
        using var engine = new MemExEngine(new MemExOptions
        {
            EnableNpuEmbeddings = false,
            AutoEmbedMissingVectors = false,
            EnableSurprisalNoveltyScoring = true,
            WeightNovelty = 1.2f,
            WeightDecay = 0.0f,
            WeightVector = 0.0f,
            WeightGraph = 0.0f,
            WeightImportance = 0.1f,
            MaxPromptTokens = 512
        });

        long nowUs = 1_750_000_000_000_000L;

        // Seed repeated boilerplate traces
        for (int i = 0; i < 4; i++)
        {
            var bp = new EpisodicTrace
            {
                Id = $"bp-{i}",
                Content = "Routine polling check: cluster worker-01 status=OK cpu=5% mem=320MB.",
                TimestampUs = nowUs,
                BaseImportance = 2.0f
            };
            engine.StoreTrace(bp);
        }

        var redundant = new EpisodicTrace
        {
            Id = "bp-dup",
            Content = "Routine polling check: Helsinki VPS status=OK cpu=5% mem=320MB.",
            TimestampUs = nowUs,
            BaseImportance = 2.0f
        };
        await engine.StoreTraceAsync(redundant);

        var novel = new EpisodicTrace
        {
            Id = "novel-rule",
            Content = "CRITICAL RULE: Never unpin PinnedHostBuffer before cuStreamSynchronize; async DMA reads freed host pages.",
            TimestampUs = nowUs,
            BaseImportance = 2.0f
        };
        await engine.StoreTraceAsync(novel);

        Assert.True(redundant.HasNoveltyScore);
        Assert.False(redundant.IsNovel);
        Assert.True(novel.HasNoveltyScore);
        Assert.True(novel.IsNovel);
        Assert.True(novel.CompressionGainRatio > redundant.CompressionGainRatio);

        // Non-mutating EvaluateNovelty check
        NoveltyScoreResult preview = engine.EvaluateNovelty(new EpisodicTrace
        {
            Id = "preview-new",
            Content = "Zero-allocation FWHT 1-bit quantization achieved 3.4x speedup with AVX-512."
        });
        Assert.True(preview.IsNovel);
        Assert.Equal(6, engine.Count);

        // Query with tight budget (enough for 1 trace + header) -> novel trace should outrank redundant boilerplate
        MemoryQueryResult query = engine.Query("status", ReadOnlySpan<float>.Empty, currentTimestampUs: nowUs, maxTokens: 55);
        Assert.NotEmpty(query.SelectedTraces);
        Assert.Equal("novel-rule", query.SelectedTraces[0].Id);
    }

    [Fact]
    public void RankConsolidationByInformationGain_BoostsSignalToNoiseAndPrunesDuplicates()
    {
        using var engine = new MemExEngine(new MemExOptions
        {
            EnableNpuEmbeddings = false,
            AutoEmbedMissingVectors = false
        });

        long nowUs = 1_750_000_000_000_000L;

        // 10 repetitive boilerplate traces with slightly higher recency/importance
        for (int i = 0; i < 10; i++)
        {
            engine.StoreTrace(new EpisodicTrace
            {
                Id = $"noise-{i}",
                Content = $"[Telemetry] Worker heartbeat cycle #{i % 2}: status=200 OK queue_depth=0 latency_ms=1.1",
                TimestampUs = nowUs - (i * 1_000_000L),
                BaseImportance = 2.5f
            });
        }

        // 4 genuinely distinct high-information engineering rules
        var rules = new (string Id, string Text)[]
        {
            ("rule-1", "Architectural law: Probe amdhip64_7.dll before legacy HIP 5.7 to prevent >=12-arg kernel crashes."),
            ("rule-2", "Bug fix: VulkanMegaArena must select HOST_CACHED slabs for CPU logit readback on unified memory."),
            ("rule-3", "Security policy: Run python scripts/security_check.py before every git commit or NuGet publish."),
            ("rule-4", "Performance finding: PPM-C byte-level adaptive Markov scoring runs in O(N) with zero reflection for Native AOT.")
        };

        for (int i = 0; i < rules.Length; i++)
        {
            engine.StoreTrace(new EpisodicTrace
            {
                Id = rules[i].Id,
                Content = rules[i].Text,
                TimestampUs = nowUs - (30_000_000L + i * 1_000_000L),
                BaseImportance = 2.5f
            });
        }

        // Baseline ExportConsolidationCandidates (no information-gain dedup) returns mostly noise in top 5
        IReadOnlyList<EpisodicTrace> baselineTop5 = engine.ExportConsolidationCandidates(maxCount: 5, currentTimestampUs: nowUs);
        int baselineRuleCount = baselineTop5.Count(t => t.Id.StartsWith("rule-", StringComparison.Ordinal));

        // MDL Information-Gain ranking prunes duplicates and retains all 4 unique architectural rules!
        IReadOnlyList<RankedConsolidationCandidate> ranked = engine.RankConsolidationByInformationGain(
            maxCount: 6,
            minCompressionGainRatio: 0.50,
            currentTimestampUs: nowUs);

        int rankedRuleCount = ranked.Count(r => r.Trace.Id.StartsWith("rule-", StringComparison.Ordinal));
        int rankedNoiseCount = ranked.Count(r => r.Trace.Id.StartsWith("noise-", StringComparison.Ordinal));

        Assert.Equal(4, rankedRuleCount);
        Assert.True(rankedRuleCount > baselineRuleCount,
            $"Expected MDL ranking ({rankedRuleCount} rules) > baseline ({baselineRuleCount} rules)");
        Assert.True(rankedNoiseCount <= 2,
            $"Expected duplicate noise cluster collapsed to <= 2 representatives, got {rankedNoiseCount}");

        // Conditioning on existing consolidated dreams should suppress an already-known rule
        var existingDream = new EpisodicTrace
        {
            Id = "dream-existing",
            Content = rules[0].Text
        };

        IReadOnlyList<RankedConsolidationCandidate> rankedWithBg = engine.RankConsolidationByInformationGain(
            maxCount: 6,
            minCompressionGainRatio: 0.50,
            existingBackground: [existingDream],
            currentTimestampUs: nowUs);

        Assert.DoesNotContain(rankedWithBg, r => r.Trace.Id == "rule-1");
        Assert.Contains(rankedWithBg, r => r.Trace.Id == "rule-2");
        Assert.Contains(rankedWithBg, r => r.Trace.Id == "rule-3");
        Assert.Contains(rankedWithBg, r => r.Trace.Id == "rule-4");
    }

    [Fact]
    public void SurprisalNoveltyScorer_SupportsPluggableNeuralStyleScorer()
    {
        var customScorer = new FixedSurprisalScorer();
        using var engine = new MemExEngine(new MemExOptions
        {
            EnableNpuEmbeddings = false,
            AutoEmbedMissingVectors = false,
            EnableSurprisalNoveltyScoring = true,
            SurprisalScorer = customScorer
        });

        var trace = new EpisodicTrace
        {
            Id = "custom-1",
            Content = "Neural surprisal test payload"
        };

        engine.StoreTrace(trace);
        Assert.True(trace.HasNoveltyScore);
        Assert.True(trace.IsNovel);
        Assert.True(customScorer.CallCount >= 1);
    }

    [Fact]
    public void RankByInformationGain_SubThresholdHighImportanceCandidateDoesNotBlockLowerImportanceNovelCandidate()
    {
        // High-importance/high-bpb candidate has gainRatio = 0.45 (< minGain 0.50), combined = 6.0 * 0.45 * 1.0 = 2.70.
        // Lower-importance candidate has gainRatio = 0.95 (>= minGain 0.50), combined = 4.0 * 0.95 * 0.64 = 2.432.
        // The sub-threshold candidate must be skipped inside the inner loop rather than prematurely terminating selection.
        var controlledScorer = new ControlledGainScorer();
        var noveltyScorer = new SurprisalNoveltyScorer(controlledScorer);

        var bg = new EpisodicTrace { Id = "bg", Content = "BACKGROUND_CONTEXT" };
        var subThresholdHighImp = new EpisodicTrace
        {
            Id = "sub-threshold-high-imp",
            Content = "HIGH_IMP_SUBTHRESHOLD",
            BaseImportance = 5.0f
        };
        var validLowImp = new EpisodicTrace
        {
            Id = "valid-low-imp",
            Content = "LOW_IMP_VALID_NOVEL",
            BaseImportance = 0.5f
        };

        IReadOnlyList<RankedConsolidationCandidate> ranked = noveltyScorer.RankByInformationGain(
            [subThresholdHighImp, validLowImp],
            existingBackground: [bg],
            minCompressionGainRatio: 0.50);

        Assert.Single(ranked);
        Assert.Equal("valid-low-imp", ranked[0].Trace.Id);
        Assert.True(ranked[0].CompressionGainRatio >= 0.50);
    }

    [Fact]
    public void SurprisalNoveltyScorer_HandlesNonFiniteScorerOutputsSafely()
    {
        var nanScorer = new NonFiniteScorer();
        var noveltyScorer = new SurprisalNoveltyScorer(nanScorer);

        NoveltyScoreResult result = noveltyScorer.ScoreNovelty("test payload", ["existing"]);
        Assert.Equal(0.0, result.SurprisalBits);
        Assert.Equal(0.0, result.BitsPerByte);
        Assert.Equal(0.0, result.CompressionGainRatio);
        Assert.False(result.IsNovel);

        var trace = new EpisodicTrace { Id = "nan-1", Content = "test payload" };
        IReadOnlyList<RankedConsolidationCandidate> ranked = noveltyScorer.RankByInformationGain(
            [trace],
            existingBackground: [new EpisodicTrace { Id = "bg", Content = "existing" }],
            minCompressionGainRatio: 0.1);
        Assert.Empty(ranked);
    }

    private sealed class ControlledGainScorer : ITokenSurprisalScorer
    {
        public double ScoreSurprisalBits(ReadOnlySpan<char> text, ReadOnlySpan<char> context = default)
        {
            bool hasContext = !context.IsEmpty;
            if (text.SequenceEqual("HIGH_IMP_SUBTHRESHOLD"))
            {
                // Unconditional = 13.333 bpb; conditional = 6.0 bpb -> gainRatio = 0.45 (< 0.50)
                return hasContext ? text.Length * 6.0 : text.Length * (6.0 / 0.45);
            }
            if (text.SequenceEqual("LOW_IMP_VALID_NOVEL"))
            {
                // Unconditional = 4.2105 bpb; conditional = 4.0 bpb -> gainRatio = 0.95 (>= 0.50)
                return hasContext ? text.Length * 4.0 : text.Length * (4.0 / 0.95);
            }
            return text.Length * 4.0;
        }

        public IReadOnlyList<ScoredTextSpan> ScoreSpans(string text, ReadOnlySpan<char> context = default) =>
            [new ScoredTextSpan(0, text.Length, ScoreSurprisalBits(text, context), 4.0)];
    }

    private sealed class NonFiniteScorer : ITokenSurprisalScorer
    {
        public double ScoreSurprisalBits(ReadOnlySpan<char> text, ReadOnlySpan<char> context = default) =>
            context.IsEmpty ? double.PositiveInfinity : double.NaN;

        public IReadOnlyList<ScoredTextSpan> ScoreSpans(string text, ReadOnlySpan<char> context = default) =>
            [new ScoredTextSpan(0, text.Length, double.NaN, double.PositiveInfinity)];
    }

    private sealed class FixedSurprisalScorer : ITokenSurprisalScorer
    {
        public int CallCount { get; private set; }

        public double ScoreSurprisalBits(ReadOnlySpan<char> text, ReadOnlySpan<char> context = default)
        {
            CallCount++;
            return text.Length * 4.5;
        }

        public IReadOnlyList<ScoredTextSpan> ScoreSpans(string text, ReadOnlySpan<char> context = default)
        {
            CallCount++;
            return [new ScoredTextSpan(0, text.Length, text.Length * 4.5, 4.5)];
        }
    }
}
