namespace Glacier.MemEx.Recall;

using System;
using System.Collections.Generic;
using System.Text;
using Glacier.Bundle.Budgeting;
using Glacier.MemEx.Models;

/// <summary>
/// Information-theoretic novelty evaluation for an episodic memory trace under Minimum Description Length (MDL).
/// </summary>
public readonly record struct NoveltyScoreResult(
    double SurprisalBits,
    double BitsPerByte,
    double UnconditionalBitsPerByte,
    double CompressionGainRatio,
    bool IsNovel);

/// <summary>
/// A consolidation candidate ranked by marginal information gain (conditional surprisal) for Sleep Consolidation.
/// </summary>
public readonly record struct RankedConsolidationCandidate(
    EpisodicTrace Trace,
    double InformationGainBits,
    double BitsPerByte,
    double CompressionGainRatio,
    double CombinedScore);

/// <summary>
/// Minimum Description Length (MDL) / compression-gain scorer for episodic memory.
/// Measures conditional surprisal (<c>-log2 P(trace | existing_memories)</c>) in bits per byte
/// using either a pluggable <see cref="ITokenSurprisalScorer"/> (e.g. a neural model from Glacier.Inference)
/// or the built-in zero-dependency <see cref="AdaptiveMarkovSurprisalScorer"/>.
/// </summary>
public sealed class SurprisalNoveltyScorer
{
    /// <summary>
    /// Default minimum conditional-to-unconditional compression ratio required to classify a trace as novel.
    /// </summary>
    public const double DefaultNoveltyThreshold = 0.45;

    /// <summary>
    /// Default minimum conditional surprisal (bits per UTF-8 byte) required to classify a trace as novel.
    /// </summary>
    public const double DefaultMinBitsPerByte = 1.8;

    /// <summary>
    /// Default maximum number of context characters conditioned on when scoring against existing memories.
    /// </summary>
    public const int DefaultMaxContextChars = 65_536;

    private readonly ITokenSurprisalScorer _scorer;

    public double NoveltyThreshold { get; }
    public double MinBitsPerByte { get; }
    public int MaxContextChars { get; }

    public SurprisalNoveltyScorer(
        ITokenSurprisalScorer? scorer = null,
        double noveltyThreshold = DefaultNoveltyThreshold,
        double minBitsPerByte = DefaultMinBitsPerByte,
        int maxContextChars = DefaultMaxContextChars)
    {
        if (double.IsNaN(noveltyThreshold) || noveltyThreshold < 0.0 || noveltyThreshold > 1.5)
        {
            throw new ArgumentOutOfRangeException(nameof(noveltyThreshold), "NoveltyThreshold must be between 0.0 and 1.5.");
        }
        if (double.IsNaN(minBitsPerByte) || minBitsPerByte < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(minBitsPerByte), "MinBitsPerByte must be non-negative.");
        }
        if (maxContextChars < 256)
        {
            throw new ArgumentOutOfRangeException(nameof(maxContextChars), "MaxContextChars must be at least 256.");
        }

        _scorer = scorer ?? AdaptiveMarkovSurprisalScorer.Default;
        NoveltyThreshold = noveltyThreshold;
        MinBitsPerByte = minBitsPerByte;
        MaxContextChars = maxContextChars;
    }

    /// <summary>
    /// Scores the conditional novelty (compression gain) of <paramref name="candidateContent"/>
    /// given <paramref name="existingMemories"/>.
    /// </summary>
    public NoveltyScoreResult ScoreNovelty(string candidateContent, IEnumerable<string>? existingMemories = null)
    {
        if (string.IsNullOrWhiteSpace(candidateContent))
        {
            return new NoveltyScoreResult(0.0, 0.0, 0.0, 0.0, false);
        }

        string trimmed = candidateContent.Trim();
        int byteCount = Encoding.UTF8.GetByteCount(trimmed);
        if (byteCount <= 0)
        {
            return new NoveltyScoreResult(0.0, 0.0, 0.0, 0.0, false);
        }

        string context = BuildContextBuffer(existingMemories, MaxContextChars);
        double unconditionalBits = SanitizeBits(_scorer.ScoreSurprisalBits(trimmed.AsSpan()));
        double conditionalBits = context.Length > 0
            ? SanitizeBits(_scorer.ScoreSurprisalBits(trimmed.AsSpan(), context.AsSpan()))
            : unconditionalBits;

        double bitsPerByte = conditionalBits / byteCount;
        double unconditionalBpb = unconditionalBits / byteCount;
        double gainRatio = unconditionalBits > 1e-9
            ? Math.Clamp(conditionalBits / unconditionalBits, 0.0, 1.5)
            : 0.0;

        bool isNovel = gainRatio >= NoveltyThreshold && bitsPerByte >= MinBitsPerByte;
        return new NoveltyScoreResult(conditionalBits, bitsPerByte, unconditionalBpb, gainRatio, isNovel);
    }

    /// <summary>
    /// Scores the conditional novelty of <paramref name="candidate"/> against <paramref name="existingTraces"/>,
    /// automatically excluding any existing trace with the same <see cref="EpisodicTrace.Id"/>.
    /// </summary>
    public NoveltyScoreResult ScoreNovelty(EpisodicTrace candidate, IEnumerable<EpisodicTrace>? existingTraces = null)
    {
        ArgumentNullException.ThrowIfNull(candidate);

        if (existingTraces == null)
        {
            return ScoreNovelty(candidate.Content, existingMemories: null);
        }

        return ScoreNovelty(candidate.Content, EnumerateOtherContents(existingTraces, candidate.Id));
    }

    /// <summary>
    /// Greedy submodular MDL selection for Sleep Consolidation: iteratively selects the trace with the
    /// highest marginal information gain conditioned on <paramref name="existingBackground"/> and all
    /// previously selected traces, pruning near-duplicate boilerplate below <paramref name="minCompressionGainRatio"/>.
    /// </summary>
    public IReadOnlyList<RankedConsolidationCandidate> RankByInformationGain(
        IReadOnlyList<EpisodicTrace> candidates,
        IEnumerable<EpisodicTrace>? existingBackground = null,
        double? minCompressionGainRatio = null,
        int? maxCount = null)
    {
        ArgumentNullException.ThrowIfNull(candidates);

        if (candidates.Count == 0)
        {
            return [];
        }

        int limit = maxCount.HasValue ? Math.Min(maxCount.Value, candidates.Count) : candidates.Count;
        if (limit <= 0)
        {
            return [];
        }

        double minGain = minCompressionGainRatio ?? 0.0;

        var pool = new List<(EpisodicTrace Trace, string Trimmed, int ByteCount, double UnconditionalBits, double ImportanceFactor)>(candidates.Count);
        for (int i = 0; i < candidates.Count; i++)
        {
            EpisodicTrace t = candidates[i];
            if (t == null || string.IsNullOrWhiteSpace(t.Content))
            {
                continue;
            }

            string trimmed = t.Content.Trim();
            int bytes = Encoding.UTF8.GetByteCount(trimmed);
            if (bytes <= 0)
            {
                continue;
            }

            double uncond = Math.Max(1e-9, SanitizeBits(_scorer.ScoreSurprisalBits(trimmed.AsSpan())));
            double imp = Math.Clamp(t.BaseImportance, 0.1f, 5.0f) / 5.0;
            double impFactor = 0.6 + (0.4 * imp);
            pool.Add((t, trimmed, bytes, uncond, impFactor));
        }

        if (pool.Count == 0)
        {
            return [];
        }

        var contextSb = new StringBuilder(Math.Min(MaxContextChars, 4096));
        if (existingBackground != null)
        {
            foreach (EpisodicTrace bg in existingBackground)
            {
                if (bg == null || string.IsNullOrWhiteSpace(bg.Content)) continue;
                AppendBounded(contextSb, bg.Content.Trim(), MaxContextChars);
                if (contextSb.Length >= MaxContextChars) break;
            }
        }

        bool[] used = new bool[pool.Count];
        var ranked = new List<RankedConsolidationCandidate>(Math.Min(limit, pool.Count));

        for (int step = 0; step < limit; step++)
        {
            string currentContext = contextSb.Length > 0 ? contextSb.ToString() : string.Empty;
            ReadOnlySpan<char> ctxSpan = currentContext.AsSpan();

            int bestIdx = -1;
            double bestCombined = double.NegativeInfinity;
            double bestCondBits = 0.0;
            double bestBpb = 0.0;
            double bestGain = 0.0;

            for (int i = 0; i < pool.Count; i++)
            {
                if (used[i]) continue;

                var item = pool[i];
                double condBits = ctxSpan.IsEmpty
                    ? item.UnconditionalBits
                    : SanitizeBits(_scorer.ScoreSurprisalBits(item.Trimmed.AsSpan(), ctxSpan));

                double bpb = condBits / item.ByteCount;
                double gainRatio = Math.Clamp(condBits / item.UnconditionalBits, 0.0, 1.5);
                if (minGain > 0.0 && gainRatio < minGain)
                {
                    continue;
                }

                double combined = bpb * gainRatio * item.ImportanceFactor;

                if (combined > bestCombined)
                {
                    bestCombined = combined;
                    bestIdx = i;
                    bestCondBits = condBits;
                    bestBpb = bpb;
                    bestGain = gainRatio;
                }
            }

            if (bestIdx < 0)
            {
                break;
            }

            used[bestIdx] = true;
            var winner = pool[bestIdx];
            ranked.Add(new RankedConsolidationCandidate(
                winner.Trace,
                bestCondBits,
                bestBpb,
                bestGain,
                bestCombined));

            AppendBounded(contextSb, winner.Trimmed, MaxContextChars);
        }

        return ranked;
    }

    private static double SanitizeBits(double bits) =>
        double.IsFinite(bits) && bits > 0.0 ? bits : 0.0;

    private static IEnumerable<string> EnumerateOtherContents(IEnumerable<EpisodicTrace> traces, string excludeId)
    {
        foreach (EpisodicTrace trace in traces)
        {
            if (trace != null &&
                !string.Equals(trace.Id, excludeId, StringComparison.Ordinal) &&
                !string.IsNullOrWhiteSpace(trace.Content))
            {
                yield return trace.Content;
            }
        }
    }

    private static string BuildContextBuffer(IEnumerable<string>? memories, int maxChars)
    {
        if (memories == null)
        {
            return string.Empty;
        }

        var sb = new StringBuilder(Math.Min(maxChars, 4096));
        foreach (string mem in memories)
        {
            if (string.IsNullOrWhiteSpace(mem)) continue;
            AppendBounded(sb, mem.Trim(), maxChars);
            if (sb.Length >= maxChars) break;
        }
        return sb.ToString();
    }

    private static void AppendBounded(StringBuilder sb, string text, int maxChars)
    {
        if (sb.Length >= maxChars || string.IsNullOrEmpty(text))
        {
            return;
        }

        int remaining = maxChars - sb.Length;
        if (sb.Length > 0)
        {
            if (remaining <= 1) return;
            sb.Append('\n');
            remaining--;
        }

        if (text.Length <= remaining)
        {
            sb.Append(text);
        }
        else
        {
            sb.Append(text, 0, remaining);
        }
    }
}
