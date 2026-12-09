namespace Glacier.MemEx.Models;

using System;
using System.Collections.Generic;
using System.Net.Http;
using System.Threading;
using Glacier.Bundle.Budgeting;
using Glacier.Rag.Embeddings;

public sealed class EpisodicTrace
{
    private readonly object _syncRoot = new();
    private readonly List<long> _accessTimestampsUs = [];
    private float[]? _embedding;
    private ulong[]? _binaryEmbedding;
    private int _tokenCount;
    private int _hasExplicitTokenCount;
    private int _formattedOverheadTokens;
    private long _noveltyBitsPerByteBits;
    private long _compressionGainRatioBits;
    private int _noveltyState; // 0 = unscored, 1 = scored (not novel), 2 = scored (novel)

    public string Id { get; init; } = Guid.NewGuid().ToString("N");
    public string Content { get; init; } = "";
    public long TimestampUs { get; init; } = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() * 1000L;
    public IReadOnlyList<long> AccessTimestampsUs
    {
        get
        {
            lock (_syncRoot)
            {
                return _accessTimestampsUs.Count == 0 ? [] : _accessTimestampsUs.ToArray();
            }
        }
    }
    public int AccessCount
    {
        get
        {
            lock (_syncRoot)
            {
                return _accessTimestampsUs.Count;
            }
        }
    }
    public object SyncRoot => _syncRoot;
    public List<string> Breadcrumbs { get; init; } = [];
    public float[]? Embedding
    {
        get => Volatile.Read(ref _embedding);
        init => Volatile.Write(ref _embedding, value);
    }
    public ulong[]? BinaryEmbedding
    {
        get => Volatile.Read(ref _binaryEmbedding);
        set => Volatile.Write(ref _binaryEmbedding, value);
    }
    public List<string> Entities { get; init; } = [];
    public int TokenCount
    {
        get => Volatile.Read(ref _tokenCount);
        init
        {
            Volatile.Write(ref _tokenCount, value);
            if (value > 0)
            {
                Volatile.Write(ref _hasExplicitTokenCount, 1);
            }
        }
    }
    public float BaseImportance { get; init; } = 1.0f;
    public Dictionary<string, string> Metadata { get; init; } = [];

    /// <summary>
    /// True once MDL surprisal novelty has been evaluated for this trace.
    /// </summary>
    public bool HasNoveltyScore => Volatile.Read(ref _noveltyState) != 0;

    /// <summary>
    /// Conditional surprisal in bits per UTF-8 byte at ingestion time (when novelty scoring is enabled).
    /// </summary>
    public double NoveltyBitsPerByte => BitConverter.Int64BitsToDouble(Volatile.Read(ref _noveltyBitsPerByteBits));

    /// <summary>
    /// Ratio of conditional surprisal to unconditional surprisal (<c>0.0</c> = exact duplicate, <c>~1.0</c> = genuinely novel).
    /// </summary>
    public double CompressionGainRatio => BitConverter.Int64BitsToDouble(Volatile.Read(ref _compressionGainRatioBits));

    /// <summary>
    /// True when this trace passed the novelty threshold (or when novelty scoring has not been run).
    /// </summary>
    public bool IsNovel => Volatile.Read(ref _noveltyState) != 1;

    internal void SetNoveltyScore(double bitsPerByte, double compressionGainRatio, bool isNovel)
    {
        Volatile.Write(ref _noveltyBitsPerByteBits, BitConverter.DoubleToInt64Bits(bitsPerByte));
        Volatile.Write(ref _compressionGainRatioBits, BitConverter.DoubleToInt64Bits(compressionGainRatio));
        Volatile.Write(ref _noveltyState, isNovel ? 2 : 1);
    }

    internal bool HasExplicitTokenCount => Volatile.Read(ref _hasExplicitTokenCount) != 0;

    internal int FormattedOverheadTokens
    {
        get => Volatile.Read(ref _formattedOverheadTokens);
        set => Volatile.Write(ref _formattedOverheadTokens, value);
    }

    internal void SetTokenCount(int value) => Volatile.Write(ref _tokenCount, value);

    internal void SetEmbedding(float[]? value) => Volatile.Write(ref _embedding, value);

    public void RecordAccess(long timestampUs)
    {
        lock (_syncRoot)
        {
            _accessTimestampsUs.Add(timestampUs);
        }
    }

    public void RecordAccess(IEnumerable<long> timestampsUs)
    {
        ArgumentNullException.ThrowIfNull(timestampsUs);
        lock (_syncRoot)
        {
            _accessTimestampsUs.AddRange(timestampsUs);
        }
    }

    public double ComputeAccessDecaySum(long currentTimestampUs, double d, double tauSeconds)
    {
        lock (_syncRoot)
        {
            int count = _accessTimestampsUs.Count;
            if (count == 0) return 0.0;

            double sum = 0.0;
            for (int i = 0; i < count; i++)
            {
                double deltaSec = Math.Max(0.0, (currentTimestampUs - _accessTimestampsUs[i]) / 1_000_000.0);
                sum += Math.Pow(deltaSec + tauSeconds, -d);
            }
            return sum;
        }
    }

    public long[] GetAccessTimestampsSnapshot()
    {
        lock (_syncRoot)
        {
            return _accessTimestampsUs.Count == 0 ? [] : _accessTimestampsUs.ToArray();
        }
    }
}

public sealed class MemExOptions
{
    public double DecayParameterD { get; init; } = 0.5;
    public double TimeScaleTauSeconds { get; init; } = 1.0;
    public float WeightDecay { get; init; } = 0.35f;
    public float WeightVector { get; init; } = 0.35f;
    public float WeightGraph { get; init; } = 0.20f;
    public float WeightImportance { get; init; } = 0.10f;
    public int CoarseCandidateLimit { get; init; } = 64;
    public int MaxPromptTokens { get; init; } = 2048;
    public ITokenEstimator? TokenEstimator { get; init; }
    public bool FoldDeepSubtrees { get; init; } = false;

    public bool EnableNpuEmbeddings { get; init; } = true;
    public bool AutoEmbedMissingVectors { get; init; } = true;
    public string? EmbeddingEndpoint { get; init; }
    public string? EmbeddingModelId { get; init; }
    public string? EmbeddingApiKey { get; init; }
    public int EmbeddingDimensions { get; init; }
    public int FallbackHashDimensions { get; init; } = 384;
    public HttpClient? HttpClient { get; init; }
    public IEmbeddingModel? EmbeddingModel { get; init; }
    public TimeSpan? ProbeTimeout { get; init; }
    public TimeSpan? ProbeCacheTtl { get; init; }
    public TimeSpan? EmbeddingTimeout { get; init; }

    /// <summary>
    /// Optional pluggable surprisal scorer (e.g. neural scorer from Glacier.Inference).
    /// Defaults to <see cref="AdaptiveMarkovSurprisalScorer.Default"/>.
    /// </summary>
    public ITokenSurprisalScorer? SurprisalScorer { get; init; }

    /// <summary>
    /// When true, <see cref="MemExEngine.StoreTrace"/> and <see cref="MemExEngine.StoreTraceAsync"/>
    /// automatically compute MDL conditional surprisal novelty against existing traces.
    /// </summary>
    public bool EnableSurprisalNoveltyScoring { get; init; } = false;

    /// <summary>
    /// Minimum conditional-to-unconditional compression ratio required to flag a trace as novel.
    /// </summary>
    public double NoveltyCompressionGainThreshold { get; init; } = 0.45;

    /// <summary>
    /// Minimum conditional surprisal (bits per UTF-8 byte) required to flag a trace as novel.
    /// </summary>
    public double NoveltyMinBitsPerByte { get; init; } = 1.8;

    /// <summary>
    /// Optional additive activation weight for novelty (<see cref="EpisodicTrace.CompressionGainRatio"/>)
    /// during <see cref="MemExEngine.Query"/> recall ranking. Defaults to <c>0.0f</c> (disabled).
    /// </summary>
    public float WeightNovelty { get; init; } = 0.0f;
}

public sealed class MemoryQueryResult
{
    public IReadOnlyList<EpisodicTrace> SelectedTraces { get; init; } = [];
    public int TotalTokens { get; init; }
    public double TotalUtility { get; init; }
    public string FormattedContext { get; init; } = "";
}
