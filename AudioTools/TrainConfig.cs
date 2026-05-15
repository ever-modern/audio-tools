using System.Text.Json;
using System.Text.Json.Serialization;

namespace AudioTools;

/// <summary>
/// Training configuration matching the RVC 40k.json schema.
/// All values are C#-owned and serialized to JSON for Python subprocess tools.
/// </summary>
public record TrainConfig(
    TrainConfig.TrainSection Train,
    TrainConfig.DataSection Data,
    TrainConfig.ModelSection Model
)
{
    public record TrainSection(
        int LogInterval = 200,
        int Seed = 1234,
        int Epochs = 20000,
        double LearningRate = 1e-4,
        double[]? Betas = null,
        double Eps = 1e-9,
        int BatchSize = 4,
        bool Fp16Run = true,
        double LrDecay = 0.999875,
        int SegmentSize = 12800,
        double InitLrRatio = 1,
        int WarmupEpochs = 0,
        int CMel = 45,
        double CKl = 1.0
    );

    public record DataSection(
        double MaxWavValue = 32768.0,
        int SamplingRate = 40000,
        int FilterLength = 2048,
        int HopLength = 400,
        int WinLength = 2048,
        int NMelChannels = 125,
        double MelFmin = 0.0,
        double? MelFmax = null
    );

    public record ModelSection(
        int InterChannels = 192,
        int HiddenChannels = 192,
        int FilterChannels = 768,
        int NHeads = 2,
        int NLayers = 6,
        int KernelSize = 3,
        double PDropout = 0,
        string Resblock = "1",
        int[]? ResblockKernelSizes = null,
        int[][]? ResblockDilationSizes = null,
        int[]? UpsampleRates = null,
        int UpsampleInitialChannel = 512,
        int[]? UpsampleKernelSizes = null,
        bool UseSpectralNorm = false,
        int GinChannels = 256,
        int SpkEmbedDim = 109
    );

    private static readonly int[] V1ResblockKernels = [3, 7, 11];
    private static readonly int[][] V1ResblockDilations = [[1, 3, 5], [1, 3, 5], [1, 3, 5]];

    private static readonly int[] V2ResblockKernels = [3, 7, 11];
    private static readonly int[][] V2ResblockDilations = [[1, 3, 5], [1, 3, 5], [1, 3, 5]];

    private static readonly double[] DefaultBetas = [0.8, 0.99];

    public static TrainConfig DefaultV1(int sampleRate) =>
        sampleRate switch
        {
            32000 => new TrainConfig(
                Train: new(SegmentSize: 10240, Betas: DefaultBetas),
                Data: new(SamplingRate: 32000, HopLength: 320, NMelChannels: 125),
                Model: new(
                    UpsampleRates: [10, 10, 2, 2],
                    UpsampleKernelSizes: [16, 16, 4, 4],
                    ResblockKernelSizes: V1ResblockKernels,
                    ResblockDilationSizes: V1ResblockDilations
                )
            ),
            48000 => new TrainConfig(
                Train: new(SegmentSize: 15360, Betas: DefaultBetas),
                Data: new(SamplingRate: 48000, HopLength: 480, NMelChannels: 125),
                Model: new(
                    UpsampleRates: [10, 10, 2, 2],
                    UpsampleKernelSizes: [16, 16, 4, 4],
                    GinChannels: 256,
                    SpkEmbedDim: 109,
                    ResblockKernelSizes: V1ResblockKernels,
                    ResblockDilationSizes: V1ResblockDilations
                )
            ),
            _ => new TrainConfig(
                Train: new(SegmentSize: 12800, Betas: DefaultBetas),
                Data: new(SamplingRate: 40000, HopLength: 400, NMelChannels: 125),
                Model: new(
                    UpsampleRates: [10, 10, 2, 2],
                    UpsampleKernelSizes: [16, 16, 4, 4],
                    ResblockKernelSizes: V1ResblockKernels,
                    ResblockDilationSizes: V1ResblockDilations
                )
            ),
        };

    public static TrainConfig DefaultV2(int sampleRate) =>
        sampleRate switch
        {
            32000 => new TrainConfig(
                Train: new(SegmentSize: 13824, Betas: DefaultBetas),
                Data: new(SamplingRate: 32000, HopLength: 320, NMelChannels: 128),
                Model: new(
                    UpsampleRates: [12, 10, 2, 2],
                    UpsampleKernelSizes: [24, 20, 4, 4],
                    ResblockKernelSizes: V2ResblockKernels,
                    ResblockDilationSizes: V2ResblockDilations
                )
            ),
            48000 => new TrainConfig(
                Train: new(SegmentSize: 20736, Betas: DefaultBetas),
                Data: new(SamplingRate: 48000, HopLength: 480, NMelChannels: 128),
                Model: new(
                    UpsampleRates: [12, 10, 2, 2],
                    UpsampleKernelSizes: [24, 20, 4, 4],
                    ResblockKernelSizes: V2ResblockKernels,
                    ResblockDilationSizes: V2ResblockDilations
                )
            ),
            _ => new TrainConfig(
                Train: new(SegmentSize: 17280, Betas: DefaultBetas),
                Data: new(SamplingRate: 40000, HopLength: 400, NMelChannels: 128),
                Model: new(
                    UpsampleRates: [12, 10, 2, 2],
                    UpsampleKernelSizes: [24, 20, 4, 4],
                    ResblockKernelSizes: V2ResblockKernels,
                    ResblockDilationSizes: V2ResblockDilations
                )
            ),
        };

    private static readonly JsonSerializerOptions _jsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        WriteIndented = false
    };

    private static readonly JsonSerializerOptions _prettyOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        WriteIndented = true
    };

    public string ToJson() => JsonSerializer.Serialize(this, _jsonOpts);

    public string ToJsonPretty() => JsonSerializer.Serialize(this, _prettyOpts);
}

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower)]
[JsonSerializable(typeof(TrainConfig))]
internal partial class JsonContext : JsonSerializerContext;
