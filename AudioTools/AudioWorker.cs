using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using CSnakes.Runtime;
using Microsoft.Extensions.Logging;

namespace AudioTools;

public class AudioWorker(IPythonEnvironment pythonEnvironment, ILogger<AudioWorker> logger)
{
    private Configuration Config => Configuration.Current;

    private static string ResolveOutputWavPath(string inputFilePath, string? outputFilePath)
    {
        if (!string.IsNullOrWhiteSpace(outputFilePath))
            return outputFilePath;
        return Path.ChangeExtension(inputFilePath, ".wav");
    }

    /// <summary>Poll a Python module until completion, then check for errors.</summary>
    private static async IAsyncEnumerable<string> PollModule<T>(
        T module,
        ILogger logger,
        [EnumeratorCancellation] CancellationToken ct)
        where T : class
    {
        var isRunning = module.GetType().GetMethod("IsRunning");
        var drain = module.GetType().GetMethod("DrainOutput");
        var getError = module.GetType().GetMethod("GetError");

        while (true)
        {
            var running = (bool)(isRunning?.Invoke(module, null) ?? false);
            if (!running) break;

            foreach (var line in (IEnumerable<string>)(drain?.Invoke(module, null) ?? Enumerable.Empty<string>()))
            {
                logger.LogInformation(line);
                yield return line;
            }
            await Task.Delay(100, ct);
        }

        // Flush remaining
        foreach (var line in (IEnumerable<string>)(drain?.Invoke(module, null) ?? Enumerable.Empty<string>()))
        {
            logger.LogInformation(line);
            yield return line;
        }

        var err = (string)(getError?.Invoke(module, null) ?? "");
        if (!string.IsNullOrEmpty(err))
            throw new InvalidOperationException($"Python script failed: {err}");
    }

    public async IAsyncEnumerable<string> ConvertToWavAsync(
        string inputFilePath,
        string? outputFilePath,
        [EnumeratorCancellation] CancellationToken cancellationToken,
        int sampleRate = 40000,
        string ffmpegPath = "ffmpeg"
    )
    {
        var module = pythonEnvironment.ConvertAudio();

        using var registration = cancellationToken.Register(module.Stop);

        module.Start(
            inputFilePath,
            outputFilePath,
            sampleRate == default ? Config.SampleRate : sampleRate,
            string.IsNullOrWhiteSpace(ffmpegPath) ? Config.FfmpegPath : ffmpegPath
        );

        await foreach (var line in PollModule(module, logger, cancellationToken))
            yield return line;
    }

    public async IAsyncEnumerable<string> SeparateVocalsAsync(
        string inputFilePath,
        string? outputVocalsFilePath,
        string? outputInstrumentalFilePath,
        [EnumeratorCancellation] CancellationToken cancellationToken
    )
    {
        var module = pythonEnvironment.VoiceSeparator();

        using var registration = cancellationToken.Register(module.Stop);

        module.Start(
            inputFilePath,
            outputVocalsFilePath ?? string.Empty,
            outputInstrumentalFilePath ?? string.Empty,
            Config.VoiceSeparatorModel,
            Config.StorageRoot
        );

        await foreach (var line in PollModule(module, logger, cancellationToken))
            yield return line;
    }

    public async IAsyncEnumerable<string> RunInferenceAsync(
        string inputWav,        
        string modelName,
        [EnumeratorCancellation] CancellationToken cancellationToken,
        string? outputWav = null,
        int f0Key = 0,
        string f0Method = "harvest",
        double indexRate = 0.66,
        string indexPath = ""
    )
    {
        var module = pythonEnvironment.RvcInference();

        outputWav ??= Path.ChangeExtension(inputWav, $"_revoiced_by_{modelName}.wav");

        var resolvedOutputWav = ResolveOutputWavPath(inputWav, outputWav);
        var resolvedModelName = string.IsNullOrWhiteSpace(modelName) ? Config.InferenceModel : modelName;
        var resolvedF0Method = string.IsNullOrWhiteSpace(f0Method) ? Config.InferenceF0Method : f0Method;
        var resolvedIndexPath = indexPath ?? Config.InferenceIndexPath;

        using var registration = cancellationToken.Register(module.Stop);

        module.Start(
            inputWav,
            resolvedOutputWav,
            resolvedModelName,
            f0Key,
            resolvedF0Method,
            indexRate,
            resolvedIndexPath,
            Config.StorageRoot
        );

        await foreach (var line in PollModule(module, logger, cancellationToken))
            yield return line;
    }

    public async IAsyncEnumerable<string> TrainRvcAsync(
        IEnumerable<string> wavFiles,
        string experimentName,
        [EnumeratorCancellation] CancellationToken cancellationToken,
        string? outputPath = null
    )
    {
        // Build config from C# objects — no file reads
        var config = Config.TrainerVersion.Contains("v2", StringComparison.OrdinalIgnoreCase)
            ? TrainConfig.DefaultV2(Config.SampleRate)
            : TrainConfig.DefaultV1(Config.SampleRate);
        var configJson = config.ToJsonPretty();

        var module = pythonEnvironment.RvcTrainer();

        using var registration = cancellationToken.Register(module.Stop);

        module.Start(
            (IReadOnlyList<string>)wavFiles,
            experimentName,
            Config.TrainerEpochs,
            Config.SampleRate,
            Config.TrainerVersion,
            Config.StorageRoot,
            Config.PythonExecutable,
            configJson,
            outputPath ?? string.Empty
        );

        await foreach (var line in PollModule(module, logger, cancellationToken))
            yield return line;
    }

    public record Configuration(
        string StorageRoot,
        string FfmpegPath,
        int SampleRate,
        string VoiceSeparatorModel,
        string InferenceModel,
        int InferenceF0Key,
        string InferenceF0Method,
        double InferenceIndexRate,
        string InferenceIndexPath,
        int TrainerEpochs,
        string TrainerVersion,
        string PythonExecutable
    )
    {
        /// <summary>Singleton-like config. Set once at startup from DI / env.</summary>
        public static Configuration Current { get; set; } = Default;

        public static Configuration Default => new(
            StorageRoot: Environment.GetEnvironmentVariable("RVC_STORAGE_ROOT") ?? @"C:\rvc",
            FfmpegPath: Environment.GetEnvironmentVariable("FFMPEG_PATH") ?? "ffmpeg",
            SampleRate: 40000,
            VoiceSeparatorModel: "HP2_all_vocals",
            InferenceModel: "Slava",
            InferenceF0Key: 0,
            InferenceF0Method: "harvest",
            InferenceIndexRate: 0.66,
            InferenceIndexPath: string.Empty,
            TrainerEpochs: 100,
            TrainerVersion: "v1",
            PythonExecutable: Environment.GetEnvironmentVariable("PYTHON_EXECUTABLE") ?? "python"
        );
    }
}
