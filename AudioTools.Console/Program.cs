using AudioTools;
using CSnakes.Runtime;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

var builder = Host.CreateApplicationBuilder(args);

builder.Services.AddPythonModules().AddLogging(opt => opt.AddConsole()).AddSingleton<AudioWorker>();

var app = builder.Build();

var storageRoot = AudioWorker.Configuration.Default.StorageRoot;
await WeightManager.EnsureWeightsAsync(
    storageRoot,
    progress: new Progress<string>(Console.WriteLine)
);

var audioWorker = app.Services.GetRequiredService<AudioWorker>();

const string sampleVocalsDirectory = @"C:\Users\evermodern\Documents\tacksad_samples_vocals";

const string originalVoice =
    @"C:\Users\evermodern\Downloads\vocal_Наутилус Помпилиус - Скованные одной цепью.wav_10.wav";

const string slavasVoiceModelName = "Slava_csharp";

var wavFiles = Directory
    .GetFiles(sampleVocalsDirectory, "*.wav", SearchOption.AllDirectories)
    .ToList();

var logs = await audioWorker
    .RunInferenceAsync(originalVoice, slavasVoiceModelName, default)
    .ToArrayAsync();

var result = logs.LastOrDefault();
Console.WriteLine($"Done: {result}");

return 0;
