using AudioTools;
using CSnakes.Runtime;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

var builder = Host.CreateApplicationBuilder(args);

builder.Services.AddPythonModules().AddLogging(opt => opt.AddConsole()).AddSingleton<AudioWorker>();

var app = builder.Build();

var storageRoot = AudioWorker.Configuration.Default.StorageRoot;
await WeightManager.EnsureWeightsAsync(storageRoot, progress: new Progress<string>(Console.WriteLine));

var audioWorker = app.Services.GetRequiredService<AudioWorker>();

const string sampleVocals = @"C:\Users\evermodern\Documents\tacksad_samples_vocals";
var wavFiles = Directory.GetFiles(sampleVocals, "*.wav", SearchOption.AllDirectories).Take(1).ToList();

var logs = await audioWorker.TrainRvcAsync(wavFiles, "Slava_csharp", default).ToArrayAsync();
var result = logs.LastOrDefault();
Console.WriteLine($"Done: {result}");

return 0;
