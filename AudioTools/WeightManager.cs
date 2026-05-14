using System;
using System.Collections.Generic;
using System.IO;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;

namespace AudioTools;

public static class WeightManager
{
    // Map: file path (relative to storage_root) → download URL
    private static readonly Dictionary<string, string> KnownAssets = new()
    {
        ["assets/uvr5_weights/HP2_all_vocals.pth"] =
            "https://raw.githubusercontent.com/ever-modern/assets/main/AI/uvr5_weights/HP2_all_vocals.pth",

        ["assets/rmvpe/rmvpe.pt"] =
            "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",

        ["assets/hubert/hubert_base.pt"] =
            "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
    };

    /// <summary>
    /// Ensure all required RVC model assets exist at the storage root.
    /// Downloads from HuggingFace / GitHub if missing.
    /// </summary>
    public static async Task EnsureWeightsAsync(
        string storageRoot,
        string? assetKey = null,
        IProgress<string>? progress = null,
        CancellationToken ct = default
    )
    {
        var keys = assetKey is not null ? new[] { assetKey } : (string[])[.. KnownAssets.Keys];

        using var http = new HttpClient { Timeout = TimeSpan.FromHours(2) };

        foreach (var key in keys)
        {
            if (!KnownAssets.TryGetValue(key, out var url))
            {
                progress?.Report($"Skipping unknown asset: {key}");
                continue;
            }

            var targetPath = Path.Combine(storageRoot, key);
            if (File.Exists(targetPath))
            {
                progress?.Report($"✓ {key} already exists");
                continue;
            }

            var dir = Path.GetDirectoryName(targetPath)!;
            Directory.CreateDirectory(dir);

            // Download to temp file and rename on completion to avoid partial files
            var tmpPath = targetPath + ".tmp";
            if (File.Exists(tmpPath)) File.Delete(tmpPath);

            progress?.Report($"Downloading {key} …");
            var response = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, ct);
            response.EnsureSuccessStatusCode();

            await using (var src = await response.Content.ReadAsStreamAsync(ct))
            await using (var dst = File.Create(tmpPath))
                await src.CopyToAsync(dst, ct);

            File.Move(tmpPath, targetPath, overwrite: true);
            progress?.Report($"✓ Downloaded ({new FileInfo(targetPath).Length / 1024 / 1024} MB)");
        }
    }
}
