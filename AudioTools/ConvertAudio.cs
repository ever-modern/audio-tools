using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;

namespace AudioTools;

public static class ConvertAudio
{
    private static string ResolveOutputFilePath(string inputFilePath, string? outputFilePath)
    {
        if (!string.IsNullOrWhiteSpace(outputFilePath))
        {
            return outputFilePath;
        }

        return Path.ChangeExtension(inputFilePath, ".wav");
    }

    private static async Task PumpOutputAsync(StreamReader reader, ChannelWriter<string> writer)
    {
        while (true)
        {
            var line = await reader.ReadLineAsync();

            if (line is null)
            {
                break;
            }

            if (line.Length > 0)
            {
                await writer.WriteAsync(line);
            }
        }
    }

    private static void TryKill(Process process)
    {
        try
        {
            if (!process.HasExited)
            {
                process.Kill(entireProcessTree: true);
            }
        }
        catch
        {
            // Best-effort process cleanup.
        }
    }

    public static async IAsyncEnumerable<string> ConvertToWavAsync(
        string inputFilePath,
        string? outputFilePath = null,
        int sampleRate = 40000,
        string ffmpegPath = "ffmpeg",
        [EnumeratorCancellation] CancellationToken cancellationToken = default
    )
    {
        cancellationToken.ThrowIfCancellationRequested();

        var targetFilePath = ResolveOutputFilePath(inputFilePath, outputFilePath);
        var arguments = $"-y -i \"{inputFilePath}\" -ar {sampleRate} -ac 1 \"{targetFilePath}\"";

        var process = new Process
        {
            StartInfo = new ProcessStartInfo
            {
                FileName = ffmpegPath,
                Arguments = arguments,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            },
        };

        var outputChannel = Channel.CreateUnbounded<string>(
            new UnboundedChannelOptions
            {
                SingleReader = true,
                SingleWriter = false,
            }
        );

        using var _ = process;
        using var cancellationRegistration = cancellationToken.Register(() => TryKill(process));

        if (!process.Start())
        {
            throw new InvalidOperationException("Failed to start ffmpeg process.");
        }

        var stdOutPump = PumpOutputAsync(process.StandardOutput, outputChannel.Writer);
        var stdErrPump = PumpOutputAsync(process.StandardError, outputChannel.Writer);
        var waitForExit = process.WaitForExitAsync();

        try
        {
            while (true)
            {
                while (outputChannel.Reader.TryRead(out var line))
                {
                    yield return line;
                }

                if (waitForExit.IsCompleted && stdOutPump.IsCompleted && stdErrPump.IsCompleted)
                {
                    break;
                }

                await Task.Delay(100, cancellationToken);
            }

            await Task.WhenAll(waitForExit, stdOutPump, stdErrPump);

            while (outputChannel.Reader.TryRead(out var line))
            {
                yield return line;
            }

            if (process.ExitCode != 0)
            {
                throw new InvalidOperationException($"ffmpeg failed with exit code {process.ExitCode}.");
            }
        }
        finally
        {
            outputChannel.Writer.TryComplete();
        }
    }
}
