using System;
using System.Collections.Generic;
using System.IO;

namespace AudioTools;

static class PythonModulesFixer
{
    record PythonFileFixEntry(
        string FileLocation,
        IReadOnlyList<(string BadLine, string CorrectLine)> Fixes
    );

    static readonly IReadOnlyList<PythonFileFixEntry> _fixes =
    [
        // Paths are relative to the .venv/Lib/site-packages directory
        new(
            Path.Join("fairseq", "dataclass", "configs.py"),
            [
                (
                    "common: CommonConfig = CommonConfig()",
                    "common: CommonConfig = field(default_factory=CommonConfig)"
                ),
                (
                    "common_eval: CommonEvalConfig = CommonEvalConfig()",
                    "common_eval: CommonEvalConfig = field(default_factory=CommonEvalConfig)"
                ),
                (
                    "distributed_training: DistributedTrainingConfig = DistributedTrainingConfig()",
                    "distributed_training: DistributedTrainingConfig = field(default_factory=DistributedTrainingConfig)"
                ),
                (
                    "dataset: DatasetConfig = DatasetConfig()",
                    "dataset: DatasetConfig = field(default_factory=DatasetConfig)"
                ),
                (
                    "optimization: OptimizationConfig = OptimizationConfig()",
                    "optimization: OptimizationConfig = field(default_factory=OptimizationConfig)"
                ),
                (
                    "checkpoint: CheckpointConfig = CheckpointConfig()",
                    "checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)"
                ),
                (
                    "bmuf: FairseqBMUFConfig = FairseqBMUFConfig()",
                    "bmuf: FairseqBMUFConfig = field(default_factory=FairseqBMUFConfig)"
                ),
                (
                    "generation: GenerationConfig = GenerationConfig()",
                    "generation: GenerationConfig = field(default_factory=GenerationConfig)"
                ),
                (
                    "eval_lm: EvalLMConfig = EvalLMConfig()",
                    "eval_lm: EvalLMConfig = field(default_factory=EvalLMConfig)"
                ),
                (
                    "interactive: InteractiveConfig = InteractiveConfig()",
                    "interactive: InteractiveConfig = field(default_factory=InteractiveConfig)"
                ),
                (
                    "ema: EMAConfig = EMAConfig()",
                    "ema: EMAConfig = field(default_factory=EMAConfig)"
                ),
            ]
        ),
        new(
            Path.Join("fairseq", "models", "transformer", "transformer_config.py"),
            [
                (
                    "encoder: EncDecBaseConfig = EncDecBaseConfig()",
                    "encoder: EncDecBaseConfig = field(default_factory=EncDecBaseConfig)"
                ),
                (
                    "decoder: DecoderConfig = DecoderConfig()",
                    "decoder: DecoderConfig = field(default_factory=DecoderConfig)"
                ),
            ]
        ),
        new(
            Path.Join("torch", "__init__.py"),
            [
                (
                    "            os.add_dll_directory(dll_path)\n",
                    "            try:\n                os.add_dll_directory(dll_path)\n            except OSError:\n                pass\n"
                ),
            ]
        ),
        new(
            Path.Join("hydra", "conf", "__init__.py"),
            [
                // Mutable instance defaults → field(default_factory=...)
                (
                    "override_dirname: OverrideDirname = OverrideDirname()",
                    "override_dirname: OverrideDirname = field(default_factory=OverrideDirname)"
                ),
                (
                    "config: JobConfig = JobConfig()",
                    "config: JobConfig = field(default_factory=JobConfig)"
                ),
                ("run: RunDir = RunDir()", "run: RunDir = field(default_factory=RunDir)"),
                (
                    "sweep: SweepDir = SweepDir()",
                    "sweep: SweepDir = field(default_factory=SweepDir)"
                ),
                ("help: HelpConf = HelpConf()", "help: HelpConf = field(default_factory=HelpConf)"),
                (
                    "hydra_help: HydraHelpConf = HydraHelpConf()",
                    "hydra_help: HydraHelpConf = field(default_factory=HydraHelpConf)"
                ),
                (
                    "overrides: OverridesConf = OverridesConf()",
                    "overrides: OverridesConf = field(default_factory=OverridesConf)"
                ),
                ("job: JobConf = JobConf()", "job: JobConf = field(default_factory=JobConf)"),
                (
                    "runtime: RuntimeConf = RuntimeConf()",
                    "runtime: RuntimeConf = field(default_factory=RuntimeConf)"
                ),
                // MISSING → sensible defaults
                ("app_name: str = MISSING", "app_name: str = \"\""),
                ("header: str = MISSING", "header: str = \"\""),
                ("footer: str = MISSING", "footer: str = \"\""),
                ("template: str = MISSING", "template: str = \"\""),
                ("hydra_help: str = MISSING", "hydra_help: str = \"\""),
                ("template: str = MISSING", "template: str = \"\""),
                ("dir: str = MISSING", "dir: str = \"\""),
                ("dir: str = MISSING", "dir: str = \"\""),
                ("subdir: str = MISSING", "subdir: str = \"\""),
                ("name: str = MISSING", "name: str = \"\""),
                ("override_dirname: str = MISSING", "override_dirname: str = \"\""),
                ("id: str = MISSING", "id: str = \"\""),
                ("num: int = MISSING", "num: int = 0"),
                ("config_name: Optional[str] = MISSING", "config_name: Optional[str] = None"),
                ("version: str = MISSING", "version: str = \"\""),
                ("cwd: str = MISSING", "cwd: str = \"\""),
                ("hydra_logging: Any = MISSING", "hydra_logging: Any = None"),
                ("job_logging: Any = MISSING", "job_logging: Any = None"),
                ("sweeper: Any = MISSING", "sweeper: Any = None"),
                ("launcher: Any = MISSING", "launcher: Any = None"),
            ]
        ),
    ];

    internal static void FixPythonLibs()
    {
        var baseDir = AppContext.BaseDirectory;
        var fixesFileName = Path.Combine(baseDir, "python_module_fixes");

        // Find the .venv site-packages directory by walking up from the executable
        var sitePackagesDir = LocateSitePackages(baseDir);
        if (sitePackagesDir == null)
            return; // Can't find .venv, skip fixing

        var lastUpdateDate = File.Exists(fixesFileName)
            ? new FileInfo(fixesFileName).LastWriteTimeUtc
            : DateTime.MaxValue;

        foreach (var (relativeFile, lineFixes) in _fixes)
        {
            var file = Path.Combine(sitePackagesDir, relativeFile);

            if (!File.Exists(file))
                continue;

            bool anyChanges = false;
            var lastWriteTime = File.GetLastWriteTimeUtc(file);

            if (lastWriteTime < lastUpdateDate)
            {
                var text = File.ReadAllText(file);
                // Normalize to LF for consistent matching
                var normalized = text.ReplaceLineEndings("\n");
                foreach (var (badText, correctText) in lineFixes)
                {
                    if (normalized.Contains(badText, StringComparison.Ordinal))
                    {
                        normalized = normalized.Replace(badText, correctText, StringComparison.Ordinal);
                        anyChanges = true;
                    }
                }
                if (anyChanges)
                {
                    // Restore original line endings
                    text = normalized.ReplaceLineEndings();
                }

                if (anyChanges)
                {
                    File.WriteAllText(file, text);
                }
            }
        }

        File.WriteAllText(fixesFileName, "");
    }

    private static string? LocateSitePackages(string startDir)
    {
        // Walk up from startDir, looking for .venv/Lib/site-packages
        var dir = new DirectoryInfo(startDir);
        while (dir != null)
        {
            var candidate = Path.Combine(dir.FullName, ".venv", "Lib", "site-packages");
            if (Directory.Exists(candidate))
                return candidate;

            // Also check Python/.venv/Lib/site-packages
            candidate = Path.Combine(dir.FullName, "Python", ".venv", "Lib", "site-packages");
            if (Directory.Exists(candidate))
                return candidate;

            dir = dir.Parent;
        }
        return null;
    }
}
