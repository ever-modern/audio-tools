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
        new(
            Path.Join(
                "Python",
                ".venv",
                "Lib",
                "site-packages",
                "fairseq",
                "dataclass",
                "configs.py"
            ),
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
            Path.Join(
                "Python",
                ".venv",
                "Lib",
                "site-packages",
                "fairseq",
                "models",
                "transformer",
                "transformer_config.py"
            ),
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
            Path.Join("Python", ".venv", "Lib", "site-packages", "hydra", "conf", "__init__.py"),
            [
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
            ]
        ),
    ];

    internal static void FixPythonLibs()
    {
        const string fixesFileName = "python_module_fixes";

        var lastUpdateDate = File.Exists(fixesFileName)
            ? new FileInfo(fixesFileName).LastWriteTimeUtc
            : DateTime.MaxValue;

        foreach (var (file, lineFixes) in _fixes)
        {
            bool anyChanges = false;
            var lastWriteTime = File.GetLastWriteTimeUtc(file);

            if (lastWriteTime < lastUpdateDate)
            {
                var lines = File.ReadAllLines(file);
                for (int i = 0; i < lines.Length; i++)
                {
                    foreach (var (badLine, correctLine) in lineFixes)
                    {
                        if (lines[i].Contains(badLine))
                        {
                            lines[i] = lines[i].Replace(badLine, correctLine);
                            anyChanges = true;
                        }
                    }
                }

                if (anyChanges)
                {
                    File.WriteAllLines(file, lines);
                }
            }
        }

        File.WriteAllText(fixesFileName, "");
    }
}
