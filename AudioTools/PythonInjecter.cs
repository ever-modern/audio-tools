using System;
using System.Data;
using System.IO;
using CSnakes.Runtime;
using CSnakes.Runtime.Locators;
using Microsoft.Extensions.DependencyInjection;

namespace AudioTools;

public static class PythonInjecter
{    
    public static IServiceCollection AddPythonModules(
        this IServiceCollection services,
        string pythonFilesRelativePath = "Python"
    )
    {
        var basePythonPath = Path.Combine(AppContext.BaseDirectory, pythonFilesRelativePath);
        services
            .WithPython()
            .WithHome(basePythonPath)
            .FromNuGet("3.12.4")
            .WithPipInstaller()
            .WithVirtualEnvironment(Path.Combine(basePythonPath, ".venv"));

        return services;
    }

}
