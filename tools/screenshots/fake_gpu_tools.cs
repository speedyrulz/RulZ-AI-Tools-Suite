// Stand-ins for nvidia-smi.exe and llama-server.exe in the screenshots: two made-up, nearly idle cards with steady
// readings. Build the one file twice, under both names; it answers by the name it has.
//
//   csc /nologo /out:R:\demo-bin\nvidia-smi.exe fake_gpu_tools.cs
//   csc /nologo /out:R:\demo-engine\llama-server.exe fake_gpu_tools.cs
using System;
using System.Diagnostics;
using System.Linq;

static class FakeGpuTools
{
    static int Main(string[] args)
    {
        string self = Process.GetCurrentProcess().ProcessName.ToLowerInvariant();
        if (self == "nvidia-smi")
        {
            // Only the app's memory meter query; anything else fails as an unknown option does.
            if (!args.Contains("--query-gpu=index,name,memory.used,memory.total,utilization.gpu,uuid")) return 2;
            Console.WriteLine("0, NVIDIA GeForce RTX 5090, 1024, 32768, 0, GPU-00000000-0000-0000-0000-000000000001");
            Console.WriteLine("1, NVIDIA GeForce RTX 5060 Ti, 410, 16384, 0, GPU-00000000-0000-0000-0000-000000000002");
            return 0;
        }
        if (args.Contains("--version"))
        {
            Console.WriteLine("version: 1.2.0-dev (build 13558, commit ee84634ed)");
            return 0;
        }
        if (args.Contains("--list-devices"))
        {
            Console.WriteLine("Available devices:");
            Console.WriteLine("  CUDA0: NVIDIA GeForce RTX 5090 (32768 MiB, 31744 MiB free)");
            Console.WriteLine("  CUDA1: NVIDIA GeForce RTX 5060 Ti (16384 MiB, 15974 MiB free)");
            return 0;
        }
        return 1; // it can load nothing
    }
}
