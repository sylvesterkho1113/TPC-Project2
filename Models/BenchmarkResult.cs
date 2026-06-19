namespace VehicleEdgeDetection.Models
{
    public class BenchmarkResult
    {
        public string AlgorithmName { get; set; } = "";
        public string Mode { get; set; } = ""; // Sequential, Parallel CPU, Parallel GPU
        public double ElapsedMilliseconds { get; set; } // Total batch duration in ms
        public double AverageMilliseconds => ElapsedMilliseconds / System.Math.Max(1, ImageCount);
        public double Speedup { get; set; } = 1.0;
        public double BarWidth { get; set; } = 0.0;
        public string BarColor => Mode.Contains("GPU") ? "#A78BFA" : (Mode.Contains("Parallel") ? "#3B82F6" : "#6B7280");
        public int ImageCount { get; set; } = 1;
    }
}
