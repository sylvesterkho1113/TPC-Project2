using VehicleEdgeDetection.Models;
using VehicleEdgeDetection.Engines;

namespace VehicleEdgeDetection.Algorithms
{
    public interface IEdgeDetector
    {
        string Name { get; }

        byte[] ProcessSequential(byte[] inputPixels, int width, int height, AlgorithmParameters parameters);

        byte[] ProcessParallelCPU(byte[] inputPixels, int width, int height, AlgorithmParameters parameters);

        byte[] ProcessParallelGPU(ILGPUEngine engine, byte[] inputPixels, int width, int height, AlgorithmParameters parameters);
    }
}
