using ILGPU;
using ILGPU.Runtime;
using ILGPU.Algorithms;
using System;
using System.Threading.Tasks;
using VehicleEdgeDetection.Models;
using VehicleEdgeDetection.Engines;

namespace VehicleEdgeDetection.Algorithms
{
    public class RobertsDetector : IEdgeDetector
    {
        public string Name => "Roberts";

        private readonly object _lock = new object();
        private Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int, int, float, bool>? _gpuKernel;

        private Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int, int, float, bool> GetKernel(ILGPUEngine engine)
        {
            if (_gpuKernel == null)
            {
                lock (_lock)
                {
                    if (_gpuKernel == null)
                    {
                        _gpuKernel = engine.Accelerator.LoadAutoGroupedStreamKernel<
                            Index1D,
                            ArrayView1D<byte, Stride1D.Dense>,
                            ArrayView1D<byte, Stride1D.Dense>,
                            int, int, float, bool>(RobertsKernel);
                    }
                }
            }
            return _gpuKernel;
        }

        public byte[] ProcessSequential(byte[] inputPixels, int width, int height, AlgorithmParameters parameters)
        {
            byte[] output = new byte[width * height];
            float threshold = parameters.Threshold;
            bool applyThreshold = parameters.ApplyThreshold;

            for (int y = 0; y < height - 1; y++)
            {
                for (int x = 0; x < width - 1; x++)
                {
                    int idx = y * width + x;

                    float gx = inputPixels[idx] - inputPixels[(y + 1) * width + (x + 1)];
                    float gy = inputPixels[y * width + (x + 1)] - inputPixels[(y + 1) * width + x];

                    float mag = (float)Math.Sqrt(gx * gx + gy * gy);

                    if (applyThreshold)
                    {
                        output[idx] = (byte)(mag >= threshold ? 255 : 0);
                    }
                    else
                    {
                        output[idx] = (byte)Math.Clamp(mag, 0.0f, 255.0f);
                    }
                }
            }

            return output;
        }

        public byte[] ProcessParallelCPU(byte[] inputPixels, int width, int height, AlgorithmParameters parameters)
        {
            byte[] output = new byte[width * height];
            float threshold = parameters.Threshold;
            bool applyThreshold = parameters.ApplyThreshold;

            Parallel.For(0, height - 1, y =>
            {
                for (int x = 0; x < width - 1; x++)
                {
                    int idx = y * width + x;

                    float gx = inputPixels[idx] - inputPixels[(y + 1) * width + (x + 1)];
                    float gy = inputPixels[y * width + (x + 1)] - inputPixels[(y + 1) * width + x];

                    float mag = (float)Math.Sqrt(gx * gx + gy * gy);

                    if (applyThreshold)
                    {
                        output[idx] = (byte)(mag >= threshold ? 255 : 0);
                    }
                    else
                    {
                        output[idx] = (byte)Math.Clamp(mag, 0.0f, 255.0f);
                    }
                }
            });

            return output;
        }

        public byte[] ProcessParallelGPU(ILGPUEngine engine, byte[] inputPixels, int width, int height, AlgorithmParameters parameters)
        {
            byte[] output = new byte[width * height];
            float threshold = parameters.Threshold;
            bool applyThreshold = parameters.ApplyThreshold;

            using var inputBuffer = engine.Accelerator.Allocate1D<byte>(inputPixels.Length);
            using var outputBuffer = engine.Accelerator.Allocate1D<byte>(output.Length);

            inputBuffer.CopyFromCPU(inputPixels);

            var kernel = GetKernel(engine);
            kernel(inputPixels.Length, inputBuffer.View, outputBuffer.View, width, height, threshold, applyThreshold);
            engine.Accelerator.Synchronize();

            outputBuffer.CopyToCPU(output);

            return output;
        }

        static void RobertsKernel(
            Index1D index,
            ArrayView1D<byte, Stride1D.Dense> input,
            ArrayView1D<byte, Stride1D.Dense> output,
            int width, int height,
            float threshold,
            bool applyThreshold)
        {
            int idx = (int)index;
            int y = idx / width;
            int x = idx % width;

            if (x >= width - 1 || y >= height - 1)
            {
                output[idx] = 0;
                return;
            }

            // Roberts Cross operators
            float gx = input[idx] - input[(y + 1) * width + (x + 1)];
            float gy = input[y * width + (x + 1)] - input[(y + 1) * width + x];

            float mag = XMath.Sqrt(gx * gx + gy * gy);

            if (applyThreshold)
            {
                output[idx] = (byte)(mag >= threshold ? 255 : 0);
            }
            else
            {
                output[idx] = (byte)XMath.Clamp(mag, 0.0f, 255.0f);
            }
        }
    }
}
