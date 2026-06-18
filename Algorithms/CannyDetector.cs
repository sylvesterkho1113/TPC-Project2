using ILGPU;
using ILGPU.Runtime;
using ILGPU.Algorithms;
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using VehicleEdgeDetection.Models;
using VehicleEdgeDetection.Engines;

namespace VehicleEdgeDetection.Algorithms
{
    public class CannyDetector : IEdgeDetector
    {
        public string Name => "Canny";

        private readonly object _lock = new object();
        
        // GPU Kernels
        private Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int, int>? _blurKernel;
        private Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int, int, float, float>? _nmsKernel;
        private Action<Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>? _hystKernel;
        private Action<Index1D, ArrayView1D<byte, Stride1D.Dense>>? _cleanKernel;

        private void CompileKernels(ILGPUEngine engine)
        {
            if (_blurKernel == null)
            {
                lock (_lock)
                {
                    if (_blurKernel == null)
                    {
                        _blurKernel = engine.Accelerator.LoadAutoGroupedStreamKernel<
                            Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int, int>(GaussianBlurKernel);
                        
                        _nmsKernel = engine.Accelerator.LoadAutoGroupedStreamKernel<
                            Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<byte, Stride1D.Dense>, int, int, float, float>(SobelNMSThresholdKernel);
                        
                        _hystKernel = engine.Accelerator.LoadAutoGroupedStreamKernel<
                            Index1D, ArrayView1D<byte, Stride1D.Dense>, ArrayView1D<int, Stride1D.Dense>, int, int>(HysteresisKernel);
                        
                        _cleanKernel = engine.Accelerator.LoadAutoGroupedStreamKernel<
                            Index1D, ArrayView1D<byte, Stride1D.Dense>>(CleanupKernel);
                    }
                }
            }
        }

        #region Sequential CPU Implementation

        public byte[] ProcessSequential(byte[] inputPixels, int width, int height, AlgorithmParameters parameters)
        {
            // Stage 1: Gaussian Blur
            byte[] blurred = GaussianBlurSeq(inputPixels, width, height);

            // Stage 2, 3 & 4: Gradients, NMS and Double Thresholding
            byte[] edges = SobelNMSThresholdSeq(blurred, width, height, parameters.CannyLowThreshold, parameters.CannyHighThreshold);

            // Stage 5: Hysteresis (Stack-based DFS)
            HysteresisSeq(edges, width, height);

            return edges;
        }

        private byte[] GaussianBlurSeq(byte[] input, int width, int height)
        {
            byte[] output = new byte[input.Length];
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    output[y * width + x] = ApplyGaussianBlurPixel(input, x, y, width, height);
                }
            }
            return output;
        }

        private byte[] SobelNMSThresholdSeq(byte[] blurred, int width, int height, float lowThreshold, float highThreshold)
        {
            byte[] edges = new byte[blurred.Length];
            for (int y = 1; y < height - 1; y++)
            {
                for (int x = 1; x < width - 1; x++)
                {
                    int idx = y * width + x;
                    float gx, gy;
                    float mag = GetGradientMagnitudeCPU(blurred, x, y, width, height, out gx, out gy);

                    if (mag < lowThreshold)
                    {
                        edges[idx] = 0;
                        continue;
                    }

                    float angle = (float)(Math.Atan2(gy, gx) * (180.0 / Math.PI));
                    if (angle < 0) angle += 180.0f;

                    float magN1 = 0, magN2 = 0;

                    if ((angle >= 0 && angle < 22.5) || (angle >= 157.5 && angle <= 180))
                    {
                        magN1 = GetGradientMagnitudeCPU(blurred, x - 1, y, width, height, out _, out _);
                        magN2 = GetGradientMagnitudeCPU(blurred, x + 1, y, width, height, out _, out _);
                    }
                    else if (angle >= 22.5 && angle < 67.5)
                    {
                        magN1 = GetGradientMagnitudeCPU(blurred, x + 1, y - 1, width, height, out _, out _);
                        magN2 = GetGradientMagnitudeCPU(blurred, x - 1, y + 1, width, height, out _, out _);
                    }
                    else if (angle >= 67.5 && angle < 112.5)
                    {
                        magN1 = GetGradientMagnitudeCPU(blurred, x, y - 1, width, height, out _, out _);
                        magN2 = GetGradientMagnitudeCPU(blurred, x, y + 1, width, height, out _, out _);
                    }
                    else
                    {
                        magN1 = GetGradientMagnitudeCPU(blurred, x - 1, y - 1, width, height, out _, out _);
                        magN2 = GetGradientMagnitudeCPU(blurred, x + 1, y + 1, width, height, out _, out _);
                    }

                    if (mag < magN1 || mag < magN2)
                    {
                        edges[idx] = 0;
                    }
                    else
                    {
                        edges[idx] = (byte)(mag >= highThreshold ? 255 : 128);
                    }
                }
            }
            return edges;
        }

        private void HysteresisSeq(byte[] edges, int width, int height)
        {
            Stack<int> stack = new Stack<int>();
            
            // Find all strong edges and push them to stack
            for (int i = 0; i < edges.Length; i++)
            {
                if (edges[i] == 255)
                {
                    stack.Push(i);
                }
            }

            // DFS propagation
            while (stack.Count > 0)
            {
                int currIdx = stack.Pop();
                int cy = currIdx / width;
                int cx = currIdx % width;

                // Check 8-neighborhood
                for (int ny = -1; ny <= 1; ny++)
                {
                    int nyVal = cy + ny;
                    if (nyVal < 0 || nyVal >= height) continue;

                    for (int nx = -1; nx <= 1; nx++)
                    {
                        int nxVal = cx + nx;
                        if (nxVal < 0 || nxVal >= width) continue;

                        int neighborIdx = nyVal * width + nxVal;
                        if (edges[neighborIdx] == 128)
                        {
                            edges[neighborIdx] = 255;
                            stack.Push(neighborIdx);
                        }
                    }
                }
            }

            // Suppress remaining weak edges
            for (int i = 0; i < edges.Length; i++)
            {
                if (edges[i] == 128)
                {
                    edges[i] = 0;
                }
            }
        }

        #endregion

        #region Parallel CPU Implementation

        public byte[] ProcessParallelCPU(byte[] inputPixels, int width, int height, AlgorithmParameters parameters)
        {
            // Stage 1: Gaussian Blur
            byte[] blurred = GaussianBlurParallel(inputPixels, width, height);

            // Stage 2, 3 & 4: Gradients, NMS and Double Thresholding
            byte[] edges = SobelNMSThresholdParallel(blurred, width, height, parameters.CannyLowThreshold, parameters.CannyHighThreshold);

            // Stage 5: Hysteresis (Iterative Label Propagation)
            HysteresisParallel(edges, width, height);

            return edges;
        }

        private byte[] GaussianBlurParallel(byte[] input, int width, int height)
        {
            byte[] output = new byte[input.Length];
            Parallel.For(0, height, y =>
            {
                for (int x = 0; x < width; x++)
                {
                    output[y * width + x] = ApplyGaussianBlurPixel(input, x, y, width, height);
                }
            });
            return output;
        }

        private byte[] SobelNMSThresholdParallel(byte[] blurred, int width, int height, float lowThreshold, float highThreshold)
        {
            byte[] edges = new byte[blurred.Length];
            Parallel.For(1, height - 1, y =>
            {
                for (int x = 1; x < width - 1; x++)
                {
                    int idx = y * width + x;
                    float gx, gy;
                    float mag = GetGradientMagnitudeCPU(blurred, x, y, width, height, out gx, out gy);

                    if (mag < lowThreshold)
                    {
                        edges[idx] = 0;
                        continue;
                    }

                    float angle = (float)(Math.Atan2(gy, gx) * (180.0 / Math.PI));
                    if (angle < 0) angle += 180.0f;

                    float magN1 = 0, magN2 = 0;

                    if ((angle >= 0 && angle < 22.5) || (angle >= 157.5 && angle <= 180))
                    {
                        magN1 = GetGradientMagnitudeCPU(blurred, x - 1, y, width, height, out _, out _);
                        magN2 = GetGradientMagnitudeCPU(blurred, x + 1, y, width, height, out _, out _);
                    }
                    else if (angle >= 22.5 && angle < 67.5)
                    {
                        magN1 = GetGradientMagnitudeCPU(blurred, x + 1, y - 1, width, height, out _, out _);
                        magN2 = GetGradientMagnitudeCPU(blurred, x - 1, y + 1, width, height, out _, out _);
                    }
                    else if (angle >= 67.5 && angle < 112.5)
                    {
                        magN1 = GetGradientMagnitudeCPU(blurred, x, y - 1, width, height, out _, out _);
                        magN2 = GetGradientMagnitudeCPU(blurred, x, y + 1, width, height, out _, out _);
                    }
                    else
                    {
                        magN1 = GetGradientMagnitudeCPU(blurred, x - 1, y - 1, width, height, out _, out _);
                        magN2 = GetGradientMagnitudeCPU(blurred, x + 1, y + 1, width, height, out _, out _);
                    }

                    if (mag < magN1 || mag < magN2)
                    {
                        edges[idx] = 0;
                    }
                    else
                    {
                        edges[idx] = (byte)(mag >= highThreshold ? 255 : 128);
                    }
                }
            });
            return edges;
        }

        private void HysteresisParallel(byte[] edges, int width, int height)
        {
            bool changed = true;
            int maxIterations = 20;
            int iter = 0;

            while (changed && iter < maxIterations)
            {
                changed = false;
                object localLock = new object();

                Parallel.For(1, height - 1, y =>
                {
                    bool localChanged = false;
                    for (int x = 1; x < width - 1; x++)
                    {
                        int idx = y * width + x;
                        if (edges[idx] == 128)
                        {
                            // Check 8 neighbors for strong edge
                            bool hasStrong = false;
                            for (int ny = -1; ny <= 1 && !hasStrong; ny++)
                            {
                                for (int nx = -1; nx <= 1; nx++)
                                {
                                    if (edges[(y + ny) * width + (x + nx)] == 255)
                                    {
                                        hasStrong = true;
                                        break;
                                    }
                                }
                            }

                            if (hasStrong)
                            {
                                edges[idx] = 255;
                                localChanged = true;
                            }
                        }
                    }

                    if (localChanged)
                    {
                        lock (localLock)
                        {
                            changed = true;
                        }
                    }
                });

                iter++;
            }

            // Suppress remaining weak edges
            Parallel.For(0, edges.Length, i =>
            {
                if (edges[i] == 128)
                {
                    edges[i] = 0;
                }
            });
        }

        #endregion

        #region Parallel GPU Implementation

        public byte[] ProcessParallelGPU(ILGPUEngine engine, byte[] inputPixels, int width, int height, AlgorithmParameters parameters)
        {
            CompileKernels(engine);

            // Allocate buffers
            using var inputBuffer = engine.Accelerator.Allocate1D<byte>(inputPixels.Length);
            using var blurredBuffer = engine.Accelerator.Allocate1D<byte>(inputPixels.Length);
            using var edgesBuffer = engine.Accelerator.Allocate1D<byte>(inputPixels.Length);
            using var changedBuffer = engine.Accelerator.Allocate1D<int>(1);

            // Copy input to GPU
            inputBuffer.CopyFromCPU(inputPixels);

            // 1. Launch Blur Kernel
            _blurKernel!(inputPixels.Length, inputBuffer.View, blurredBuffer.View, width, height);
            engine.Accelerator.Synchronize();

            // 2. Launch Sobel + NMS + Double Thresholding Kernel
            _nmsKernel!(inputPixels.Length, blurredBuffer.View, edgesBuffer.View, width, height, 
                        parameters.CannyLowThreshold, parameters.CannyHighThreshold);
            engine.Accelerator.Synchronize();

            // 3. Iterative Hysteresis Propagation Loop
            int[] changedHost = new int[1];
            bool hasChanged = true;
            int iter = 0;
            int maxIterations = 20;

            while (hasChanged && iter < maxIterations)
            {
                changedHost[0] = 0;
                changedBuffer.CopyFromCPU(changedHost);

                _hystKernel!(inputPixels.Length, edgesBuffer.View, changedBuffer.View, width, height);
                engine.Accelerator.Synchronize();

                changedBuffer.CopyToCPU(changedHost);
                hasChanged = changedHost[0] > 0;
                iter++;
            }

            // 4. Cleanup Kernel (suppress isolated weak edges)
            _cleanKernel!(inputPixels.Length, edgesBuffer.View);
            engine.Accelerator.Synchronize();

            // Copy output back to CPU
            byte[] output = new byte[inputPixels.Length];
            edgesBuffer.CopyToCPU(output);

            return output;
        }

        #endregion

        #region Helpers

        private static byte ApplyGaussianBlurPixel(byte[] input, int x, int y, int width, int height)
        {
            int sum = 0;
            for (int ky = -2; ky <= 2; ky++)
            {
                int cy = Math.Clamp(y + ky, 0, height - 1);
                for (int kx = -2; kx <= 2; kx++)
                {
                    int cx = Math.Clamp(x + kx, 0, width - 1);
                    int pixel = input[cy * width + cx];
                    int weight = GetGaussianWeight(kx, ky);
                    sum += pixel * weight;
                }
            }
            return (byte)(sum / 273);
        }

        private static int GetGaussianWeight(int kx, int ky)
        {
            int row = ky + 2;
            int col = kx + 2;
            if (row == 0 || row == 4)
            {
                if (col == 0 || col == 4) return 2;
                if (col == 1 || col == 3) return 4;
                return 5;
            }
            if (row == 1 || row == 3)
            {
                if (col == 0 || col == 4) return 4;
                if (col == 1 || col == 3) return 9;
                return 12;
            }
            // row == 2
            if (col == 0 || col == 4) return 5;
            if (col == 1 || col == 3) return 12;
            return 15;
        }

        private static float GetGradientMagnitudeCPU(byte[] input, int x, int y, int width, int height, out float gx, out float gy)
        {
            int xm1 = x > 0 ? x - 1 : 0;
            int xp1 = x < width - 1 ? x + 1 : width - 1;
            int ym1 = y > 0 ? y - 1 : 0;
            int yp1 = y < height - 1 ? y + 1 : height - 1;

            gx = -input[ym1 * width + xm1] + input[ym1 * width + xp1]
                 - 2.0f * input[y * width + xm1] + 2.0f * input[y * width + xp1]
                 - input[yp1 * width + xm1] + input[yp1 * width + xp1];

            gy = -input[ym1 * width + xm1] - 2.0f * input[ym1 * width + x] - input[ym1 * width + xp1]
                 + input[yp1 * width + xm1] + 2.0f * input[yp1 * width + x] + input[yp1 * width + xp1];

            return (float)Math.Sqrt(gx * gx + gy * gy);
        }

        #endregion

        #region GPU Kernels

        static void GaussianBlurKernel(
            Index1D index,
            ArrayView1D<byte, Stride1D.Dense> input,
            ArrayView1D<byte, Stride1D.Dense> output,
            int width, int height)
        {
            int idx = (int)index;
            int y = idx / width;
            int x = idx % width;

            int sum = 0;
            for (int ky = -2; ky <= 2; ky++)
            {
                int cy = ky + y;
                if (cy < 0) cy = 0;
                if (cy >= height) cy = height - 1;

                for (int kx = -2; kx <= 2; kx++)
                {
                    int cx = kx + x;
                    if (cx < 0) cx = 0;
                    if (cx >= width) cx = width - 1;

                    int pixel = input[cy * width + cx];
                    
                    // Gaussian weights 5x5
                    int row = ky + 2;
                    int col = kx + 2;
                    int weight = 0;
                    if (row == 0 || row == 4)
                    {
                        if (col == 0 || col == 4) weight = 2;
                        else if (col == 1 || col == 3) weight = 4;
                        else weight = 5;
                    }
                    else if (row == 1 || row == 3)
                    {
                        if (col == 0 || col == 4) weight = 4;
                        else if (col == 1 || col == 3) weight = 9;
                        else weight = 12;
                    }
                    else
                    {
                        if (col == 0 || col == 4) weight = 5;
                        else if (col == 1 || col == 3) weight = 12;
                        else weight = 15;
                    }

                    sum += pixel * weight;
                }
            }

            output[idx] = (byte)(sum / 273);
        }

        static float GetGradientMagnitudeGPU(
            ArrayView1D<byte, Stride1D.Dense> input,
            int x, int y, int width, int height,
            out float gx, out float gy)
        {
            int xm1 = x > 0 ? x - 1 : 0;
            int xp1 = x < width - 1 ? x + 1 : width - 1;
            int ym1 = y > 0 ? y - 1 : 0;
            int yp1 = y < height - 1 ? y + 1 : height - 1;

            gx = -input[ym1 * width + xm1] + input[ym1 * width + xp1]
                 - 2.0f * input[y * width + xm1] + 2.0f * input[y * width + xp1]
                 - input[yp1 * width + xm1] + input[yp1 * width + xp1];

            gy = -input[ym1 * width + xm1] - 2.0f * input[ym1 * width + x] - input[ym1 * width + xp1]
                 + input[yp1 * width + xm1] + 2.0f * input[yp1 * width + x] + input[yp1 * width + xp1];

            return XMath.Sqrt(gx * gx + gy * gy);
        }

        static void SobelNMSThresholdKernel(
            Index1D index,
            ArrayView1D<byte, Stride1D.Dense> blurred,
            ArrayView1D<byte, Stride1D.Dense> outputEdges,
            int width, int height,
            float lowThreshold, float highThreshold)
        {
            int idx = (int)index;
            int y = idx / width;
            int x = idx % width;

            if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1)
            {
                outputEdges[idx] = 0;
                return;
            }

            float gx, gy;
            float mag = GetGradientMagnitudeGPU(blurred, x, y, width, height, out gx, out gy);

            if (mag < lowThreshold)
            {
                outputEdges[idx] = 0;
                return;
            }

            float angle = XMath.Atan2(gy, gx) * (180.0f / 3.14159265f);
            if (angle < 0) angle += 180.0f;

            float magNeighbor1 = 0;
            float magNeighbor2 = 0;

            if ((angle >= 0 && angle < 22.5f) || (angle >= 157.5f && angle <= 180.0f))
            {
                float dummyGx, dummyGy;
                magNeighbor1 = GetGradientMagnitudeGPU(blurred, x - 1, y, width, height, out dummyGx, out dummyGy);
                magNeighbor2 = GetGradientMagnitudeGPU(blurred, x + 1, y, width, height, out dummyGx, out dummyGy);
            }
            else if (angle >= 22.5f && angle < 67.5f)
            {
                float dummyGx, dummyGy;
                magNeighbor1 = GetGradientMagnitudeGPU(blurred, x + 1, y - 1, width, height, out dummyGx, out dummyGy);
                magNeighbor2 = GetGradientMagnitudeGPU(blurred, x - 1, y + 1, width, height, out dummyGx, out dummyGy);
            }
            else if (angle >= 67.5f && angle < 112.5f)
            {
                float dummyGx, dummyGy;
                magNeighbor1 = GetGradientMagnitudeGPU(blurred, x, y - 1, width, height, out dummyGx, out dummyGy);
                magNeighbor2 = GetGradientMagnitudeGPU(blurred, x, y + 1, width, height, out dummyGx, out dummyGy);
            }
            else
            {
                float dummyGx, dummyGy;
                magNeighbor1 = GetGradientMagnitudeGPU(blurred, x - 1, y - 1, width, height, out dummyGx, out dummyGy);
                magNeighbor2 = GetGradientMagnitudeGPU(blurred, x + 1, y + 1, width, height, out dummyGx, out dummyGy);
            }

            if (mag < magNeighbor1 || mag < magNeighbor2)
            {
                outputEdges[idx] = 0;
            }
            else
            {
                outputEdges[idx] = (byte)(mag >= highThreshold ? 255 : 128);
            }
        }

        static void HysteresisKernel(
            Index1D index,
            ArrayView1D<byte, Stride1D.Dense> edges,
            ArrayView1D<int, Stride1D.Dense> changed,
            int width, int height)
        {
            int idx = (int)index;
            int y = idx / width;
            int x = idx % width;

            if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return;

            if (edges[idx] == 128)
            {
                bool hasStrong = false;
                for (int ny = -1; ny <= 1 && !hasStrong; ny++)
                {
                    for (int nx = -1; nx <= 1; nx++)
                    {
                        if (edges[(y + ny) * width + (x + nx)] == 255)
                        {
                            hasStrong = true;
                            break;
                        }
                    }
                }

                if (hasStrong)
                {
                    edges[idx] = 255;
                    // Signal convergence flag
                    ILGPU.Atomic.Exchange(ref changed[0], 1);
                }
            }
        }

        static void CleanupKernel(
            Index1D index,
            ArrayView1D<byte, Stride1D.Dense> edges)
        {
            int idx = (int)index;
            if (edges[idx] == 128)
            {
                edges[idx] = 0;
            }
        }

        #endregion
    }
}
