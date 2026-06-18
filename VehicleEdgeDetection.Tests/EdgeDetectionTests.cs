using System;
using Xunit;
using VehicleEdgeDetection.Algorithms;
using VehicleEdgeDetection.Models;
using VehicleEdgeDetection.Engines;

namespace VehicleEdgeDetection.Tests
{
    public class EdgeDetectionTests
    {
        private (byte[] pixels, int width, int height) CreateSyntheticImage()
        {
            int width = 100;
            int height = 100;
            byte[] pixels = new byte[width * height];

            // Create a white square in the center of a black background
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    if (x >= 25 && x < 75 && y >= 25 && y < 75)
                    {
                        pixels[y * width + x] = 255;
                    }
                    else
                    {
                        pixels[y * width + x] = 0;
                    }
                }
            }

            return (pixels, width, height);
        }

        private AlgorithmParameters GetTestParameters()
        {
            return new AlgorithmParameters
            {
                Threshold = 50.0f,
                ApplyThreshold = true,
                CannyLowThreshold = 30.0f,
                CannyHighThreshold = 80.0f,
                GaussianSigma = 1.4f,
                ResizeImage = false
            };
        }

        [Fact]
        public void TestSobelDetector()
        {
            var (pixels, width, height) = CreateSyntheticImage();
            var parameters = GetTestParameters();
            var detector = new SobelDetector();

            // Run CPU Sequential
            byte[] seqOut = detector.ProcessSequential(pixels, width, height, parameters);

            // Run CPU Parallel
            byte[] cpuOut = detector.ProcessParallelCPU(pixels, width, height, parameters);

            // Verify lengths
            Assert.Equal(pixels.Length, seqOut.Length);
            Assert.Equal(pixels.Length, cpuOut.Length);

            // CPU Sequential vs Parallel CPU must match 100%
            Assert.Equal(seqOut, cpuOut);

            // Run GPU
            using var engine = new ILGPUEngine();
            byte[] gpuOut = detector.ProcessParallelGPU(engine, pixels, width, height, parameters);
            Assert.Equal(pixels.Length, gpuOut.Length);

            // Verify GPU vs CPU matching (exact match for Sobel on synthetic edges)
            Assert.Equal(seqOut, gpuOut);
        }

        [Fact]
        public void TestPrewittDetector()
        {
            var (pixels, width, height) = CreateSyntheticImage();
            var parameters = GetTestParameters();
            var detector = new PrewittDetector();

            byte[] seqOut = detector.ProcessSequential(pixels, width, height, parameters);
            byte[] cpuOut = detector.ProcessParallelCPU(pixels, width, height, parameters);

            Assert.Equal(seqOut, cpuOut);

            using var engine = new ILGPUEngine();
            byte[] gpuOut = detector.ProcessParallelGPU(engine, pixels, width, height, parameters);
            
            Assert.Equal(seqOut, gpuOut);
        }

        [Fact]
        public void TestRobertsDetector()
        {
            var (pixels, width, height) = CreateSyntheticImage();
            var parameters = GetTestParameters();
            var detector = new RobertsDetector();

            byte[] seqOut = detector.ProcessSequential(pixels, width, height, parameters);
            byte[] cpuOut = detector.ProcessParallelCPU(pixels, width, height, parameters);

            Assert.Equal(seqOut, cpuOut);

            using var engine = new ILGPUEngine();
            byte[] gpuOut = detector.ProcessParallelGPU(engine, pixels, width, height, parameters);

            Assert.Equal(seqOut, gpuOut);
        }

        [Fact]
        public void TestCannyDetector()
        {
            var (pixels, width, height) = CreateSyntheticImage();
            var parameters = GetTestParameters();
            var detector = new CannyDetector();

            byte[] seqOut = detector.ProcessSequential(pixels, width, height, parameters);
            byte[] cpuOut = detector.ProcessParallelCPU(pixels, width, height, parameters);

            // CPU Sequential vs CPU Parallel must match exactly
            Assert.Equal(seqOut, cpuOut);

            using var engine = new ILGPUEngine();
            byte[] gpuOut = detector.ProcessParallelGPU(engine, pixels, width, height, parameters);

            // Validate that the output pixels match with >99% similarity.
            // Minor float rounding near thresholds on different architectures (CPU vs GPU) is expected.
            int matchingPixels = 0;
            for (int i = 0; i < seqOut.Length; i++)
            {
                if (seqOut[i] == gpuOut[i])
                {
                    matchingPixels++;
                }
            }

            double matchRate = (double)matchingPixels / seqOut.Length;
            Assert.True(matchRate > 0.99, $"GPU output similarity was {matchRate:P2}, expected > 99.0%");
        }

        [Fact]
        public void TestGenerateSampleImages()
        {
            string baseDir = AppContext.BaseDirectory;
            string? current = baseDir;
            string sampleDir = System.IO.Path.Combine(baseDir, "SampleImages");
            while (current != null)
            {
                if (System.IO.Directory.GetFiles(current, "*.sln").Length > 0)
                {
                    sampleDir = System.IO.Path.Combine(current, "SampleImages");
                    break;
                }
                current = System.IO.Directory.GetParent(current)?.FullName;
            }

            if (!System.IO.Directory.Exists(sampleDir))
            {
                System.IO.Directory.CreateDirectory(sampleDir);
            }

            string img1 = System.IO.Path.Combine(sampleDir, "traffic_frame_1.png");
            string img2 = System.IO.Path.Combine(sampleDir, "traffic_frame_2.png");
            string img3 = System.IO.Path.Combine(sampleDir, "traffic_frame_3.png");

            // Call the static generation method from MainWindowViewModel
            ViewModels.MainWindowViewModel.GenerateTrafficImage(img1, 800, 600, 1);
            ViewModels.MainWindowViewModel.GenerateTrafficImage(img2, 800, 600, 2);
            ViewModels.MainWindowViewModel.GenerateTrafficImage(img3, 1024, 768, 3);

            Assert.True(System.IO.File.Exists(img1));
            Assert.True(System.IO.File.Exists(img2));
            Assert.True(System.IO.File.Exists(img3));
        }
    }
}
