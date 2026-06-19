using System;
using Xunit;
using ILGPU;
using ILGPU.Algorithms;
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

        [Fact]
        public async Task TestViewModelRunProcessingAsync()
        {
            var vm = new ViewModels.MainWindowViewModel();

            // Ensure synthetic images are loaded
            Assert.True(vm.LoadedImages.Count > 0);

            // Configure parameters
            vm.IsSobelSelected = true;
            vm.Threshold = 50.0f;
            vm.ResizeImage = true;
            vm.MaxWidth = 300; // Small resolution for fast test execution

            // Run processing task
            await vm.RunProcessingAsync();

            // Pump the Avalonia UI dispatcher queue to execute posted UI thread actions
            Avalonia.Threading.Dispatcher.UIThread.RunJobs();

            // Verify exactly 3 grouped engine results are produced
            Assert.Equal(3, vm.BenchmarkResults.Count);

            var seqRes = System.Linq.Enumerable.FirstOrDefault(vm.BenchmarkResults, r => r.Mode == "Sequential CPU");
            var cpuRes = System.Linq.Enumerable.FirstOrDefault(vm.BenchmarkResults, r => r.Mode == "Parallel CPU");
            var gpuRes = System.Linq.Enumerable.FirstOrDefault(vm.BenchmarkResults, r => r.Mode == "Parallel GPU");

            Assert.NotNull(seqRes);
            Assert.NotNull(cpuRes);
            Assert.NotNull(gpuRes);

            // Assert correct image counts
            Assert.Equal(vm.LoadedImages.Count, seqRes.ImageCount);
            Assert.Equal(vm.LoadedImages.Count, cpuRes.ImageCount);
            Assert.Equal(vm.LoadedImages.Count, gpuRes.ImageCount);

            // Assert positive durations and speedup rates
            Assert.True(seqRes.ElapsedMilliseconds > 0);
            Assert.True(cpuRes.ElapsedMilliseconds > 0);
            Assert.True(gpuRes.ElapsedMilliseconds > 0);

            Assert.Equal(1.0, seqRes.Speedup);
            Assert.True(cpuRes.Speedup > 0);
            Assert.True(gpuRes.Speedup > 0);
        }

        [Fact]
        public void TestILGPUDeviceSelection()
        {
            using var context = ILGPU.Context.Create(builder => builder.Default().EnableAlgorithms());
            int deviceCount = context.Devices.Length;
            Assert.True(deviceCount > 0);

            // Verify that we can instantiate the engine for each available index
            for (int i = 0; i < deviceCount; i++)
            {
                using var engine = new ILGPUEngine(i);
                Assert.NotNull(engine.Accelerator);
                Assert.False(string.IsNullOrEmpty(engine.DeviceName));
            }
        }
    }
}
