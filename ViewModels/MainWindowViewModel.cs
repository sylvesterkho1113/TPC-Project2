using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Platform.Storage;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using VehicleEdgeDetection.Algorithms;
using VehicleEdgeDetection.Engines;
using VehicleEdgeDetection.Models;

namespace VehicleEdgeDetection.ViewModels
{
    public partial class MainWindowViewModel : ViewModelBase
    {
        [ObservableProperty]
        private string _inputFolder = "";

        [ObservableProperty]
        private string _outputFolder = "";

        [ObservableProperty]
        private bool _isSobelSelected = true;

        [ObservableProperty]
        private bool _isPrewittSelected = false;

        [ObservableProperty]
        private bool _isRobertsSelected = false;

        [ObservableProperty]
        private bool _isCannySelected = false;

        [ObservableProperty]
        private float _threshold = 50.0f;

        [ObservableProperty]
        private float _cannyLowThreshold = 30.0f;

        [ObservableProperty]
        private float _cannyHighThreshold = 80.0f;

        [ObservableProperty]
        private float _gaussianSigma = 1.4f;

        [ObservableProperty]
        private bool _resizeImage = true;

        [ObservableProperty]
        private int _maxWidth = 800;

        [ObservableProperty]
        private string _deviceInfo = "Scanning devices...";

        [ObservableProperty]
        private ObservableCollection<ILGPUDeviceItem> _availableDevices = new();

        [ObservableProperty]
        private ILGPUDeviceItem? _selectedDevice;

        [ObservableProperty]
        private string _statusText = "Idle";

        [ObservableProperty]
        private double _progressValue = 0.0;

        [ObservableProperty]
        private string _logContent = "";

        [ObservableProperty]
        private Avalonia.Media.Imaging.Bitmap? _originalImage;

        [ObservableProperty]
        private Avalonia.Media.Imaging.Bitmap? _processedImage;

        [ObservableProperty]
        private ObservableCollection<BenchmarkResult> _benchmarkResults = new();

        [ObservableProperty]
        private ObservableCollection<string> _loadedImages = new();

        [ObservableProperty]
        private string? _selectedImageName;

        public MainWindowViewModel()
        {
            // Scan devices asynchronously in the background to avoid startup delay
            Task.Run(() =>
            {
                try
                {
                    using var context = ILGPU.Context.CreateDefault();
                    var tempDevices = new List<ILGPUDeviceItem>();
                    int idx = 0;
                    foreach (var device in context.Devices)
                    {
                        tempDevices.Add(new ILGPUDeviceItem
                        {
                            Index = idx,
                            Name = device.Name,
                            Type = device.AcceleratorType.ToString()
                        });
                        idx++;
                    }

                    Avalonia.Threading.Dispatcher.UIThread.Post(() =>
                    {
                        AvailableDevices.Clear();
                        foreach (var d in tempDevices)
                        {
                            AvailableDevices.Add(d);
                        }

                        // Default select GPU1 (index 1) if available, else first device
                        if (AvailableDevices.Count > 1)
                        {
                            SelectedDevice = AvailableDevices[1];
                        }
                        else if (AvailableDevices.Count > 0)
                        {
                            SelectedDevice = AvailableDevices[0];
                        }
                    });
                }
                catch (Exception ex)
                {
                    Avalonia.Threading.Dispatcher.UIThread.Post(() =>
                    {
                        DeviceInfo = $"Device Scan Error: {ex.Message}";
                    });
                }
            });

            Log("Parallel Edge Detection Performance System Initialized.");
            
            try
            {
                CreateSyntheticDataset();
            }
            catch (Exception ex)
            {
                Log($"Failed to initialize dataset: {ex.Message}");
            }
        }

        private void CreateSyntheticDataset()
        {
            // Determine project root directory by traversing upwards
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string sampleDir = Path.Combine(baseDir, "SampleImages");

            string? current = baseDir;
            while (current != null)
            {
                if (Directory.GetFiles(current, "*.sln").Length > 0)
                {
                    sampleDir = Path.Combine(current, "SampleImages");
                    break;
                }
                current = Directory.GetParent(current)?.FullName;
            }

            if (!Directory.Exists(sampleDir))
            {
                Directory.CreateDirectory(sampleDir);
            }

            // Generate 3 sample images if none exist
            if (Directory.GetFiles(sampleDir).Length == 0)
            {
                GenerateTrafficImage(Path.Combine(sampleDir, "traffic_frame_1.png"), 800, 600, 1);
                GenerateTrafficImage(Path.Combine(sampleDir, "traffic_frame_2.png"), 800, 600, 2);
                GenerateTrafficImage(Path.Combine(sampleDir, "traffic_frame_3.png"), 1024, 768, 3);
                Log("Generated synthetic traffic dataset (3 frames).");
            }

            InputFolder = sampleDir;

            string outDir = Path.Combine(sampleDir, "Outputs");
            if (!Directory.Exists(outDir))
            {
                Directory.CreateDirectory(outDir);
            }
            OutputFolder = outDir;

            LoadImagesFromFolder();
        }

        public static void GenerateTrafficImage(string path, int width, int height, int seed)
        {
            using var image = new Image<Rgb24>(width, height);
            
            // Fill background: dark road and green fields
            image.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < accessor.Height; y++)
                {
                    var row = accessor.GetRowSpan(y);
                    Rgb24 grassColor = new Rgb24(34, 139, 34); // Forest green
                    Rgb24 roadColor = new Rgb24(50, 50, 50); // Asphalt dark gray
                    
                    for (int x = 0; x < accessor.Width; x++)
                    {
                        // Road takes up middle 60%
                        int roadStart = width * 2 / 10;
                        int roadEnd = width * 8 / 10;
                        if (x >= roadStart && x <= roadEnd)
                        {
                            row[x] = roadColor;
                        }
                        else
                        {
                            row[x] = grassColor;
                        }
                    }
                }
            });

            // Draw highway lines
            int roadCenter = width / 2;
            int roadStartPos = width * 2 / 10;
            int roadEndPos = width * 8 / 10;

            // Dashed gold center line
            for (int y = 20; y < height; y += 80)
            {
                int laneLen = 40;
                int drawEnd = Math.Min(y + laneLen, height);
                for (int ly = y; ly < drawEnd; ly++)
                {
                    for (int lx = roadCenter - 3; lx <= roadCenter + 3; lx++)
                    {
                        image[lx, ly] = new Rgb24(255, 215, 0); // Gold
                    }
                }
            }

            // Solid white borders
            for (int y = 0; y < height; y++)
            {
                for (int lx = roadStartPos - 4; lx <= roadStartPos + 4; lx++)
                    image[lx, y] = new Rgb24(230, 230, 230);
                for (int lx = roadEndPos - 4; lx <= roadEndPos + 4; lx++)
                    image[lx, y] = new Rgb24(230, 230, 230);
            }

            // Draw vehicles
            if (seed == 1 || seed == 3)
            {
                // Car 1: Red SUV in Left Lane
                DrawRectangle(image, roadStartPos + 50, height * 2 / 10, 80, 130, new Rgb24(220, 20, 60)); // Crimson body
                DrawRectangle(image, roadStartPos + 60, height * 2 / 10 + 30, 60, 55, new Rgb24(173, 216, 230)); // Windshield
                // Wheels
                DrawRectangle(image, roadStartPos + 44, height * 2 / 10 + 15, 7, 25, new Rgb24(0, 0, 0));
                DrawRectangle(image, roadStartPos + 129, height * 2 / 10 + 15, 7, 25, new Rgb24(0, 0, 0));
                DrawRectangle(image, roadStartPos + 44, height * 2 / 10 + 90, 7, 25, new Rgb24(0, 0, 0));
                DrawRectangle(image, roadStartPos + 129, height * 2 / 10 + 90, 7, 25, new Rgb24(0, 0, 0));

                // Car 2: Blue Sedan in Right Lane
                DrawRectangle(image, roadCenter + 50, height * 5 / 10, 70, 110, new Rgb24(30, 144, 255)); // Blue body
                DrawRectangle(image, roadCenter + 58, height * 5 / 10 + 25, 54, 45, new Rgb24(173, 216, 230)); // Cabin
                // Wheels
                DrawRectangle(image, roadCenter + 45, height * 5 / 10 + 12, 6, 22, new Rgb24(0, 0, 0));
                DrawRectangle(image, roadCenter + 119, height * 5 / 10 + 12, 6, 22, new Rgb24(0, 0, 0));
                DrawRectangle(image, roadCenter + 45, height * 5 / 10 + 75, 6, 22, new Rgb24(0, 0, 0));
                DrawRectangle(image, roadCenter + 119, height * 5 / 10 + 75, 6, 22, new Rgb24(0, 0, 0));
            }

            if (seed == 2 || seed == 3)
            {
                // Semi-Truck in Right Lane
                DrawRectangle(image, roadCenter + 45, height * 1 / 10, 90, 240, new Rgb24(240, 240, 240)); // Silver trailer
                DrawRectangle(image, roadCenter + 50, height * 1 / 10 + 240, 80, 50, new Rgb24(255, 69, 0)); // Orange Cab
                DrawRectangle(image, roadCenter + 55, height * 1 / 10 + 255, 70, 20, new Rgb24(0, 0, 0)); // Windshield

                // Car 3: Lime Green Hatchback in Left Lane
                DrawRectangle(image, roadStartPos + 60, height * 6 / 10, 66, 100, new Rgb24(50, 205, 50)); // Lime body
                DrawRectangle(image, roadStartPos + 66, height * 6 / 10 + 22, 54, 40, new Rgb24(173, 216, 230)); // Windshield
            }

            image.Save(path);
        }

        private static void DrawRectangle(Image<Rgb24> img, int x, int y, int w, int h, Rgb24 color)
        {
            for (int cy = y; cy < y + h; cy++)
            {
                if (cy < 0 || cy >= img.Height) continue;
                for (int cx = x; cx < x + w; cx++)
                {
                    if (cx < 0 || cx >= img.Width) continue;
                    img[cx, cy] = color;
                }
            }
        }

        partial void OnSelectedImageNameChanged(string? value)
        {
            if (string.IsNullOrEmpty(value) || string.IsNullOrEmpty(InputFolder))
            {
                OriginalImage = null;
                ProcessedImage = null;
                return;
            }

            try
            {
                string fullPath = Path.Combine(InputFolder, value);
                var parameters = GetParameters();
                var (pixels, width, height) = LoadAndPreprocessImage(fullPath, parameters);
                OriginalImage = ConvertGrayscaleToBitmap(pixels, width, height);
                
                // Attempt to load the processed output if it exists
                string algName = "Canny";
                if (IsSobelSelected) algName = "Sobel";
                else if (IsPrewittSelected) algName = "Prewitt";
                else if (IsRobertsSelected) algName = "Roberts";

                string cleanName = Path.GetFileNameWithoutExtension(value);
                string ext = Path.GetExtension(value);
                string outputFilename = $"{cleanName}_{algName.ToLower()}{ext}";
                string outputPath = Path.Combine(OutputFolder, outputFilename);

                if (!string.IsNullOrEmpty(OutputFolder) && Directory.Exists(OutputFolder) && File.Exists(outputPath))
                {
                    using var outImage = Image.Load<L8>(outputPath);
                    byte[] outPixels = new byte[outImage.Width * outImage.Height];
                    outImage.ProcessPixelRows(accessor =>
                    {
                        for (int y = 0; y < accessor.Height; y++)
                        {
                            var row = accessor.GetRowSpan(y);
                            for (int x = 0; x < accessor.Width; x++)
                            {
                                outPixels[y * outImage.Width + x] = row[x].PackedValue;
                            }
                        }
                    });
                    ProcessedImage = ConvertGrayscaleToBitmap(outPixels, outImage.Width, outImage.Height);
                }
                else
                {
                    ProcessedImage = null;
                }

                Log($"Loaded previews for image: {value} ({width}x{height})");
            }
            catch (Exception ex)
            {
                Log($"Error loading image previews: {ex.Message}");
            }
        }

        partial void OnIsSobelSelectedChanged(bool value)
        {
            if (value)
            {
                IsPrewittSelected = false;
                IsRobertsSelected = false;
                IsCannySelected = false;
            }
        }

        partial void OnIsPrewittSelectedChanged(bool value)
        {
            if (value)
            {
                IsSobelSelected = false;
                IsRobertsSelected = false;
                IsCannySelected = false;
            }
        }

        partial void OnIsRobertsSelectedChanged(bool value)
        {
            if (value)
            {
                IsSobelSelected = false;
                IsPrewittSelected = false;
                IsCannySelected = false;
            }
        }

        partial void OnIsCannySelectedChanged(bool value)
        {
            if (value)
            {
                IsSobelSelected = false;
                IsPrewittSelected = false;
                IsRobertsSelected = false;
            }
        }

        [RelayCommand]
        public async Task BrowseInputFolderAsync()
        {
            var window = (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)?.MainWindow;
            if (window == null) return;

            var result = await window.StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
            {
                Title = "Select Dataset Image Directory",
                AllowMultiple = false
            });

            if (result.Count > 0)
            {
                InputFolder = result[0].Path.LocalPath;
                LoadImagesFromFolder();
            }
        }

        [RelayCommand]
        public async Task BrowseOutputFolderAsync()
        {
            var window = (Application.Current?.ApplicationLifetime as IClassicDesktopStyleApplicationLifetime)?.MainWindow;
            if (window == null) return;

            var result = await window.StorageProvider.OpenFolderPickerAsync(new FolderPickerOpenOptions
            {
                Title = "Select Output Save Directory",
                AllowMultiple = false
            });

            if (result.Count > 0)
            {
                OutputFolder = result[0].Path.LocalPath;
                Log($"Selected output folder: {OutputFolder}");
            }
        }

        [RelayCommand]
        public async Task RunProcessingAsync()
        {
            if (string.IsNullOrEmpty(InputFolder) || LoadedImages.Count == 0)
            {
                Log("Warning: Input folder is empty or not selected.");
                return;
            }

            if (!IsSobelSelected && !IsPrewittSelected && !IsRobertsSelected && !IsCannySelected)
            {
                Log("Warning: Select an edge detection algorithm.");
                return;
            }

            StatusText = "Running Batch Processing in Parallel...";
            ProgressValue = 5;
            BenchmarkResults.Clear();

            await Task.Run(() =>
            {
                try
                {
                    using var gpuEngine = new ILGPUEngine(SelectedDevice?.Index);
                    var parameters = GetParameters();

                    Log($"Device used for Parallel GPU: {gpuEngine.DeviceName}");
                    Log($"Starting concurrent batch processing on {LoadedImages.Count} images...");

                    IEdgeDetector detector;
                    if (IsSobelSelected) detector = new SobelDetector();
                    else if (IsPrewittSelected) detector = new PrewittDetector();
                    else if (IsRobertsSelected) detector = new RobertsDetector();
                    else detector = new CannyDetector();

                    Log($"Algorithm: {detector.Name}");

                    var allImageResults = new List<BenchmarkResult>();
                    object resultsLock = new object();

                    byte[]? selectedImageOutput = null;
                    int selectedImageWidth = 0;
                    int selectedImageHeight = 0;
                    object selectedImageLock = new object();

                    int completedImages = 0;
                    int totalImages = LoadedImages.Count;

                    var batchTimer = System.Diagnostics.Stopwatch.StartNew();

                    Parallel.ForEach(LoadedImages, imageName =>
                    {
                        try
                        {
                            string imagePath = Path.Combine(InputFolder, imageName);
                            var (pixels, width, height) = LoadAndPreprocessImage(imagePath, parameters);

                            Log($"[Thread {System.Threading.Thread.CurrentThread.ManagedThreadId}] Loaded and preprocessed {imageName} ({width}x{height})");

                            // 1. Sequential CPU
                            var sw = System.Diagnostics.Stopwatch.StartNew();
                            var seqOut = detector.ProcessSequential(pixels, width, height, parameters);
                            sw.Stop();
                            double seqMs = sw.Elapsed.TotalMilliseconds;

                            // 2. Parallel CPU
                            sw.Restart();
                            var cpuOut = detector.ProcessParallelCPU(pixels, width, height, parameters);
                            sw.Stop();
                            double cpuMs = sw.Elapsed.TotalMilliseconds;

                            // 3. Parallel GPU (ILGPU)
                            sw.Restart();
                            var gpuOut = detector.ProcessParallelGPU(gpuEngine, pixels, width, height, parameters);
                            sw.Stop();
                            double gpuMs = sw.Elapsed.TotalMilliseconds;

                            Log($"[Thread {System.Threading.Thread.CurrentThread.ManagedThreadId}] Completed {imageName}: Seq={seqMs:F2}ms, CPU={cpuMs:F2}ms, GPU={gpuMs:F2}ms");

                            lock (resultsLock)
                            {
                                allImageResults.Add(new BenchmarkResult { Mode = "Sequential CPU", ElapsedMilliseconds = seqMs });
                                allImageResults.Add(new BenchmarkResult { Mode = "Parallel CPU", ElapsedMilliseconds = cpuMs });
                                allImageResults.Add(new BenchmarkResult { Mode = "Parallel GPU", ElapsedMilliseconds = gpuMs });
                            }

                            if (imageName == SelectedImageName)
                            {
                                lock (selectedImageLock)
                                {
                                    selectedImageOutput = gpuOut;
                                    selectedImageWidth = width;
                                    selectedImageHeight = height;
                                }
                            }

                            // Save image to output folder
                            if (!string.IsNullOrEmpty(OutputFolder) && Directory.Exists(OutputFolder))
                            {
                                SaveImageToFolder(gpuOut, width, height, detector.Name, OutputFolder, imageName);
                            }

                            int done = System.Threading.Interlocked.Increment(ref completedImages);
                            Avalonia.Threading.Dispatcher.UIThread.Post(() =>
                            {
                                StatusText = $"Processed {done} of {totalImages} images...";
                                ProgressValue = 5 + ((double)done / totalImages) * 90;
                            });
                        }
                        catch (Exception ex)
                        {
                            Log($"Error processing image {imageName}: {ex.Message}");
                        }
                    });

                    batchTimer.Stop();
                    Log($"\nAll {totalImages} images processed. Total batch parallel time: {batchTimer.ElapsedMilliseconds} ms");

                    // Compute overall averages and totals
                    double seqTotal = allImageResults.Where(r => r.Mode == "Sequential CPU").Sum(r => r.ElapsedMilliseconds);
                    double cpuTotal = allImageResults.Where(r => r.Mode == "Parallel CPU").Sum(r => r.ElapsedMilliseconds);
                    double gpuTotal = allImageResults.Where(r => r.Mode == "Parallel GPU").Sum(r => r.ElapsedMilliseconds);

                    double seqAvg = seqTotal / Math.Max(1, totalImages);
                    double cpuAvg = cpuTotal / Math.Max(1, totalImages);
                    double gpuAvg = gpuTotal / Math.Max(1, totalImages);

                    Log($"\n==========================================");
                    Log($"BATCH PROCESSING RESULTS (Across {totalImages} frames)");
                    Log($"Sequential CPU | Total: {seqTotal:F2} ms | Avg: {seqAvg:F2} ms");
                    Log($"Parallel CPU   | Total: {cpuTotal:F2} ms | Avg: {cpuAvg:F2} ms (Speedup: {seqTotal / Math.Max(cpuTotal, 0.001):F2}x)");
                    Log($"Parallel GPU   | Total: {gpuTotal:F2} ms | Avg: {gpuAvg:F2} ms (Speedup: {seqTotal / Math.Max(gpuTotal, 0.001):F2}x)");
                    Log($"==========================================");

                    // Update UI properties
                    Avalonia.Threading.Dispatcher.UIThread.Post(() =>
                    {
                        var seqResult = new BenchmarkResult
                        {
                            AlgorithmName = detector.Name,
                            Mode = "Sequential CPU",
                            ElapsedMilliseconds = seqTotal,
                            ImageCount = totalImages,
                            Speedup = 1.0
                        };

                        var cpuResult = new BenchmarkResult
                        {
                            AlgorithmName = detector.Name,
                            Mode = "Parallel CPU",
                            ElapsedMilliseconds = cpuTotal,
                            ImageCount = totalImages,
                            Speedup = seqTotal / Math.Max(cpuTotal, 0.001)
                        };

                        var gpuResult = new BenchmarkResult
                        {
                            AlgorithmName = detector.Name,
                            Mode = "Parallel GPU",
                            ElapsedMilliseconds = gpuTotal,
                            ImageCount = totalImages,
                            Speedup = seqTotal / Math.Max(gpuTotal, 0.001)
                        };

                        double maxSpeedup = Math.Max(1.0, Math.Max(cpuResult.Speedup, gpuResult.Speedup));
                        seqResult.BarWidth = (seqResult.Speedup / maxSpeedup) * 300;
                        cpuResult.BarWidth = (cpuResult.Speedup / maxSpeedup) * 300;
                        gpuResult.BarWidth = (gpuResult.Speedup / maxSpeedup) * 300;

                        BenchmarkResults.Add(seqResult);
                        BenchmarkResults.Add(cpuResult);
                        BenchmarkResults.Add(gpuResult);

                        if (selectedImageOutput != null)
                        {
                            ProcessedImage = ConvertGrayscaleToBitmap(selectedImageOutput, selectedImageWidth, selectedImageHeight);
                        }

                        StatusText = "Batch Execution Complete";
                        ProgressValue = 100;
                        Log("\nAll benchmarks and edge detection routines finished successfully.");
                    });
                }
                catch (Exception ex)
                {
                    Avalonia.Threading.Dispatcher.UIThread.Post(() =>
                    {
                        StatusText = "Error during execution";
                        ProgressValue = 0;
                        Log($"Critical Error during batch parallel run: {ex.Message}");
                    });
                }
            });
        }

        private void LoadImagesFromFolder()
        {
            LoadedImages.Clear();
            if (string.IsNullOrEmpty(InputFolder) || !Directory.Exists(InputFolder))
            {
                Log("Invalid input folder.");
                return;
            }

            var extensions = new[] { ".jpg", ".jpeg", ".png", ".bmp" };
            var files = Directory.GetFiles(InputFolder)
                                 .Where(f => extensions.Contains(Path.GetExtension(f).ToLower()))
                                 .Select(Path.GetFileName)
                                 .Cast<string>()
                                 .ToList();

            foreach (var file in files)
            {
                LoadedImages.Add(file);
            }

            Log($"Scanned folder. Loaded {LoadedImages.Count} images.");

            if (LoadedImages.Count > 0)
            {
                SelectedImageName = LoadedImages[0];
            }
        }

        private AlgorithmParameters GetParameters()
        {
            return new AlgorithmParameters
            {
                Threshold = Threshold,
                ApplyThreshold = true, // Force threshold logic for clean bounds
                CannyLowThreshold = CannyLowThreshold,
                CannyHighThreshold = CannyHighThreshold,
                GaussianSigma = GaussianSigma,
                ResizeImage = ResizeImage,
                MaxWidth = MaxWidth
            };
        }

        private (byte[] pixels, int width, int height) LoadAndPreprocessImage(string filePath, AlgorithmParameters parameters)
        {
            using var image = Image.Load<Rgb24>(filePath);

            if (parameters.ResizeImage && image.Width > parameters.MaxWidth)
            {
                int newWidth = parameters.MaxWidth;
                int newHeight = (int)Math.Round((double)image.Height * newWidth / image.Width);
                image.Mutate(x => x.Resize(newWidth, newHeight));
            }

            int width = image.Width;
            int height = image.Height;
            byte[] pixels = new byte[width * height];

            image.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < accessor.Height; y++)
                {
                    var row = accessor.GetRowSpan(y);
                    for (int x = 0; x < accessor.Width; x++)
                    {
                        var color = row[x];
                        // Grayscale conversion using luma coefficients
                        byte gray = (byte)Math.Clamp(0.299f * color.R + 0.587f * color.G + 0.114f * color.B, 0.0f, 255.0f);
                        pixels[y * width + x] = gray;
                    }
                }
            });

            return (pixels, width, height);
        }

        private Avalonia.Media.Imaging.Bitmap? ConvertGrayscaleToBitmap(byte[] pixels, int width, int height)
        {
            if (Avalonia.Application.Current == null)
            {
                return null;
            }

            using var image = new Image<L8>(width, height);
            image.ProcessPixelRows(accessor =>
            {
                for (int y = 0; y < accessor.Height; y++)
                {
                    var row = accessor.GetRowSpan(y);
                    for (int x = 0; x < accessor.Width; x++)
                    {
                        row[x] = new L8(pixels[y * width + x]);
                    }
                }
            });

            using var stream = new MemoryStream();
            image.SaveAsPng(stream);
            stream.Position = 0;
            return new Avalonia.Media.Imaging.Bitmap(stream);
        }

        private void SaveImageToFolder(byte[] pixels, int width, int height, string algorithm, string outputDir, string originalName)
        {
            try
            {
                string cleanName = Path.GetFileNameWithoutExtension(originalName);
                string ext = Path.GetExtension(originalName);
                string outputFilename = $"{cleanName}_{algorithm.ToLower()}{ext}";
                string outputPath = Path.Combine(outputDir, outputFilename);

                using var image = new Image<L8>(width, height);
                image.ProcessPixelRows(accessor =>
                {
                    for (int y = 0; y < accessor.Height; y++)
                    {
                        var row = accessor.GetRowSpan(y);
                        for (int x = 0; x < accessor.Width; x++)
                        {
                            row[x] = new L8(pixels[y * width + x]);
                        }
                    }
                });

                image.Save(outputPath);
                Log($"Saved output image: {outputFilename}");
            }
            catch (Exception ex)
            {
                Log($"Failed to save {algorithm} output: {ex.Message}");
            }
        }

        private readonly object _logLock = new object();

        private void Log(string message)
        {
            string time = DateTime.Now.ToString("HH:mm:ss.fff");
            string line = $"[{time}] {message}\n";
            Avalonia.Threading.Dispatcher.UIThread.Post(() =>
            {
                lock (_logLock)
                {
                    LogContent += line;
                }
            });
        }

        partial void OnSelectedDeviceChanged(ILGPUDeviceItem? value)
        {
            if (value != null)
            {
                DeviceInfo = $"Active Device: {value.Name} ({value.Type})";
                Log($"Active processing device changed to: {value.DisplayName}");
            }
        }
    }

    public class ILGPUDeviceItem
    {
        public int Index { get; set; }
        public string Name { get; set; } = string.Empty;
        public string Type { get; set; } = string.Empty;
        public string DisplayName => $"[{Index}] {Name} ({Type})";
    }
}
