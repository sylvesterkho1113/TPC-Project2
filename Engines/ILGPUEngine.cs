using ILGPU;
using ILGPU.Runtime;
using ILGPU.Algorithms;
using System;

namespace VehicleEdgeDetection.Engines
{
    public class ILGPUEngine : IDisposable
    {
        public Context Context { get; }
        public Accelerator Accelerator { get; }
        public string DeviceName { get; } = string.Empty;
        public bool IsHardwareGPU { get; }

        public ILGPUEngine(int? deviceIndex = null)
        {
            // Configure ILGPU context with standard defaults and enable algorithms
            Context = Context.Create(builder => builder.Default().EnableAlgorithms());

            Accelerator? selectedAccelerator = null;

            // If a specific device index was requested, try to use it first
            if (deviceIndex.HasValue && deviceIndex.Value >= 0 && deviceIndex.Value < Context.Devices.Length)
            {
                var device = Context.Devices[deviceIndex.Value];
                try
                {
                    var acc = device.CreateAccelerator(Context);
                    try
                    {
                        // Verify that the compiler works by compiling a dummy kernel.
                        var testKernel = acc.LoadAutoGroupedStreamKernel<
                            Index1D,
                            ArrayView1D<byte, Stride1D.Dense>,
                            ArrayView1D<byte, Stride1D.Dense>,
                            int, int, float, bool>(TestDummyKernel);
                        selectedAccelerator = acc;
                        DeviceName = $"{device.Name} ({device.AcceleratorType})";
                        IsHardwareGPU = device.AcceleratorType == AcceleratorType.Cuda || device.AcceleratorType == AcceleratorType.OpenCL;
                    }
                    catch
                    {
                        acc.Dispose();
                        throw;
                    }
                }
                catch
                {
                    // Fall back to default selection if requested device fails compilation check
                }
            }

            // Fallback: 1. Attempt to find CUDA GPU Device
            if (selectedAccelerator == null)
            {
                foreach (var device in Context.Devices)
                {
                    if (device.AcceleratorType == AcceleratorType.Cuda)
                    {
                        try
                        {
                            var acc = device.CreateAccelerator(Context);
                            try
                            {
                                var testKernel = acc.LoadAutoGroupedStreamKernel<
                                    Index1D,
                                    ArrayView1D<byte, Stride1D.Dense>,
                                    ArrayView1D<byte, Stride1D.Dense>,
                                    int, int, float, bool>(TestDummyKernel);
                                selectedAccelerator = acc;
                                DeviceName = $"GPU (CUDA: {device.Name})";
                                IsHardwareGPU = true;
                                break;
                            }
                            catch
                            {
                                acc.Dispose();
                                throw;
                            }
                        }
                        catch
                        {
                            // Ignore and try next device if CUDA creation or compilation fails
                        }
                    }
                }
            }

            // Fallback: 2. Attempt to find OpenCL GPU Device
            if (selectedAccelerator == null)
            {
                foreach (var device in Context.Devices)
                {
                    if (device.AcceleratorType == AcceleratorType.OpenCL)
                    {
                        try
                        {
                            var acc = device.CreateAccelerator(Context);
                            try
                            {
                                var testKernel = acc.LoadAutoGroupedStreamKernel<
                                    Index1D,
                                    ArrayView1D<byte, Stride1D.Dense>,
                                    ArrayView1D<byte, Stride1D.Dense>,
                                    int, int, float, bool>(TestDummyKernel);
                                selectedAccelerator = acc;
                                DeviceName = $"GPU (OpenCL: {device.Name})";
                                IsHardwareGPU = true;
                                break;
                            }
                            catch
                            {
                                acc.Dispose();
                                throw;
                            }
                        }
                        catch
                        {
                            // Ignore and try next device if OpenCL creation or compilation fails
                        }
                    }
                }
            }

            // Fallback to CPU Device from the Devices list
            if (selectedAccelerator == null)
            {
                foreach (var device in Context.Devices)
                {
                    if (device.AcceleratorType == AcceleratorType.CPU)
                    {
                        selectedAccelerator = device.CreateAccelerator(Context);
                        DeviceName = $"CPU Emulation (ILGPU CPU: {device.Name})";
                        IsHardwareGPU = false;
                        break;
                    }
                }
            }

            // If still null, create default accelerator (first device in list)
            if (selectedAccelerator == null && Context.Devices.Length > 0)
            {
                var preferredDevice = Context.Devices[0];
                selectedAccelerator = preferredDevice.CreateAccelerator(Context);
                DeviceName = $"ILGPU Default (CPU: {preferredDevice.Name})";
                IsHardwareGPU = false;
            }

            if (selectedAccelerator == null)
            {
                throw new InvalidOperationException("No suitable execution device was found for ILGPU.");
            }

            Accelerator = selectedAccelerator;
        }

        private static void TestDummyKernel(
            Index1D index,
            ArrayView1D<byte, Stride1D.Dense> input,
            ArrayView1D<byte, Stride1D.Dense> output,
            int width, int height,
            float threshold,
            bool applyThreshold)
        {
            int idx = (int)index;
            if (idx >= 0 && idx < width * height)
            {
                float gx = -input[idx] + input[idx];
                float gy = -input[idx] - input[idx];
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

        public void Dispose()
        {
            Accelerator.Dispose();
            Context.Dispose();
        }
    }
}
