using ILGPU;
using ILGPU.Runtime;
using System;

namespace VehicleEdgeDetection.Engines
{
    public class ILGPUEngine : IDisposable
    {
        public Context Context { get; }
        public Accelerator Accelerator { get; }
        public string DeviceName { get; } = string.Empty;
        public bool IsHardwareGPU { get; }

        public ILGPUEngine()
        {
            // Configure ILGPU context with standard defaults
            Context = Context.CreateDefault();

            Accelerator? selectedAccelerator = null;

            // Attempt to find OpenCL GPU Device
            foreach (var device in Context.Devices)
            {
                if (device.AcceleratorType == AcceleratorType.OpenCL)
                {
                    try
                    {
                        selectedAccelerator = device.CreateAccelerator(Context);
                        DeviceName = $"GPU (OpenCL: {device.Name})";
                        IsHardwareGPU = true;
                        break;
                    }
                    catch
                    {
                        // Ignore and try next device if OpenCL creation fails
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

        public void Dispose()
        {
            Accelerator.Dispose();
            Context.Dispose();
        }
    }
}
