namespace VehicleEdgeDetection.Models
{
    public class AlgorithmParameters
    {
        // General threshold for binarization (optional for Sobel/Prewitt/Roberts)
        public float Threshold { get; set; } = 50.0f;
        public bool ApplyThreshold { get; set; } = false;

        // Canny specific parameters
        public float CannyLowThreshold { get; set; } = 30.0f;
        public float CannyHighThreshold { get; set; } = 80.0f;
        public float GaussianSigma { get; set; } = 1.4f;

        // Resizing configurations
        public bool ResizeImage { get; set; } = false;
        public int MaxWidth { get; set; } = 800;
    }
}
