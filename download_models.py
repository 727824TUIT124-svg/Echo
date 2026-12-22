"""Download and verify ONNX encoders (yam.onnx and dino.onnx) for offline inference."""
from features import encoder

if __name__ == "__main__":
    print("Downloading/verifying YAMNet audio encoder (yam.onnx)...")
    encoder("audio")
    print("Downloading/verifying DINOv2 image encoder (dino.onnx)...")
    encoder("image")
    print("All ONNX encoders cached and verified by SHA-256.")
