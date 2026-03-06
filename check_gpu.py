import sys

print("Python:", sys.executable)
print("Python version:", sys.version.split()[0], "\n")

try:
    import tensorflow as tf
    print("TensorFlow version:", tf.__version__)
    print("Built with CUDA:", tf.test.is_built_with_cuda())
except Exception as e:
    print("TensorFlow import failed:", e)
    sys.exit(1)

print()
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    print("GPU(s) available:", len(gpus))
    for i, gpu in enumerate(gpus):
        print(f"  [{i}] {gpu.name}")
    try:
        with tf.device("/GPU:0"):
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
            b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
            tf.matmul(a, b)
        print("\nGPU compute test: passed")
    except Exception as e:
        print("\nGPU compute test: failed:", e)
else:
    print("No GPU devices found. TensorFlow will use CPU.")
    print("  Install/update NVIDIA driver and see: https://www.tensorflow.org/install/pip")
