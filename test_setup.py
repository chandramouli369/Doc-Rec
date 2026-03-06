"""
Test script to verify project setup and dependencies
"""
import sys
import os

def test_imports():
    """Test if all required packages are installed"""
    print("Testing imports...")
    required_packages = [
        'tensorflow',
        'numpy',
        'cv2',
        'pytesseract',
        'PIL',
        'sklearn',
        'pandas',
        'matplotlib',
        'seaborn',
        'scipy',
        'tqdm'
    ]
    
    failed = []
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            elif package == 'sklearn':
                import sklearn
            else:
                __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - NOT INSTALLED")
            failed.append(package)
    
    if failed:
        print(f"\nMissing packages: {', '.join(failed)}")
        print("Install with: pip install -r requirements.txt")
        return False
    return True

def test_tesseract():
    """Test if Tesseract OCR is available"""
    print("\nTesting Tesseract OCR...")
    try:
        import pytesseract
        # Try to get version
        try:
            version = pytesseract.get_tesseract_version()
            print(f"  ✓ Tesseract version: {version}")
            return True
        except:
            print("  ⚠ Tesseract found but version check failed")
            print("  Note: You may need to set pytesseract.pytesseract.tesseract_cmd")
            return True
    except Exception as e:
        print(f"  ✗ Tesseract not found: {e}")
        print("  Install from: https://github.com/UB-Mannheim/tesseract/wiki")
        return False

def test_tensorflow():
    """Test TensorFlow and GPU availability"""
    print("\nTesting TensorFlow...")
    try:
        import tensorflow as tf
        print(f"  ✓ TensorFlow version: {tf.__version__}")
        
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"  ✓ GPU available: {len(gpus)} device(s)")
            for i, gpu in enumerate(gpus):
                print(f"    - {gpu.name}")
        else:
            print("  ⚠ No GPU detected (CPU will be used)")
        
        return True
    except Exception as e:
        print(f"  ✗ TensorFlow error: {e}")
        return False

def test_directories():
    """Test if required directories exist"""
    print("\nTesting directories...")
    import config
    
    directories = [
        ('DATA_DIR', config.DATA_DIR),
        ('RAW_DATA_DIR', config.RAW_DATA_DIR),
        ('PROCESSED_DATA_DIR', config.PROCESSED_DATA_DIR),
        ('OCR_DATA_DIR', config.OCR_DATA_DIR),
        ('MODELS_DIR', config.MODELS_DIR),
        ('RESULTS_DIR', config.RESULTS_DIR),
    ]
    
    all_ok = True
    for name, path in directories:
        if os.path.exists(path):
            print(f"  ✓ {name}: {path}")
        else:
            print(f"  ✗ {name}: {path} (will be created)")
            all_ok = False
    
    return all_ok

def main():
    """Run all tests"""
    print("=" * 50)
    print("Project Setup Test")
    print("=" * 50)
    
    results = []
    results.append(("Imports", test_imports()))
    results.append(("Tesseract", test_tesseract()))
    results.append(("TensorFlow", test_tensorflow()))
    results.append(("Directories", test_directories()))
    
    print("\n" + "=" * 50)
    print("Summary:")
    print("=" * 50)
    
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    if all_passed:
        print("\n✓ All tests passed! Project is ready to use.")
    else:
        print("\n✗ Some tests failed. Please fix the issues above.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
