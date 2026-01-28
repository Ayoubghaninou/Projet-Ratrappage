"""
Quick verification script to check if the environment is set up correctly
"""
import sys


def check_imports():
    """Check if all required packages can be imported"""
    packages = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'timm': 'TIMM',
        'albumentations': 'Albumentations',
        'pandas': 'Pandas',
        'numpy': 'NumPy',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'sklearn': 'Scikit-learn',
        'cv2': 'OpenCV',
        'tqdm': 'TQDM',
        'tensorboard': 'TensorBoard'
    }

    print("Checking package imports...")
    print("="*60)

    failed = []
    for module, name in packages.items():
        try:
            __import__(module)
            print(f"✅ {name:20s} - OK")
        except ImportError:
            print(f"❌ {name:20s} - FAILED")
            failed.append(name)

    print("="*60)

    if failed:
        print(f"\n❌ {len(failed)} package(s) failed to import: {', '.join(failed)}")
        print("Please run: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All packages imported successfully!")

    return True


def check_versions():
    """Check versions of key packages"""
    import torch
    import torchvision
    import timm
    import numpy as np
    import pandas as pd

    print("\nPackage Versions:")
    print("="*60)
    print(f"Python:      {sys.version.split()[0]}")
    print(f"PyTorch:     {torch.__version__}")
    print(f"TorchVision: {torchvision.__version__}")
    print(f"TIMM:        {timm.__version__}")
    print(f"NumPy:       {np.__version__}")
    print(f"Pandas:      {pd.__version__}")
    print("="*60)


def check_device():
    """Check available compute devices"""
    import torch

    print("\nAvailable Compute Devices:")
    print("="*60)
    print(f"CUDA (NVIDIA GPU): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  Device: {torch.cuda.get_device_name(0)}")
        print(f"  Count: {torch.cuda.device_count()}")

    mps_available = torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False
    print(f"MPS (Apple Silicon): {mps_available}")

    print(f"CPU: Available")
    print("="*60)

    if torch.cuda.is_available():
        print("\n✅ GPU training available (CUDA)")
    elif mps_available:
        print("\n✅ GPU training available (MPS - Apple Silicon)")
    else:
        print("\n⚠️  No GPU detected. Training will use CPU (slower)")


def check_project_structure():
    """Check if project modules can be imported"""
    print("\nChecking Project Modules:")
    print("="*60)

    modules = [
        ('src.data', 'Data module'),
        ('src.models', 'Models module'),
        ('src.training', 'Training module'),
        ('src.evaluation', 'Evaluation module'),
        ('src.utils', 'Utils module')
    ]

    failed = []
    for module, name in modules:
        try:
            __import__(module)
            print(f"✅ {name:20s} - OK")
        except Exception as e:
            print(f"❌ {name:20s} - FAILED: {e}")
            failed.append(name)

    print("="*60)

    if failed:
        print(f"\n❌ {len(failed)} module(s) failed to import")
        return False
    else:
        print("\n✅ All project modules OK!")

    return True


def main():
    print("\n" + "="*60)
    print(" ENVIRONMENT VERIFICATION")
    print("="*60 + "\n")

    # Check imports
    imports_ok = check_imports()

    if not imports_ok:
        print("\n❌ Setup incomplete. Please install requirements.")
        sys.exit(1)

    # Check versions
    check_versions()

    # Check devices
    check_device()

    # Check project structure
    structure_ok = check_project_structure()

    # Final message
    print("\n" + "="*60)
    if imports_ok and structure_ok:
        print("🎉 SETUP COMPLETE! You're ready to start training!")
        print("="*60)
        print("\nNext steps:")
        print("1. Download dataset: See README.md for instructions")
        print("2. Run training: python train.py --help")
        print("3. Or use notebooks: notebooks/02_Model_Training.ipynb")
        print("="*60 + "\n")
    else:
        print("❌ SETUP INCOMPLETE - Please fix the errors above")
        print("="*60 + "\n")
        sys.exit(1)


if __name__ == '__main__':
    main()
