#!/bin/bash
# Activation helper script for the virtual environment

echo "Activating virtual environment..."
source venv/bin/activate

echo ""
echo "✅ Virtual environment activated!"
echo ""
echo "Available commands:"
echo "  python train.py --help           # Show training options"
echo "  python verify_setup.py           # Verify installation"
echo "  jupyter notebook                 # Start Jupyter"
echo "  tensorboard --logdir logs/       # View training logs"
echo ""
echo "To deactivate: type 'deactivate'"
echo ""
