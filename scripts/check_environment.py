"""Print the Python and PyTorch setup. This does not start training."""
import platform
import sys
print('Python:', sys.version)
print('System:', platform.platform())
try:
    import numpy
    import PIL
    import sklearn
    import torch
except ImportError as e:
    raise SystemExit(f'Missing package: {e}. Follow the installation steps in START_HERE.txt.')
print('PyTorch:', torch.__version__)
print('NumPy:', numpy.__version__)
print('Pillow:', PIL.__version__)
print('scikit-learn:', sklearn.__version__)
print('GPU available to PyTorch:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('PyTorch CUDA version:', torch.version.cuda)
else:
    print('You can still run the short CPU exercise. Arrange GPU access before the long runs.')
