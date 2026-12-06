# ProTree
This is an official implementation of the "Recovering trees outside forests omitted from coarse-resolution land-cover products using contextual prototype-guided weak supervision".


## Requirement 
``````
PyTorch
Numpy
OpenCV-Python
tqdm
``````

## Data Format
``````
inputs
└── <train>
    ├── metadata.json # meta information of training datasets
    ├── img  # vhr google earth images
    │ ├── G00001.tif
    │ ├── G00002.tif
    │ ├── G00003.tif
    │ └── ...
    ├── esa  # original esa labels 
    │ ├── G00001.tif
    │ ├── G00002.tif
    │ ├── G00003.tif
    │ └── ...
    ├── ref  # refined labels
    │ ├── G00001.tif
    │ ├── G00002.tif
    │ ├── G00003.tif
    │ └── ...
``````

