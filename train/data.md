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
