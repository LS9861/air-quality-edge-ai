"""CNN training package (PyTorch) for deployable edge models.

This is the "Option A" pipeline: a small 1D-CNN that can be exported to
TFLite and run on the ESP32-C3, mirroring the motor-health-edge-ai project.

Modules:
    model.py      -> AirQualityCNN1D (the network definition)
    cnn_dataset.py-> windows -> torch tensors + DataLoaders
    cnn_train.py  -> training loop, honest evaluation, checkpoint saving
"""
