# Ship detection in satellite images (transfer learning)

ShipsNet (80x80 chips, ship / no ship), split by scene so that test scenes are never seen in training.
A ResNet-18 pretrained on ImageNet (ONNX Model Zoo) gets a new 2-class head, then the whole network is fine-tuned.
Test: 99.67% accuracy, ROC AUC 0.9990, with the decision threshold chosen on validation (98.02% with the default one).

**[View the notebook (nbviewer)](https://nbviewer.org/github/marcontk/AI-Telar-examples/blob/main/vision/ship-detection/ship_detection_resnet18_transfer.ipynb)**
