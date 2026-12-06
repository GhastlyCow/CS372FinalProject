# Transfer Learning for Satellite Land-Use Classification (EuroSAT)

CS372 Final Project

> **Research question.** Models pretrained on ImageNet have only seen everyday photos. How well do they transfer to 64 × 64 pixel satellite images of the ground? Does a vision transformer beat a convolutional network on this task, and where do both still fail?

## What it Does

This project tests how well image models pretrained on everyday ImageNet photos transfer to satellite images. It classifies 27,000 Sentinel-2 satellite images from the EuroSAT benchmark (Helber et al., 2019) into 10 land-use classes, such as Forest, Highway, River and Residential. Two pretrained architectures are fine-tuned on the same 70 / 15 / 15 stratified split and compared: a convolutional network (ResNet-18) and a vision transformer (ViT-B/16). The CNN's learning rate is tuned, and the two models are combined in an ensemble because they make different mistakes. Controlled experiments with and without data augmentation and regularization measure what each part of the training recipe contributes. Finally, error analysis (confusion matrix, misclassified images, confidence) and Grad-CAM heatmaps show where the models still fail.


## Quick Start

```bash
git clone https://github.com/GhastlyCow/CS372FinalProject.git
cd CS372FinalProject
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "from torchvision.datasets import EuroSAT; EuroSAT(root='data', download=True)"
mv data/eurosat/2750 data/2750 && rm -rf data/eurosat
jupyter notebook Final.ipynb      # then Kernel → Restart & Run All
```

The first run trains every model. Each trained model is saved in `results/`, so later runs load it instead of training again. See [SETUP.md](SETUP.md) for detailed instructions.

## Video Links

- **Demo video:** https://youtu.be/LF7-uuqvG0c
- **Technical walkthrough:** https://youtu.be/Z04CKZcpHNI

## Approach and Design Choices

- **Fine-tuning pretrained models** instead of training from scratch, because 27,000 images is small for a deep network (same approach as Homework 4).
- **ResNet-18 vs ViT-B/16** on the same split, augmentation, optimizer and training loop, so the comparison isolates the architecture.
- **Learning-rate sweep on ResNet only**, because one ViT run takes about 93 minutes. The ViT uses a smaller learning rate (5e-5) and batch size 32, since batch size 64 ran out of memory on my 16 GB laptop GPU.
- **Macro-F1 to choose the learning rate**, since class sizes range from 2,000 to 3,000 images.

## Evaluation


**Model comparison (test set)**

| Model | Accuracy | Macro-F1 | Balanced accuracy | Epochs | Training time |
|---|---|---|---|---|---|
| Majority-class baseline | 11.11% | 2.00% | 10.00% | – | – |
| ResNet-18 (lr = 1e-4) | 97.16% | 97.14% | 97.19% | 5 (early stop) | 29 min |
| ViT-B/16 (lr = 5e-5) | 98.10% | 98.03% | 97.89% | 3 | 93 min |
| **Ensemble (ResNet-18 + ViT-B/16)** | **98.25%** | **98.19%** | **98.14%** | – | – |
| *Helber et al. (2019), ResNet-50, 80 / 20 split* | *98.57%* | – | – | – | – |

**Learning-rate tuning for ResNet-18**

| Learning rate | Val accuracy | Val macro-F1 |
|---|---|---|
| **1e-4** | **97.56%** | **97.51%** |
| 3e-4 | 97.11% | 97.02% |
| 1e-3 | 95.68% | 95.57% |

**Impact experiments**

| Setting | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---|---|
| Full setup (augmentation + regularization) | 97.16% | 97.14% | 97.19% |
| Without augmentation | 97.88% | 97.84% | 97.80% |
| Without regularization (no dropout, no weight decay, no early stopping) | 97.58% | 97.53% | 97.58% |

**Ensemble impact.** ResNet-18 and the ViT disagree on 130 of the 4,050 test images. On those images ResNet is right 44 times, the ViT 82 times, and the ensemble 88 times, which is more than either model alone.

**Findings**

- **Transfer works** Both models reached above 97% accuracy after fine tuning, which is considerably higher than my 11% baseline. The ensemble comes within 0.3 points of the papers results (98.25% vs 98.57%) while using a much smaller training split and CNN. 
- **The transformer is better** The ViT beats ResNet-18 by 0.9 points of macro-F1, but took about 3× longer to train with fewer epochs.
- **Augmentation and regularization did not help** Without it, ResNet-18 reached a higher test score (97.88% vs 97.16%) and a higher validation peak (98.05% vs 97.56%). Without regularization it also scored slightly higher (97.58% vs 97.16%). I think this is because augmentation images take much longer for the model to learn on, and my model hit the max epochs much before the learning would have plateaued. I also think this could have been due to the fact that the EuroSAT images look pretty consistent with the same view angle and resolution, which means lesser variety overall.
- **Model Shortcomings.** The ensemble gets 71 of 4,050 test images wrong. Mostly between visually similar green classes.
- **Model is Confident** Correct predictions are pretty much all over 95% confidence, where incorrect images are much lower. This further proves the model isn't really "guessing".
- **Grad-CAM.** For correct predictions, ResNet-18 focuses on the defining object: the storage tanks and buildings in Industrial, the houses in Residential, the water channel in River and the road junction in Highway. The heatmap also points to why some mistakes happened. One heatmap, for example, showed the model focusing on the road at the edge of an image instead of the houses in the center, which is liekly why it predicted it to be a highway instead of a residential area.


## Individual Contributions

This is a solo project. 

## References

- Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 12(7), 2217–2226.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence*, 1, 206–215.
