
## Dataset

- **EuroSAT (RGB version).** Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification.* IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 12(7), 2217–2226. Original repository: [github.com/phelber/EuroSAT](https://github.com/phelber/EuroSAT).
  - 27,000 Sentinel-2 satellite image patches (64 × 64 pixels, RGB) in 10 land-use classes. Sentinel-2 imagery is provided by the European Space Agency's Copernicus programme.
  - Downloaded as `EuroSAT.zip` from the TorchGeo mirror on Hugging Face (the same file `torchvision.datasets.EuroSAT` downloads). 

## Pretrained models

Both models are loaded with their ImageNet weights through `torchvision.models` (`weights="DEFAULT"`) and fine-tuned on EuroSAT:

- **ResNet-18.** He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep residual learning for image recognition.* CVPR.
- **ViT-B/16.** Dosovitskiy, A., et al. (2021). *An image is worth 16x16 words: Transformers for image recognition at scale.* ICLR.

## Research this project builds on

- **Helber et al. (2019)**, above: the benchmark and the reference result (98.57% accuracy with a fine-tuned ResNet-50 on an 80/20 split of the RGB images) that this project compares against.
- **Selvaraju, R. R., et al. (2017).** *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV. The method implemented in `grad_cam` (Section 5).
- **Rudin, C. (2019).** *Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead.* Nature Machine Intelligence. Cited for the limits of saliency maps.

## Course materials

- **Homework 4, Part 2 (Transfer):** the approach of loading a pretrained `resnet18`, replacing `model.fc`, and fine-tuning all layers; the training loop with early stopping that `train_model` is built from; and the `plot_training_curves` helper (adapted to take a title and to plot against epoch numbers).
- **Homework 4, Part 3 (Interpretability):** introduced Grad-CAM and the Rudin (2019) reading.
- **Homework 2, Part 1 (Cancer):** the baseline-then-score pattern (`y_pred_baseline`, `accuracy_score`) used for the majority-class baseline.
- **Homework 5 (Transformers):** background for the self-attention mechanism inside ViT-B/16.

## Software libraries

| Library | Version | Used for |
|---|---|---|
| PyTorch | 2.15.0 | Training, Apple MPS GPU acceleration |
| torchvision | 0.29.2 | `ImageFolder`, image transforms and augmentation, pretrained ResNet-18 and ViT-B/16 |
| scikit-learn | 1.9.1 | Stratified split, metrics, confusion matrix, per-class precision / recall |
| NumPy | 2.5.4 | Array computation |
| pandas | 3.0.5 | Result tables |
| Matplotlib | 3.11.2 | Plots |
| Pillow | 11.3.0 | Image loading (used by torchvision) |

## AI development tools

**Tool:** Claude Code (Anthropic), used as a coding assistant inside VS Code.

### Choosing the project

I originally prompted Claude Code with my interests and what I wanted to explore more (ViT, image recognition) and it came up with this idea.

### What the AI did

- **Data download:** downloaded the EuroSAT RGB archive (27,000 images in 10 class folders) into `data/2750/`, deleted the zip afterwards, and added `data/` and `results/` to `.gitignore`.
- Helped write some of Attribution.md, README.md, and SETUP.md (especially with regards to formatting + the references section in the README). All final revisions were done by me
- **Provided Code Assistance: (generated and assisted code is commented in notebook)**
  - Assisted in some of the model and notebook setup to get the Dataset and models loaded properly
  - Assisted with questions I had about the cells and gave me feedback based off of my previous homeworks.
      - Suggested and added the feature for it to save my training data to my computer so I would not need to retrain if my kernel was reset
      - Assisted with small parts of the Ensemble and Augmentation code
      - Provided clues to where I could find similar code that works in my previous homeworks to apply to this project
      - Helped me clean up print statements to make them look nicer
      - Throughout the project, helped me as an organizational tool for splitting up notebook cells and such
     


