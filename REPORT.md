# LeafLab | Colab experiment
**Programming for AI · Aimal Khan**

## Question and method
Can a CNN identify the crop and visible condition more reliably than models using color, texture and spots? The Colab experiment used 20,624 images from [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease), without a class cap across 15 labels. Only the top-level PlantVillage folder was used. Exact duplicate bytes were excluded. The seeded stratified split assigned 14,436 images to training, 3,094 to validation and 3,094 to testing. Other views of the same leaf could still cross splits.

The CNN used four convolutional blocks, 128×128 RGB inputs, rotations, horizontal flips, brightness augmentation, dropout and Adam. Validation accuracy peaked at 93.99% in epoch 19 of 20. All multiclass models were compared on the same held-out images.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| CNN | 93.34% | 0.925 |
| NumPy neural network | 75.05% | 0.693 |
| Scikit-learn logistic regression | 56.33% | 0.482 |
| NumPy softmax regression | 54.40% | 0.442 |
| Decision tree | 59.95% | 0.517 |

The CNN led the next model by 18.29 percentage points. The separate healthy-versus-affected NumPy classifier achieved 88.78% accuracy but only 0.766 macro F1. Its two-class task is easier.

![Training and validation accuracy](artifacts/Accuracy.png)

## Uncertainty and discoloration
K-means fitted 15 centers on training embeddings. The rejection radius was the 95th percentile of validation distances. The confidence threshold of 0.55 was selected on validation data. On the test set, 2,797 of 3,094 images passed both checks. Of these, 2,660 were correct (95.10%). Rejection removed 69 errors but also withheld 228 correct predictions. Softmax scores are uncalibrated and unfamiliar objects can pass both checks.

The eight-feature linear model used gradient descent at learning rate 0.05. Its MAE was 7.15 percentage points and RMSE 10.37 points against a brown/yellow pixel proxy. The target ratio itself was excluded from the regression inputs. Lighting, background and natural leaf color can distort this estimate. It cannot establish disease severity.

## Other experiments and limits
The five optimizer trials used identical starting weights and 256 training examples, with three epochs per trial. Batch sizes and learning rates differ, as do numbers of updates. These short runs demonstrate the techniques and cannot establish the best optimizer. See artifacts/optimizers.csv and artifacts/clusters.png.

The Colab results apply only to this split. Field accuracy and actual Qwen advice quality remain unmeasured. Follow README.md to record them. Treat predictions as provisional and verify treatment with a qualified local expert.
