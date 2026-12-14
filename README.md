# Deep Learning with PyTorch from Zero: code for the book and course

One notebook per chapter, plus `torchwheel`, the small training package you build during the course.

```
repo/
  ch00/ch00.ipynb   start here: a land-cover classifier in five minutes
  ch01/ch01.ipynb   tensors
  ch02/ch02.ipynb   autograd
  ch03/ch03.ipynb   the training loop
  ch04/ch04.ipynb   data: EuroSAT, DataLoader, splits, leaks
  ch05/ch05.ipynb   classifiers: softmax, cross-entropy, MLPs
  ch06/ch06.ipynb   debugging: the checklist and the broken-runs gallery
  ch07/ch07.ipynb   optimizers: SGD, momentum, Adam, AdamW, Muon; how many seeds
  ch08/ch08.ipynb   generalization: weight decay, dropout, augmentation, early stopping
  ch09/ch09.ipynb   convolutional networks: SmallCNN, ResNet-mini, ConvNeXt-mini
  ch10/ch10.ipynb   attention and the Vision Transformer
  ch11/ch11.ipynb   transfer learning: probe, LoRA, full fine-tune
  ch12/ch12.ipynb   speed: data loading, mixed precision, torch.compile
  ch13/             final project on a new dataset (ch13.ipynb, capstone_bloodmnist/)
  extras/           extra notebooks (e.g. diffusion)
  experiments/      the measured experiments behind every ladder number (run on a Colab T4 GPU):
                    e1_7, e4_6, e4_7, e5_7, e7_8, e8_7, e9_9, e9_10, e10_6, e11_8, e11_10, e12_9
  torchwheel_dev/   the torchwheel package and its tests
```

## Run on Google Colab
1. Upload `course_files.zip` in the Files panel.
2. Run `!unzip -q course_files.zip -d /content` in a cell.
3. Open a notebook from `/content/repo/chNN/` or `/content/repo/experiments/`.
4. For the experiments, pick a GPU runtime first (Runtime → Change runtime type → T4 GPU).

Chapter 0 and 4 to 6 notebooks and the experiments download EuroSAT for you on Colab if it is missing. Files in `/content` are deleted when the runtime ends.

## Run on your own computer (CPU)
Python 3.11 to 3.15, in a virtual environment:

```
pip install torch==2.15.* torchvision==0.29.* --index-url https://download.pytorch.org/whl/cpu
pip install jupyterlab matplotlib
```

Open each notebook from inside its chapter folder.

## The EuroSAT dataset (chapter 0, chapters 4–13, experiments)
EuroSAT RGB: 27,000 satellite tiles of 64×64 pixels in 10 land-cover classes, MIT licence. Download `EuroSAT_RGB.zip` (94.7 MB) from Zenodo record 7711810 and unzip it so that the folder is `data/eurosat/EuroSAT_RGB/` next to `repo/`, or set the `EUROSAT_DIR` environment variable to its path.

## Numbers
With fixed seeds on a CPU and the same versions, your numbers match the book and the slides. On a GPU or with other versions the last digits can differ.
