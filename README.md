# AI-Telar-examples

Examples and verified results for **AI::Telar** (*Tensor Execution Library for Accelerated Research*), a deep
learning framework in Perl built on PDL, with Metal, CUDA and CPU backends, a Keras-style API and pure-Perl ONNX
support.

> The framework's source code will be published soon in its own repository. This one holds examples, notebooks
> and results.

## What Telar looks like

Training, Keras style (`AI::Telar::Peras`); data in and out are PDL arrays:

```perl
use PDL;
use AI::Telar::Peras qw(:all);

my $in  = Input(shape => [ 28, 28, 1 ]);
my $x   = Conv2D(32, 3, padding => 'same', activation => 'relu')->($in);
$x      = MaxPooling2D(2)->($x);
$x      = Dense(64, activation => 'relu')->(Flatten()->($x));
my $out = Dense(10, activation => 'softmax')->($x);

my $model = Model(inputs => $in, outputs => $out);
$model->compile(optimizer => Adam(learning_rate => 1e-3),
                loss => 'sparse_categorical_crossentropy', metrics => ['accuracy']);
$model->fit($x_train, $y_train, batch_size => 64, epochs => 5,
            validation_data => [ $x_val, $y_val ]);
$model->save_onnx('mnist.onnx');
```

Semantic search with a pretrained model, no Python (`all-MiniLM-L6-v2` from sentence-transformers, imported from
ONNX and run in Telar; downloaded once and cached):

```perl
use AI::Telar::Text::SentenceEncoder;

my $enc  = AI::Telar::Text::SentenceEncoder->new;
my @docs = ("A man is eating food.", "A man is riding a horse.", "A cheetah is running behind its prey.");
for my $hit ($enc->search("A fast big cat chases an animal", \@docs, top_k => 2)) {
    printf "%.3f  %s\n", $hit->[1], $docs[ $hit->[0] ];          # the cheetah first
}
```

The same Perl code runs on Apple GPUs (Metal), NVIDIA GPUs (CUDA) and the CPU.

## Verified results

Replicas of published examples, with the same network and protocol:

| Example | Published | Telar, MacBook Air M5 (Metal) | Telar, RTX 5090 (CUDA) |
|---|---|---|---|
| Keras, *Image segmentation with a U-Net-like architecture* (Oxford-IIIT Pet, 2,058,979 parameters) | best `val_loss` 0.7986 | 0.7070 (test mIoU 0.505) | 0.7092 (test mIoU 0.502) |
| Keras, *Text classification with Transformer* (IMDB, 657,758 parameters) | `val_accuracy` 0.8444 / 0.8745 (epochs 1 / 2) | 0.8738 / 0.8664 | 0.8748 / 0.8333 |
| sentence-transformers, `all-MiniLM-L6-v2` (official ONNX, exported by PyTorch) | similarities from the quickstart and semantic similarity docs | equal to 4 decimals | — |
| PyTorch Hub, *MobileNet v2* (ImageNet, exported to ONNX by PyTorch) | PyTorch: Samoyed 0.83031, Pomeranian 0.06989, ... | same logits (relative error 1e-6), same top 5 | — |

Training replicas are single runs on each side; MiniLM and MobileNet v2 are inference and match exactly. For
MobileNet v2 the reference is PyTorch running the example from its page, on the same preprocessed input.

Timings:

| | M5 (Metal) | RTX 5090 (CUDA) |
|---|---|---|
| One epoch of a ResNet18 on CIFAR-10 | ~140 s | 82.7 s |
| One epoch of the Keras U-Net (1000 images, 160×160) | — | 9.8 s |
| One epoch of the IMDB transformer (25,000 sequences of 200) | — | 3.5 s |
| LSTM(64), batch 32: training, per timestep (unrolled before fusion) | 0.058 ms (0.37) | 0.042 ms (0.25) |

## Pretrained models

Models trained with Telar and published on Hugging Face, in ONNX, usable from any ONNX runtime:

- [`marcontk/telar-resnet18-cifar10`](https://huggingface.co/marcontk/telar-resnet18-cifar10): ResNet-18 (CIFAR
  variant) trained from scratch on CIFAR-10 in Telar on Apple Metal, with no Python involved: 92.54% test accuracy
  on the 10,000 test images (evaluated once, after choosing the epoch on validation). Includes reference inputs and
  Telar's outputs to check any runtime against. Verified with onnxruntime 1.32 (CPU): it passes `onnx.checker`
  and matches Telar's probabilities on the 8 reference images within 2.3e-9, same classes.

## Highlights

- **Layers:** Conv2D, SeparableConv2D, DepthwiseConv2D, Conv2DTranspose, Conv1D, Dense, pooling, BatchNorm,
  LayerNorm, Embedding, MultiHeadAttention (with causal mask), LSTM, GRU, Bidirectional, and more; same names,
  arguments, weight layout and initialization as Keras. LSTM and GRU are fused: the whole recurrence runs in one
  backend call, with native kernels on Metal, CUDA and CPU.
- **Training:** Adam, AdamW, SGD, RMSprop, learning-rate schedules, MSE / MAE / Huber / cross-entropy losses,
  callbacks (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, ...), data augmentation for segmentation.
- **ONNX in pure Perl:** every Peras layer exports to ONNX (opset 17); import of classic CNNs (ResNet, MobileNet),
  sequence models and third-party transformers (BERT-style models exported by PyTorch), with a pure-PDL reference
  executor to verify every conversion.
- **Tested:** about 6,900 tests, each operation checked against an independent reference (pure Perl or PDL),
  gradients against finite differences; the full suite passes on Metal, CUDA and CPU.
  

## Acknowledgements

These examples are built on the work of the Perl community:

- [PDL](https://metacpan.org/pod/PDL), the Perl Data Language, maintained by the PDL Porters: every array in
  these notebooks is a PDL ndarray.
- [Data::Frame](https://metacpan.org/pod/Data::Frame) (Zakariyya Mughal, Stephan Loyd and contributors), used to
  read the Jena Climate CSV.
- [PDL::ML::Metrics](https://metacpan.org/pod/PDL::ML::Metrics) (C.J. Collier), used for the classification
  metrics.
- [IPerl](https://metacpan.org/pod/Devel::IPerl), the Jupyter kernel for Perl, and
  [Chart::Plotly](https://metacpan.org/pod/Chart::Plotly) for the interactive charts.
- [Imager](https://metacpan.org/pod/Imager), for reading and resizing images.

Datasets and models: Jena Climate (Max Planck Institute for Biogeochemistry), ShipsNet (Kaggle), Oxford-IIIT Pet
(Visual Geometry Group, University of Oxford), IMDB reviews (Maas et al., 2011), the ONNX Model Zoo, and the
pretrained models published by PyTorch and sentence-transformers.

## Author

Marcelo A. Contreras Kohl

