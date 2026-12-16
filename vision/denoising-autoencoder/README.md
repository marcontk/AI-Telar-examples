# Cleaning noise out of images with a convolutional autoencoder

An autoencoder is trained to give back what it was given. Make the input dirty and keep the clean image as the
target, and it has to learn something more useful: what the signal looks like, so it can tell it apart from the
noise.

There are no labels here. The network never learns what a digit *is*; it only ever sees pairs of
(noisy image, clean image), and the digits in the test set are ones it has never seen.

The model is small and symmetric: two `Conv2D` layers with stride 2 compress 28x28 down to 7x7, and two
`Conv2DTranspose` layers bring it back up. The last layer is a `sigmoid`, so the output is in [0, 1] like the
image, and the loss is binary cross-entropy against the clean image. This is the same shape of problem as
cleaning up real measurements â the digits just make the result easy to judge by eye.

### 0. Setup

```perl
use strict;
use warnings;
use lib '../blib/lib', '../blib/arch';           # a local build of AI::Telar (not needed once it is installed)
use PDL;
use Imager;
use MIME::Base64 qw(encode_base64);
use File::Path qw(make_path);
use AI::Telar::Peras qw(:all);
use AI::Telar::Data::MNIST qw(load_data);

# variables shared between cells (named subs do not see the 'my' variables of other cells in IPerl)
use vars qw($DIR $SEED $SIGMA $NTRAIN $EPOCHS $BATCH $XTR $XTE $NTR $NTE $AE $HIST $REC);

$DIR    = '../data/mnist';
$SEED   = 7;
$SIGMA  = 0.4;      # standard deviation of the noise added to the pixels (the images are in [0, 1])
$NTRAIN = 20_000;   # training images; the full 60,000 work too and take three times as long
$EPOCHS = 5;
$BATCH  = 64;
set_random_seed($SEED);   # the only seed: the noise, the initial weights and the batch order
printf "backend: %s\n", AI::Telar::Backend::name();
undef;
```

```
backend: metal
```

## 1. The data

MNIST is downloaded the first time (11 MB). The pixels arrive in [0, 1]; the noisy copy is the image plus
Gaussian noise of standard deviation 0.4, clipped back into [0, 1]. The clean image stays as the target.

```perl
my $url = 'https://storage.googleapis.com/cvdf-datasets/mnist';
make_path($DIR);
for my $f (qw(train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1)) {
    my $name = "$f-ubyte.gz";
    next if -e "$DIR/$name" || -e "$DIR/$f-ubyte";
    print "downloading $name\n";
    system('curl', '-fSL', '-o', "$DIR/$name.part", "$url/$name") == 0 or die "could not download $name\n";
    rename "$DIR/$name.part", "$DIR/$name" or die "$DIR/$name: $!\n";
}
($XTR, undef, $XTE) = load_data($DIR);                      # (N, 1, 28, 28) in [0, 1]
$XTR = $XTR->slice('0:' . ($NTRAIN - 1))->sever;
sub noisy { ($_[0] + $SIGMA * grandom($_[0]->dims))->clip(0, 1)->float->sever }
($NTR, $NTE) = (noisy($XTR), noisy($XTE));
printf "train %s, test %s\n", join('x', $XTR->dims), join('x', $XTE->dims);
undef;
```

```
train 20000x1x28x28, test 10000x1x28x28
```

One PNG per figure, built with Imager: one row per tensor, the first `$n` digits of each, enlarged `$zoom`
times and separated by grey lines. A single image keeps the rows lined up both here and anywhere else the
notebook is read.

```perl
sub figure {                     # (n, zoom, $t1, $t2, ...) -> base64 PNG, one row of digits per tensor
    my ($n, $zoom, @t) = @_;
    my ($s, $g) = (28 * $zoom, 3);
    my $canvas = Imager->new(xsize => $n * ($s + $g) - $g, ysize => @t * ($s + $g) - $g, channels => 1);
    $canvas->box(filled => 1, color => '#808080');
    for my $r (0 .. $#t) {
        for my $c (0 .. $n - 1) {
            my $m  = $t[$r]->slice("($c),(0)");                        # (28, 28) in [0, 1]
            my $im = Imager->new(xsize => 28, ysize => 28, channels => 1);
            $im->setsamples(y => $_, type => '8bit', channels => [0],
                            data => pack 'C*', ($m->slice("($_),:") * 255)->clip(0, 255)->byte->list) for 0 .. 27;
            $canvas->paste(left => $c * ($s + $g), top => $r * ($s + $g),
                           img => $im->scale(xpixels => $s, ypixels => $s, type => 'nonprop', qtype => 'preview'));
        }
    }
    $canvas->write(data => \my $buf, type => 'png') or die $canvas->errstr;
    return encode_base64($buf, '');
}
IPerl->html(sprintf "<img src='data:image/png;base64,%s'>", figure(6, 3, $NTE, $XTE));
```

![output](images/denoising_autoencoder_mnist-01.png)

## 2. The model

Stride 2 halves the image at each step down (28 -> 14 -> 7) and `Conv2DTranspose` doubles it on the way back up.
The 7x7x64 in the middle is the bottleneck: everything the network keeps about the digit has to fit through it,
and noise does not fit.

The output layer is a `sigmoid` with binary cross-entropy rather than MSE: with MSE and a sigmoid the model can
settle into predicting a black image, since most pixels are 0.

```perl
my $inp = Input(shape => [ 28, 28, 1 ]);
my $x = Conv2D(32, 3, strides => 2, padding => 'same', activation => 'relu')->($inp);          # 14x14x32
$x    = Conv2D(64, 3, strides => 2, padding => 'same', activation => 'relu')->($x);            # 7x7x64
$x    = Conv2DTranspose(32, 3, strides => 2, padding => 'same', activation => 'relu')->($x);   # 14x14x32
$x    = Conv2DTranspose(16, 3, strides => 2, padding => 'same', activation => 'relu')->($x);   # 28x28x16
my $out = Conv2D(1, 3, padding => 'same', activation => 'sigmoid')->($x);                      # 28x28x1
$AE = Model(inputs => $inp, outputs => $out, name => 'ae_mnist');
$AE->summary;
undef;
```

```
Model: "ae_mnist"
____________________________________________________________________________________
Layer (type)                          Output Shape           Param #   Connected to
====================================================================================
input_layer (InputLayer)              (None, 28, 28, 1)            0   
conv2d (Conv2D)                       (None, 14, 14, 32)         320   input_layer
conv2d_1 (Conv2D)                     (None, 7, 7, 64)         18496   conv2d
conv2d_transpose (Conv2DTranspose)    (None, 14, 14, 32)       18464   conv2d_1
conv2d_transpose_1 (Conv2DTranspose)  (None, 28, 28, 16)        4624   conv2d_transpose
conv2d_2 (Conv2D)                     (None, 28, 28, 1)          145   conv2d_transpose_1
====================================================================================
Total params: 42049
____________________________________________________________________________________
```

## 3. Training

The input is the noisy image and the target is the clean one. Validation uses 2,000 test images, which are not
part of the training set.

```perl
$AE->compile(optimizer => Adam(learning_rate => 2e-3), loss => 'binary_crossentropy', metrics => ['mse']);
$HIST = $AE->fit($NTR, $XTR, batch_size => $BATCH, epochs => $EPOCHS,
                 validation_data => [ $NTE->slice('0:1999'), $XTE->slice('0:1999') ]);
undef;
```

```
Epoch   0: loss=0.170907, mse=0.035636, val_loss=0.095932, val_mse=0.011141  (2.7 s)
Epoch   1: loss=0.094108, mse=0.010144, val_loss=0.091784, val_mse=0.009800  (2.3 s)
Epoch   2: loss=0.091762, mse=0.009421, val_loss=0.090206, val_mse=0.009296  (2.5 s)
Epoch   3: loss=0.090355, mse=0.009014, val_loss=0.089015, val_mse=0.008977  (2.6 s)
Epoch   4: loss=0.089324, mse=0.008721, val_loss=0.088355, val_mse=0.008848  (2.4 s)
```

## 4. How much noise came out

PSNR in decibels, over 1,000 test images: first the noisy images against the clean ones, then the
reconstructions against the same clean ones. Higher is better, and each 6 dB is roughly half the error.

```perl
my $n   = 1000;
$REC    = $AE->predict($NTE->slice('0:' . ($n - 1)), batch_size => 100);
my $ref = $XTE->slice('0:' . ($n - 1));
sub psnr { my $mse = avg(($_[0] - $_[1])**2); 10 * log(1 / $mse) / log(10) }
printf "noisy images:    %5.2f dB\n", psnr($NTE->slice('0:' . ($n - 1)), $ref);
printf "reconstructions: %5.2f dB\n", psnr($REC, $ref);
undef;
```

```
noisy images:    11.00 dB
reconstructions: 20.61 dB
```

The middle row is the network's output, and it only ever saw the top row. Bottom row: the original.

```perl
IPerl->html(sprintf "<img src='data:image/png;base64,%s'>", figure(6, 3, $NTE, $REC, $XTE));
```

![output](images/denoising_autoencoder_mnist-02.png)

## 6. Noise it was not trained on

The network only ever saw noise of standard deviation 0.4. These are the same test digits with half and with
twice that much, passed through the same trained model. Top row: the input. Bottom row: the output.

```perl
my $html = '';
for my $s (0.2, 0.8) {
    my $noisy = ($XTE->slice('0:5') + $s * grandom(6, 1, 28, 28))->clip(0, 1)->float->sever;
    $html .= sprintf "<div style='font-size:12px; margin:8px 0 3px'><b>sigma = %s</b> (trained on %s)</div>"
           . "<img src='data:image/png;base64,%s'>", $s, $SIGMA, figure(6, 3, $noisy, $AE->predict($noisy, batch_size => 6));
}
IPerl->html($html);
```

![output](images/denoising_autoencoder_mnist-03.png) ![output](images/denoising_autoencoder_mnist-04.png)

## What this example shows

A convolutional autoencoder written in Peras, trained from scratch in Perl, removes most of the noise from
images it has never seen, without a single label. The pieces are the ordinary ones â `Conv2D` with stride,
`Conv2DTranspose`, a sigmoid output and binary cross-entropy â and they are the same pieces used to clean real
data, where there is no clean target to look at and the only way to judge the result is a figure like the one
above.

