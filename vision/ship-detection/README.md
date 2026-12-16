# Ship detection in satellite images (ShipsNet) with transfer learning: a pretrained ResNet-18 (ONNX)

Instead of training a CNN from scratch, this notebook takes a **ResNet-18 pretrained on ImageNet**
(`resnet18-v1-7.onnx`, from the [ONNX Model Zoo](https://github.com/onnx/models)) and adapts it to tell apart
80x80 satellite image chips **with** and **without** a ship ([ShipsNet](https://www.kaggle.com/datasets/rhammell/ships-in-satellite-imagery)).

1. `AI::Telar::Import::ONNX::load_model(..., num_classes => 2)` replaces the final layer (1000 ImageNet classes)
   with a new 2-class one and **freezes the rest** of the network.
2. Only that layer is trained (the backward pass is pruned: only what the head needs is computed).
3. Optional (`$FINE = 1`): afterwards everything is unfrozen and the whole network is fine-tuned with a low learning
   rate.

Train, validation and test are **split by scene**: chips from the same satellite scene never end up in two different
sets, so the test measures generalization to unseen scenes. Images are normalized as in ImageNet
(`imagenet_normalize`), and the metrics are computed with
[PDL::ML::Metrics](https://metacpan.org/pod/PDL::ML::Metrics). For reference, a CNN trained from scratch on the same split reached **98.35%** test accuracy.

The results are reproducible: with `$SEED = 42` every run gives the same numbers, and the split
(`$SPLIT_SEED`) is fixed, so changing `$SEED` only changes how training starts, not the test set. The seed was not tuned;
with other seeds the test accuracy varies somewhat.

### 0. Setup

```perl
use strict;
use warnings;
use lib '../blib/lib', '../blib/arch';           # a local build of AI::Telar (not needed once it is installed)
use PDL;
use AI::Telar;
use AI::Telar::Data qw(imagenet_normalize);
use AI::Telar::Data::ImageFolder qw(load_image_folder split_dataset);
use AI::Telar::Import::ONNX;
use PDL::ML::Metrics qw(accuracy precision_recall_f1 confusion_matrix roc_auc);
use Time::HiRes qw(time);

# variables shared between cells (named subs do not see the 'my' variables of other cells in IPerl)
use vars qw($SEED $SPLIT_SEED $ROOT $ONNX $BY_SCENE $IMAGE_SIZE $BATCH $FINE $X $Y $CLASSES $PATHS %D $XB $YB $NET $HIST $HIST2 $VAL_REP $TEST_REP);

$SPLIT_SEED = 42;    # which images go to train / val / test: fixed, so every run uses the same test set
$SEED       = 42;    # how training starts (initial weights, batch order); not tuned: other seeds vary somewhat
$ROOT       = '../data/shipsnet';                            # ShipsNet: one folder per class (0, 1) with the PNG chips
$ONNX       = '../data/onnx_model_zoo/resnet18-v1-7.onnx';   # ONNX Model Zoo
$IMAGE_SIZE = 112;   # the chips are 80x80; 224 is the ImageNet scale (4x the compute and ~2.4 GB of memory)
$BY_SCENE   = 1;     # 1: split by scene; 0: random stratified split
$BATCH      = 32;
$FINE       = 1;     # 1: after training the head, fine-tune the whole network
AI::Telar::set_random_seed($SEED);   # everything random in training (head and fine-tuning)
printf "backend: %s\n", AI::Telar::Backend::name();
```

```
backend: metal
```

```
1
```

## 1. Load the dataset (resized to $IMAGE_SIZE) and split it by scene

```perl
my $t0 = time;
($X, $Y, $CLASSES, $PATHS) = load_image_folder($ROOT, image_size => [$IMAGE_SIZE, $IMAGE_SIZE]);   # RGB in [0,1]
printf "%d images, X dims (%s), loaded in %.1f s\n", scalar @$PATHS, join(', ', $X->dims), time - $t0;

my @scene = map { (split /__/, (split m{/}, $_)[-1])[1] } @$PATHS;   # file name: class__scene__lon_lat.png
%D = split_dataset($X, $Y, train => 0.7, val => 0.15, test => 0.15, seed => $SPLIT_SEED,
                   ($BY_SCENE ? (groups => \@scene) : (stratify => 1)));
for my $part (qw(train val test)) {
    my $y = $D{$part}{y};
    printf "%-5s: %4d images  (%s)\n", $part, $y->nelem,
        join(', ', map { sprintf "%s: %d", $CLASSES->[$_], ($y == $_)->sum->sclr } 0 .. $#$CLASSES);
}
undef;
```

```
4000 images, X dims (4000, 3, 112, 112), loaded in 6.1 s
train: 2798 images  (class_0: 2111, class_1: 687)
val  :  597 images  (class_0: 435, class_1: 162)
test :  605 images  (class_0: 454, class_1: 151)
```

## 2. Balancing the training set (safe transformations only) and ImageNet normalization

To even out the classes, copies of the ship images rotated by 90Â° or mirrored are added (dihedral transformations:
they do not move the ship off center, so they create no false labels). Then everything is normalized as in ImageNet.

```perl
my ($xt, $yt) = ($D{train}{x}, $D{train}{y});
my $i1   = which($yt == 1);
my $diff = which($yt == 0)->nelem - $i1->nelem;
my $k    = int(($diff + 2) / 3);
my $src  = $xt->dice_axis(0, $i1->slice('0:' . ($k - 1)));               # (k, 3, H, W)
my $rot  = $src->xchg(2, 3)->slice(':,:,:,-1:0');                         # 90 degrees
my $mirH = $src->slice(':,:,:,-1:0');                                     # horizontal mirror
my $mirV = $src->slice(':,:,-1:0,:');                                     # vertical mirror
my $aug  = cat($rot, $mirH, $mirV)->reorder(4, 0, 1, 2, 3)->clump(2)->slice('0:' . ($diff - 1))->sever;
$XB = imagenet_normalize($xt->glue(0, $aug));
$YB = $yt->glue(0, ones(float, $diff))->sever;
$D{$_}{xn} = imagenet_normalize($D{$_}{x}) for qw(val test);
printf "balanced training set: %d images (class 0: %d, class 1: %d)\n", $YB->nelem, ($YB == 0)->sum->sclr, ($YB == 1)->sum->sclr;
undef;
```

```
balanced training set: 4222 images (class 0: 2111, class 1: 2111)
```

## 3. Pretrained ResNet-18 with a new 2-class head

```perl
my $t0 = time;
$NET = AI::Telar::Import::ONNX::load_model($ONNX, batch_size => $BATCH, num_classes => 2,
                                           image_size => [ $IMAGE_SIZE, $IMAGE_SIZE ]);   # the network is built for $IMAGE_SIZE
my $m = $NET->module;
my $count = sub { my $n = 0; for my $p (@_) { my $c = 1; $c *= $_ for @{ $m->{params}{$p}->shape }; $n += $c } $n };
printf "loaded in %.1f s\n", time - $t0;
printf "trainable parameters: %d (head: %s)\n", $count->($m->trainable_params), join(', ', $NET->head_params);
printf "frozen parameters:    %d\n", $count->($m->frozen_params);
undef;
```

```
loaded in 24.9 s
trainable parameters: 1026 (head: resnetv15_dense0_fwd_W, resnetv15_dense0_fwd_b)
frozen parameters:    11171712
```

## 4. Training the head

```perl
my $t0 = time;
$HIST = $NET->fit($XB, $YB, epochs => 20, learning_rate => 1e-3,
                  validation_data => [ $D{val}{xn}, $D{val}{y} ],
                  early_stopping  => { monitor => 'val_loss', patience => 3 });
printf "\ntraining: %d epochs in %.1f s\n", scalar @{ $HIST->{loss} }, time - $t0;
undef;
```

```
Epoch   0: loss=0.316846, accuracy=0.852099, val_loss=0.246223, val_accuracy=0.891122  (5.2 s)
Epoch   1: loss=0.148951, accuracy=0.945134, val_loss=0.190739, val_accuracy=0.921273  (5.1 s)
Epoch   2: loss=0.111114, accuracy=0.961116, val_loss=0.157490, val_accuracy=0.938023  (5.3 s)
Epoch   3: loss=0.094431, accuracy=0.971374, val_loss=0.138364, val_accuracy=0.951424  (4.7 s)
Epoch   4: loss=0.078727, accuracy=0.973998, val_loss=0.119131, val_accuracy=0.959799  (5.4 s)
Epoch   5: loss=0.070634, accuracy=0.979485, val_loss=0.124619, val_accuracy=0.953099  (5.2 s)
Epoch   6: loss=0.064476, accuracy=0.981632, val_loss=0.103204, val_accuracy=0.969849  (4.6 s)
Epoch   7: loss=0.060391, accuracy=0.982109, val_loss=0.114939, val_accuracy=0.958124  (4.8 s)
Epoch   8: loss=0.054830, accuracy=0.984494, val_loss=0.104858, val_accuracy=0.968174  (4.5 s)
Epoch   9: loss=0.052558, accuracy=0.984256, val_loss=0.106073, val_accuracy=0.963149  (4.5 s)
Early stopping at epoch 9 (best: epoch 6, val_loss=0.103204089380688)

training: 10 epochs in 51.4 s
```

## 5. (Optional) Fine-tuning the whole network

With `$FINE = 1`: everything is unfrozen and training continues with a learning rate ten times lower.

```perl
if ($FINE) {
    $NET->unfreeze;
    my $t0 = time;
    $HIST2 = $NET->fit($XB, $YB, epochs => 5, learning_rate => 1e-4,
                       validation_data => [ $D{val}{xn}, $D{val}{y} ],
                       early_stopping  => { monitor => 'val_loss', patience => 2 });
    printf "\nfine-tuning: %d epochs in %.1f s\n", scalar @{ $HIST2->{loss} }, time - $t0;
} else { print "fine-tuning disabled (\$FINE = 0)\n" }
undef;
```

```
Epoch   0: loss=0.104679, accuracy=0.972805, val_loss=0.033626, val_accuracy=0.986600  (16.3 s)
Epoch   1: loss=0.008106, accuracy=0.997376, val_loss=0.028602, val_accuracy=0.994975  (16.0 s)
Epoch   2: loss=0.017658, accuracy=0.994513, val_loss=0.026289, val_accuracy=0.988275  (16.3 s)
Epoch   3: loss=0.016641, accuracy=0.994990, val_loss=0.004212, val_accuracy=0.998325  (14.8 s)
Epoch   4: loss=0.005339, accuracy=0.998092, val_loss=0.028273, val_accuracy=0.984925  (14.8 s)

fine-tuning: 5 epochs in 79.3 s
```

## 6. Validation and test reports

```perl
# metrics with PDL::ML::Metrics (C.J. Collier, on CPAN): accuracy, per-class precision / recall / F1,
# confusion matrix and ROC AUC (with the network's output for class 1 as the score)
# score of the ship class: output 1 minus output 0 (> 0 is the usual argmax decision)
sub score { my $o = $NET->predict($_[0]); ($o->slice(':,(1)') - $o->slice(':,(0)'))->double }
sub report {
    my ($name, $x, $y, $thr) = @_;                                 # $thr: decision threshold on the score (default 0)
    my $out  = $NET->predict($x);                                  # (N, 2): one output per class
    my $pred = (($out->slice(':,(1)') - $out->slice(':,(0)')) > ($thr // 0))->long;   # (N): predicted class
    my $true = $y->long;
    my @prf  = map { [ precision_recall_f1($true, $pred, $_) ] } 0, 1;
    my $tag  = defined $thr ? sprintf(", threshold %.3f", $thr) : "";
    printf "=== %s: %d images%s ===\n", $name, $true->nelem, $tag;
    printf "Accuracy: %.2f%%   macro F1: %.4f   ROC AUC: %.4f\n", 100 * accuracy($true, $pred),
           ($prf[0][2] + $prf[1][2]) / 2, roc_auc($true, $out->slice(':,(1)')->double);
    printf "%-10s %9s %9s %9s\n", '', 'precision', 'recall', 'F1';
    printf "%-10s %9.4f %9.4f %9.4f\n", "class_$_", @{ $prf[$_] } for 0, 1;
    print "Confusion matrix (rows: true class, columns: predicted):", confusion_matrix($true, $pred, 2), "\n";
    return { pred => $pred };
}
$VAL_REP  = report('Validation', $D{val}{xn},  $D{val}{y});
$TEST_REP = report('Test',       $D{test}{xn}, $D{test}{y});
undef;   # so that IPerl does not display the report hash
```

```
=== Validation: 597 images ===
Accuracy: 98.49%   macro F1: 0.9813   ROC AUC: 1.0000
           precision    recall        F1
class_0       1.0000    0.9793    0.9895
class_1       0.9474    1.0000    0.9730
Confusion matrix (rows: true class, columns: predicted):
[
 [426   9]
 [  0 162]
]

=== Test: 605 images ===
Accuracy: 99.34%   macro F1: 0.9913   ROC AUC: 1.0000
           precision    recall        F1
class_0       1.0000    0.9912    0.9956
class_1       0.9742    1.0000    0.9869
Confusion matrix (rows: true class, columns: predicted):
[
 [450   4]
 [  0 151]
]
```

## 6b. Choosing the decision threshold on validation

All the errors above go the same way: ships classified as "no ship". The ROC AUC is almost 1, so the network ranks
ships above water almost perfectly; what fails is the fixed decision threshold (class 1 if its output beats class 0).
Here the threshold is chosen **on the validation set** (the one with the best F1 for the ship class), and then applied
once to the test set. The test set plays no part in the choice, just as with the choice of the epoch.

```perl
my $sv = score($D{val}{xn});
my $yv = $D{val}{y}->long;
my $s  = $sv->qsort;
my @cand = (0, (($s->slice('0:-2') + $s->slice('1:-1')) / 2)->list);   # midpoints between validation scores
my ($thr, $best) = (0, -1);
for my $t (@cand) {
    my (undef, undef, $f1) = precision_recall_f1($yv, ($sv > $t)->long, 1);
    ($thr, $best) = ($t, $f1) if $f1 > $best + 1e-12;
}
printf "threshold chosen on validation: %.3f (F1 of the ship class %.4f; the default is 0)\n\n", $thr, $best;
$VAL_REP  = report('Validation', $D{val}{xn},  $D{val}{y},  $thr);
$TEST_REP = report('Test',       $D{test}{xn}, $D{test}{y}, $thr);
undef;
```

```
threshold chosen on validation: 4.179 (F1 of the ship class 1.0000; the default is 0)

=== Validation: 597 images, threshold 4.179 ===
Accuracy: 100.00%   macro F1: 1.0000   ROC AUC: 1.0000
           precision    recall        F1
class_0       1.0000    1.0000    1.0000
class_1       1.0000    1.0000    1.0000
Confusion matrix (rows: true class, columns: predicted):
[
 [435   0]
 [  0 162]
]

=== Test: 605 images, threshold 4.179 ===
Accuracy: 99.67%   macro F1: 0.9956   ROC AUC: 1.0000
           precision    recall        F1
class_0       0.9956    1.0000    0.9978
class_1       1.0000    0.9868    0.9933
Confusion matrix (rows: true class, columns: predicted):
[
 [454   0]
 [  2 149]
]
```

## 7. Misclassified test images (with the threshold chosen on validation)

```perl
use MIME::Base64 qw(encode_base64);
my $true = $D{test}{y}->long;
my @err  = which($TEST_REP->{pred} != $true)->list;
print scalar(@err), " errors out of ", $true->nelem, " test images\n";
my $html = "<div style='display: flex; flex-wrap: wrap;'>\n";
for my $i (@err) {
    my $path = $PATHS->[ $D{test}{index}->at($i) ];
    open my $png_fh, '<:raw', $path or next;
    my $png = do { local $/; <$png_fh> }; close $png_fh;
    my ($base) = $path =~ m{([^/]+)$};
    $html .= sprintf "<div style='margin: 5px; text-align: center; font-size: 11px; max-width: 90px;'>"
           . "<img src='data:image/png;base64,%s' width='80' style='border: 1px solid #ccc;'><br>"
           . "<b>True:</b> %d <b>Pred:</b> %d<br><small style='word-break: break-all;'>%s</small></div>\n",
             encode_base64($png, ''), $true->at($i), $TEST_REP->{pred}->at($i), $base;
}
IPerl->html($html . "</div>\n");
```

```
2 errors out of 605 test images
```

![output](images/ship_detection_resnet18_transfer-01.png) ![output](images/ship_detection_resnet18_transfer-02.png)

## 8. Saving the weights

```perl
$NET->save_params('ship_detection_resnet18.params');
print "weights saved to ship_detection_resnet18.params (reload with load_model(..., num_classes => 2) and ->load_params)\n";
undef;
```

```
weights saved to ship_detection_resnet18.params (reload with load_model(..., num_classes => 2) and ->load_params)
```

