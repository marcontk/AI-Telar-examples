*This page is the notebook [weather_forecasting_lstm.ipynb](weather_forecasting_lstm.ipynb), rendered as Markdown so that GitHub shows the Perl code correctly. Download it to run it yourself, or [open it in nbviewer](https://nbviewer.org/github/marcontk/AI-Telar-examples/blob/main/timeseries/weather-forecasting/weather_forecasting_lstm.ipynb).* The charts are static copies of the interactive ones in the notebook.

# Weather forecasting with an LSTM in AI::Telar::Peras

The official Keras example *Timeseries forecasting for weather prediction*
([keras.io](https://keras.io/examples/timeseries/timeseries_weather_forecasting/)) reproduced in Perl with
[AI::Telar](https://github.com/marcontk/AI-Telar-examples), using the same protocol so that the results can be
compared with its published training log.

- **Data:** the Jena Climate dataset (2009-2016) from the Max Planck Institute for Biogeochemistry: 14 variables
  recorded every 10 minutes (pressure, temperature, humidity, wind...). Seven of them are used. The CSV is read with
  [Data::Frame](https://metacpan.org/pod/Data::Frame), which returns every column as a PDL.
- **Task:** from the last 120 hours of measurements (one per hour), predict the temperature a few hours later.
- **Model:** an LSTM with 32 units and a dense layer: 5,153 parameters, as in Keras.
- **Keras protocol:** the first 71.5% of the series is used for training and the rest for validation; there is no
  separate test set, and validation selects the epoch.

Keras publishes `val_loss` 0.1267 at epoch 10 for its run. Telar, with three seeds, reaches 0.1250, 0.1336 and 0.1377.

### 0. Setup

```perl
use strict;
use warnings;
use lib '../blib/lib', '../blib/arch';           # a local build of AI::Telar (not needed once it is installed)
use PDL;
use Data::Frame;
use File::Path qw(make_path);
use Time::HiRes qw(time);
use AI::Telar::Peras qw(:all);
use AI::Telar::Data::WindowIter;

# variables shared between cells
use vars qw($DIR $EPOCHS $SEED $PATIENCE $STEP $PAST $FUTURE $L $BS $LR @SEL @KERAS
            $DF $X $Z $MEAN $STD $TRAIN_SPLIT $OFF $TRAIN $VAL $MODEL $HIST);

$DIR      = '../data/jena';
$EPOCHS   = 10;
$SEED     = 3;          # seed for the initial weights
$PATIENCE = 0;          # 5 = EarlyStopping as in Keras; 0 = all 10 epochs
($STEP, $PAST, $FUTURE, $BS, $LR) = (6, 720, 72, 256, 1e-3);
$L = int($PAST / $STEP);                         # 120 steps per window (one per hour)
@SEL = ('p (mbar)', 'T (degC)', 'VPmax (mbar)', 'VPdef (mbar)', 'sh (g/kg)', 'rho (g/m**3)', 'wv (m/s)');
@KERAS = ([ 0.3007, 0.1504 ], [ 0.1396, 0.1423 ], [ 0.1242, 0.1513 ], [ 0.1182, 0.1503 ], [ 0.1160, 0.1500 ],
          [ 0.1130, 0.1469 ], [ 0.1106, 0.1392 ], [ 0.1097, 0.1326 ], [ 0.1075, 0.1306 ], [ 0.1065, 0.1267 ]);   # published loss, val_loss
set_random_seed($SEED);   # the only seed: weights and everything random in Telar
printf "backend: %s\n", AI::Telar::Backend::name();
undef;
```

```
backend: metal
```

## 1. The data

The CSV (about 13 MB zipped) is downloaded the first time. `Data::Frame->from_csv` reads its 420,551 rows; each
numeric column comes back as a PDL, and the date column as a `PDL::SV` of strings. The seven variables are the ones
chosen in the Keras example:

| Variable | What it measures |
|---|---|
| p (mbar) | pressure |
| T (degC) | temperature (the target) |
| VPmax (mbar) | saturation vapor pressure |
| VPdef (mbar) | vapor pressure deficit |
| sh (g/kg) | specific humidity |
| rho (g/mÂ³) | air density |
| wv (m/s) | wind speed |

```perl
my $csv = "$DIR/jena_climate_2009_2016.csv";
unless (-e $csv) {
    make_path($DIR);
    my $zip = "$DIR/jena_climate_2009_2016.csv.zip";
    my $url = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip';
    print "downloading $url\n";
    system('curl', '-fsSL', '-o', $zip, $url) == 0 or die "could not download $url\n";
    system('unzip', '-o', '-q', $zip, '-d', $DIR) == 0 or die "could not unzip $zip\n";
}
my $t0 = time;
$DF = Data::Frame->from_csv($csv);
printf "%d rows x %d columns, read in %.1f s\n", $DF->dims, time - $t0;
print $DF->select_columns([ 'Date Time', @SEL ])->head(5);
undef;
```

```
420551 rows x 15 columns, read in 7.9 s
-----------------------------------------------------------------------------------------------------------
    Date Time            p (mbar)  T (degC)  VPmax (mbar)  VPdef (mbar)  sh (g/kg)  rho (g/m**3)  wv (m/s) 
-----------------------------------------------------------------------------------------------------------
 0  01.01.2009 00:10:00  996.52    -8.02     3.33          0.22          1.94       1307.75       1.03     
 1  01.01.2009 00:20:00  996.57    -8.41     3.23          0.21          1.89       1309.8        0.72     
 2  01.01.2009 00:30:00  996.53    -8.51     3.21          0.2           1.88       1310.24       0.19     
 3  01.01.2009 00:40:00  996.51    -8.31     3.26          0.19          1.92       1309.19       0.34     
 4  01.01.2009 00:50:00  996.51    -8.27     3.27          0.19          1.92       1309          0.32     
-----------------------------------------------------------------------------------------------------------
```

```perl
$X = cat(map { $DF->at($_)->float } @SEL)->sever;           # PDL (T, F): one row per measurement
$TRAIN_SPLIT = int(0.715 * $X->dim(0));
printf "training: the first %d measurements (Keras: 300,693); validation: the remaining %d\n",
       $TRAIN_SPLIT, $X->dim(0) - $TRAIN_SPLIT;
```

```
training: the first 300693 measurements (Keras: 300,693); validation: the remaining 119858
```

```
1
```

Eight years of temperature, one point per day (at noon). The dashed line separates training from validation.

```perl
IPerl->load_plugin('Chart::Plotly');
my @k    = map { 72 + 144 * $_ } 0 .. int(($X->dim(0) - 73) / 144);   # one measurement per day
my $date = $DF->at('Date Time');
my $iso  = sub { my ($d, $m, $y, $hms) = $_[0] =~ /^(\d+)\.(\d+)\.(\d+) (.+)$/; "$y-$m-$d $hms" };   # 01.01.2009 -> 2009-01-01
my $xs   = $iso->($date->at($TRAIN_SPLIT));
Chart::Plotly::Plot->new(
    traces => [ { x => [ map { $iso->($date->at($_)) } @k ], y => [ $X->slice(':,(1)')->dice(pdl(long, \@k))->list ],
                  type => 'scatter', mode => 'lines', name => 'T (Â°C)', line => { width => 1 } } ],
    layout => { title => 'Temperature in Jena, 2009-2016', width => 800, height => 330, yaxis => { title => 'Â°C' },
                shapes => [ { type => 'line', x0 => $xs, x1 => $xs, yref => 'paper', y0 => 0, y1 => 1, line => { dash => 'dash', color => 'red' } } ],
                annotations => [ { x => $xs, yref => 'paper', y => 1.05, text => 'training | validation', showarrow => 0 } ] },
);
```

![output](images/weather_forecasting_lstm-interactive-1.png)

## 2. Normalization

Each variable is standardized (*z-score*) with the mean and standard deviation **of the training part**: validation
contributes nothing to these statistics, as in Keras. The standard deviation is the population one, as in numpy.

```perl
my $tr = $X->slice("0:" . ($TRAIN_SPLIT - 1))->double;
$MEAN = $tr->average;                                       # (F): mean of each column
$STD  = sqrt((($tr - $MEAN->dummy(0, 1))**2)->average);
$Z = (($X->double - $MEAN->dummy(0, 1)) / $STD->dummy(0, 1))->float->sever;
printf "%-14s %10s %10s\n", 'variable', 'mean', 'std';
printf "%-14s %10.3f %10.3f\n", $SEL[$_], $MEAN->at($_), $STD->at($_) for 0 .. $#SEL;
undef;
```

```
variable             mean        std
p (mbar)          988.659      8.228
T (degC)            9.250      8.635
VPmax (mbar)       13.464      7.678
VPdef (mbar)        4.008      4.804
sh (g/kg)           5.976      2.689
rho (g/m**3)     1216.334     40.854
wv (m/s)            2.149      1.527
```

## 3. Windows

Each example is a **window** of 720 measurements (120 hours), taking one in every six (one per hour): 120 steps of
7 variables. The target is the temperature at measurement 792 counted from the start of the window (`past` 720 +
`future` 72), as in the Keras example: about 13 hours after the last step of the window.

`AI::Telar::Data::WindowIter` does what `keras.utils.timeseries_dataset_from_array` does, but builds the windows one
batch at a time: stacked, the training windows alone would take more than 1 GB.

```perl
$OFF = $PAST + $FUTURE;                                     # 792
my $T = $Z->dim(0);
my $x_end = ($T - $TRAIN_SPLIT) - $OFF;
$TRAIN = AI::Telar::Data::WindowIter->new(data => $Z->slice("0:" . ($TRAIN_SPLIT - 1)),
                                          targets => $Z->slice("$OFF:" . ($OFF + $TRAIN_SPLIT - 1) . ",(1)"),
                                          sequence_length => $L, sampling_rate => $STEP, batch_size => $BS);
$VAL   = AI::Telar::Data::WindowIter->new(data => $Z->slice("$TRAIN_SPLIT:" . ($TRAIN_SPLIT + $x_end - 1)),
                                          targets => $Z->slice(($TRAIN_SPLIT + $OFF) . ":" . ($T - 1) . ",(1)"),
                                          sequence_length => $L, sampling_rate => $STEP, batch_size => $BS);
printf "training:   %d windows, %d batches per epoch (Keras: 1172)\n", $TRAIN->num_samples, $TRAIN->num_batches;
printf "validation: %d windows\n", $VAL->num_samples;
my ($w, $y) = $TRAIN->windows(0);
printf "one window: (%s), its target: (%s)\n", join(', ', $w->dims), join(', ', $y->dims);
undef;
```

```
training:   299979 windows, 1172 batches per epoch (Keras: 1172)
validation: 118352 windows
one window: (1, 120, 7), its target: (1, 1)
```

A validation window: the 120 hours of temperature the model sees, and the value it must predict.

```perl
IPerl->load_plugin('Chart::Plotly');
my ($w, $y) = $VAL->windows(5000);
my $toC = sub { $_[0] * $STD->at(1) + $MEAN->at(1) };       # z-score -> Â°C
my $h   = $toC->($w->slice('(0),:,(1)'));
my $dt  = ($OFF - ($L - 1) * $STEP) / $STEP;                # hours between the last step and the target
Chart::Plotly::Plot->new(
    traces => [ { x => [ map { $_ - ($L - 1) } 0 .. $L - 1 ], y => [ $h->list ], type => 'scatter', mode => 'lines', name => 'history (120 h)' },
                { x => [ $dt ], y => [ $toC->($y->at(0, 0)) ], type => 'scatter', mode => 'markers', name => 'target',
                  marker => { size => 10, color => 'red' } } ],
    layout => { title => 'One window: 120 hours of history and the temperature to predict', width => 750, height => 330,
                xaxis => { title => 'hours (0 = last step of the window)' }, yaxis => { title => 'Â°C' } },
);
```

![output](images/weather_forecasting_lstm-interactive-2.png)

## 4. Model

The same architecture as in the Keras example: the LSTM reads the 120 steps and returns its last state (32 values), and the dense
layer turns it into a temperature. In Telar the LSTM is **fused**: the whole recurrence runs in a single backend call
(Metal, CUDA or CPU).

```perl
my $inputs  = Input(shape => [ $L, scalar @SEL ]);
my $lstm    = LSTM(32)->($inputs);
my $outputs = Dense(1)->($lstm);
$MODEL = Model(inputs => $inputs, outputs => $outputs, name => 'keras_weather_forecasting');
printf "parameters: %d (Keras: 5,153)\n", $MODEL->summary;
undef;
```

```
Model: "keras_weather_forecasting"
____________________________________________________________________
Layer (type)              Output Shape       Param #   Connected to
====================================================================
input_layer (InputLayer)  (None, 120, 7)           0   
lstm (LSTM)               (None, 32)            5120   input_layer
dense (Dense)             (None, 1)               33   lstm
====================================================================
Total params: 5153
____________________________________________________________________
parameters: 5153 (Keras: 5,153)
```

## 5. Training

Adam with learning rate 1e-3, MSE loss (on the normalized temperature), batches of 256, no shuffling, as in Keras.
`ModelCheckpoint` keeps the weights of the best epoch by `val_loss`. With `$PATIENCE = 5`, `EarlyStopping` stops as in
Keras; with 0, all 10 epochs run. One line per epoch; each takes about 18 s on a MacBook Air M5 (Metal).

```perl
$MODEL->compile(optimizer => Adam(learning_rate => $LR), loss => 'mse');
my $t0 = time;
$HIST = $MODEL->fit($TRAIN, epochs => $EPOCHS, validation_data => $VAL,
                    callbacks => [ ($PATIENCE ? EarlyStopping(monitor => 'val_loss', patience => $PATIENCE) : ()),
                                   ModelCheckpoint('keras_weather-best.params', monitor => 'val_loss') ])->history;
printf "\ntraining: %.1f min\n", (time - $t0) / 60;
undef;
```

```
Epoch   0: loss=0.199005, val_loss=0.155687  (34.7 s)
Epoch   1: loss=0.127581, val_loss=0.137878  (27.0 s)
Epoch   2: loss=0.117813, val_loss=0.134883  (27.5 s)
Epoch   3: loss=0.111735, val_loss=0.136806  (30.7 s)
Epoch   4: loss=0.109316, val_loss=0.140404  (26.7 s)
Epoch   5: loss=0.107604, val_loss=0.139703  (26.9 s)
Epoch   6: loss=0.106347, val_loss=0.137022  (26.5 s)
Epoch   7: loss=0.104123, val_loss=0.136844  (27.5 s)
Epoch   8: loss=0.102389, val_loss=0.137988  (26.8 s)
Epoch   9: loss=0.101329, val_loss=0.137201  (26.6 s)

training: 4.7 min
```

## 6. Comparison with the published log

```perl
printf "%6s %10s %10s   %10s %10s\n", 'epoch', 'loss', 'val_loss', 'Keras loss', 'val_loss';
for my $e (0 .. $#{ $HIST->{loss} }) {
    printf "%6d %10.4f %10.4f   %10.4f %10.4f\n", $e + 1, $HIST->{loss}[$e], $HIST->{val_loss}[$e], @{ $KERAS[$e] };
}
my @v = @{ $HIST->{val_loss} };
my ($b) = sort { $v[$a] <=> $v[$b] } 0 .. $#v;
printf "\nbest epoch by validation: %d, val_loss %.4f   (Keras: epoch 10, 0.1267)\n", $b + 1, $v[$b];
printf "in degrees: validation root mean squared error = %.2f Â°C\n", sqrt($v[$b]) * $STD->at(1);
undef;
```

```
 epoch       loss   val_loss   Keras loss   val_loss
     1     0.1990     0.1557       0.3007     0.1504
     2     0.1276     0.1379       0.1396     0.1423
     3     0.1178     0.1349       0.1242     0.1513
     4     0.1117     0.1368       0.1182     0.1503
     5     0.1093     0.1404       0.1160     0.1500
     6     0.1076     0.1397       0.1130     0.1469
     7     0.1063     0.1370       0.1106     0.1392
     8     0.1041     0.1368       0.1097     0.1326
     9     0.1024     0.1380       0.1075     0.1306
    10     0.1013     0.1372       0.1065     0.1267

best epoch by validation: 3, val_loss 0.1349   (Keras: epoch 10, 0.1267)
in degrees: validation root mean squared error = 3.17 Â°C
```

```perl
IPerl->load_plugin('Chart::Plotly');
my @ep = map { $_ + 1 } 0 .. $#{ $HIST->{loss} };
my @ek = 1 .. @KERAS;
Chart::Plotly::Plot->new(
    traces => [ { x => \@ep, y => $HIST->{loss},     name => 'Telar training',   mode => 'lines+markers', type => 'scatter', line => { color => 'blue' } },
                { x => \@ep, y => $HIST->{val_loss}, name => 'Telar validation', mode => 'lines+markers', type => 'scatter', line => { color => 'red' } },
                { x => \@ek, y => [ map { $_->[0] } @KERAS ], name => 'Keras training', mode => 'lines+markers', type => 'scatter',
                  line => { color => 'blue', dash => 'dot' } },
                { x => \@ek, y => [ map { $_->[1] } @KERAS ], name => 'Keras validation', mode => 'lines+markers', type => 'scatter',
                  line => { color => 'red', dash => 'dot' } } ],
    layout => { title => 'Loss (MSE) per epoch: Telar and Keras', width => 750, height => 380,
                xaxis => { title => 'epoch' }, yaxis => { title => 'MSE (normalized temperature)' } },
);
```

![output](images/weather_forecasting_lstm-interactive-3.png)

## 7. Predictions

Five validation windows spread over the period: the actual temperature to predict and the model's prediction (in Â°C).

```perl
my @i = map { int($_ * ($VAL->num_samples - 1) / 4) } 0 .. 4;
my ($w, $y) = $VAL->windows(@i);
my $p = $MODEL->predict($w, batch_size => scalar @i);       # (5, 1)
my $toC = sub { $_[0] * $STD->at(1) + $MEAN->at(1) };
my $date = $DF->at('Date Time');
printf "%-20s %12s %12s %10s\n", 'target time', 'actual (Â°C)', 'predicted', 'error';
printf "%-20s %12.2f %12.2f %10.2f\n", $date->at($TRAIN_SPLIT + $OFF + $i[$_]), $toC->($y->at($_, 0)), $toC->($p->at($_, 0)),
       $toC->($p->at($_, 0)) - $toC->($y->at($_, 0)) for 0 .. $#i;
```

```
target time           actual (Â°C)    predicted      error
23.09.2014 09:50:00         11.20        10.51      -0.69
17.04.2015 12:50:00          8.65        11.14       2.49
09.11.2015 00:10:00         10.80        13.77       2.97
01.06.2016 11:30:00         19.26        19.44       0.18
27.12.2016 01:00:00          3.37         8.94       5.57
```

