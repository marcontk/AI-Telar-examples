# Splice sites in human chromosome 22 with BioPerl and a 1D CNN

When a gene is copied into RNA, some stretches (**introns**) are cut out and the remaining pieces (**exons**) are
joined. An intron almost always starts with **GT** (the **donor** site) and ends with **AG** (the **acceptor**
site). But GT and AG also appear by chance about once every 16 bases, so the dinucleotide alone says very little:
the network has to learn which *context* around a GT or an AG makes it a real splice site.

This notebook goes from the raw genome to a trained network, all in Perl:

1. [BioPerl](https://metacpan.org/pod/BioPerl) reads the chromosome (`Bio::SeqIO`), the GENCODE gene annotation
   (`Bio::Tools::GFF`; GTF is GFF 2.5) and reverse-complements the genes on the minus strand (`Bio::PrimarySeq`).
2. Each sample is a 400-base window, oriented in the gene's direction, with the dinucleotide in the center.
   Three classes:

   | class | what it is |
   |---|---|
   | 0 none | a decoy: a GT or AG inside a gene that is **not** a splice site |
   | 1 donor | start of an intron (GT) |
   | 2 acceptor | end of an intron (AG) |

   Decoys have the same dinucleotide as the real sites, so looking only at the center is not enough.
3. `AI::Telar::Bio::one_hot` turns the sequences into a `(N, 400, 4)` tensor, and a small 1D convolutional network
   written with `AI::Telar::Peras` learns to tell the three classes apart.

Train, validation and test are split by **500 kb blocks of the chromosome**: overlapping neighboring windows always
fall in the same part, so the test set measures how the model does on regions it has never seen. The test set is
used once, at the end.

In the script version of this example (8 seeds) the network reached about 92% accuracy on test, the same as the
equivalent PyTorch model on the same machine, and its first-layer filters rediscovered the known donor and
acceptor motifs. Section 7 shows them.

### 0. Setup

Needs BioPerl (`cpanm BioPerl`) and [PDL::ML::Metrics](https://metacpan.org/pod/PDL::ML::Metrics) for the
evaluation. There is a single seed: `set_random_seed` drives everything random in this notebook (the decoys, the
train/val/test split, the initial weights and the batch order).

```perl
use strict;
use warnings;
use lib '../blib/lib', '../blib/arch';           # a local build of AI::Telar (not needed once it is installed)
use PDL;
use PDL::ML::Metrics qw(accuracy precision_recall_f1 confusion_matrix);
use Bio::SeqIO;
use Bio::PrimarySeq;
use Bio::Tools::GFF;
use AI::Telar::Peras qw(:all);
use AI::Telar::Bio qw(one_hot);
use AI::Telar::RNG;
use File::Path qw(make_path);
use Time::HiRes qw(time);

# variables shared between cells (named subs do not see the 'my' variables of other cells in IPerl)
use vars qw($DIR $FASTA $GTF $SEED $L $C $NEG $BLOCK $EPOCHS $BATCH @CLASS %DINUC
            $CHROM $CS %TX @GENES %SITE @SAMPLES %PART %D $MODEL $HIST @U);

$DIR    = '../data/genomics';
$SEED   = 42;
$L      = 400;          # window length (bases)
$C      = $L / 2;       # the dinucleotide sits at positions C and C+1 (0-based)
$NEG    = 1;            # decoys per real site
$BLOCK  = 500_000;      # chromosome block size for the train/val/test split
$EPOCHS = 10;
$BATCH  = 128;
@CLASS  = qw(none donor acceptor);
%DINUC  = (1 => 'GT', 2 => 'AG');
set_random_seed($SEED);   # the only seed

sub u { @U = AI::Telar::RNG::uniform(100_000) unless @U; shift @U }   # uniform [0,1), from the seeded generator

# text from a file, decompressing .gz; with $grep, only the lines that contain that string
sub open_text {
    my ($f, $grep) = @_;
    my $cmd = ($f =~ /\.gz$/ ? 'gzip -dc "$1"' : 'cat "$1"') . (defined $grep ? ' | grep -F -e "$2"' : '');
    open my $h, '-|', 'sh', '-c', $cmd, 'sh', $f, $grep // '' or die "$f: $!\n";
    return $h;
}
printf "backend: %s\n", AI::Telar::Backend::name();
undef;
```

```
backend: metal
```

## 1. The data

- Chromosome 22 of the human reference genome (hg38) from [UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/):
  `chr22.fa.gz`, 12 MB.
- The GENCODE *basic* gene annotation ([gencodegenes.org](https://www.gencodegenes.org/human/)), release 50:
  `gencode.v50.basic.annotation.gtf.gz`. It covers the whole genome; only the chr22 lines are used.

Both are downloaded the first time. An uncompressed `.gtf` in the same folder is used if present.

```perl
make_path($DIR);
my $ucsc    = 'https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr22.fa.gz';
my $gencode = 'https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/gencode.v50.basic.annotation.gtf.gz';
$FASTA = "$DIR/chr22.fa.gz";
($GTF) = grep { -e } map { "$DIR/gencode.v50.basic.annotation.gtf$_" } '', '.gz';
for ([ $FASTA, $ucsc ], (defined $GTF ? () : [ $GTF = "$DIR/gencode.v50.basic.annotation.gtf.gz", $gencode ])) {
    my ($file, $url) = @$_;
    next if -e $file;
    print "downloading $url\n";
    system('curl', '-fSL', '-o', "$file.part", $url) == 0 or die "could not download $url\n";
    rename "$file.part", $file or die "$file: $!\n";
}
printf "%-45s %6.1f MB\n", $_, (-s $_) / 2**20 for $FASTA, $GTF;
undef;
```

```
../data/genomics/chr22.fa.gz                    11.7 MB
../data/genomics/gencode.v50.basic.annotation.gtf 3031.2 MB
```

## 2. The chromosome, with `Bio::SeqIO`

UCSC writes repeats in lower case; `N` marks regions that could not be sequenced.

```perl
my $t0 = time;
my $in = Bio::SeqIO->new(-fh => open_text($FASTA), -format => 'fasta');
$CS = $in->next_seq or die "$FASTA: no FASTA sequence found\n";
$CHROM = $CS->display_id;
my $nN = ($CS->seq =~ tr/Nn//);
printf "%s: %d bases (%.1f%% N), read in %.1f s\n", $CHROM, $CS->length, 100 * $nN / $CS->length, time - $t0;
undef;
```

```
chr22: 50818468 bases (22.9% N), read in 0.3 s
```

## 3. The annotation, with `Bio::Tools::GFF`

From the GTF, the exons of each transcript and the extent of each gene (the decoys are drawn from inside genes).
Every intron between two consecutive exons of a transcript gives one donor and one acceptor. On the minus strand
the gene is read right to left, so in the genome its GT and AG appear as AC and CT.

```perl
my $t0 = time;
my $buf = '';
my $h = open_text($GTF, "$CHROM\t");          # only the lines of this chromosome reach Perl
while (my $l = <$h>) {
    next unless CORE::index($l, "$CHROM\t") == 0;   # CORE::: PDL exports its own index()
    my $type = (split /\t/, $l, 4)[2];
    $buf .= $l if $type eq 'exon' || $type eq 'gene';
}
close $h;
open my $mem, '<', \$buf or die $!;
my $gff = Bio::Tools::GFF->new(-fh => $mem, -gff_version => 2.5);   # GTF = GFF 2.5
(%TX, @GENES) = ();
while (my $f = $gff->next_feature) {                                 # Bio::SeqFeature::Generic
    my $strand = $f->strand < 0 ? '-' : '+';
    if ($f->primary_tag eq 'exon') {
        my ($t) = $f->get_tag_values('transcript_id') or next;
        $TX{$t}{strand} = $strand;
        push @{ $TX{$t}{ex} }, [ $f->start, $f->end ];               # 1-based, inclusive
    } else {
        push @GENES, [ $f->start, $f->end, $strand ];
    }
}
die "$GTF: no exons for $CHROM\n" unless %TX;

# g = 1-based genome coordinate of the lower base of the dinucleotide
#   e = end of an exon, s = start of the next one (in genome order); the intron is [e+1, s-1]
#   + strand: donor at e+1 (GT), acceptor at s-2 (AG)
#   - strand: read right to left; donor at s-2, acceptor at e+1
#   (not $a and $b: IPerl would keep them as lexicals in later cells and break every sort { $a <=> $b })
%SITE = ();
my $nintr = 0;
for my $t (values %TX) {
    my @ex = sort { $a->[0] <=> $b->[0] } @{ $t->{ex} };
    for my $i (0 .. $#ex - 1) {
        my ($e, $s) = ($ex[$i][1], $ex[ $i + 1 ][0]);
        next if $s - $e - 1 < 4;                 # implausibly short intron
        $nintr++;
        my ($don, $acc) = $t->{strand} eq '+' ? ($e + 1, $s - 2) : ($s - 2, $e + 1);
        $SITE{"$t->{strand}:$don"} = 1;
        $SITE{"$t->{strand}:$acc"} = 2;
    }
}
printf "%d genes, %d transcripts, %d introns (counting repeats across transcripts), %d distinct sites; %.1f s\n",
       scalar @GENES, scalar keys %TX, $nintr, scalar keys %SITE, time - $t0;
undef;
```

```
1747 genes, 8209 transcripts, 69938 introns (counting repeats across transcripts), 15986 distinct sites; 44.7 s
```

## 4. Windows around the real sites

`window` cuts 400 bases with `subseq` and, for genes on the minus strand, reverse-complements them with
`Bio::PrimarySeq->revcom`, so that every window reads in the gene's direction. Only canonical sites (GT donors,
AG acceptors) are kept; the rest are counted.

```perl
sub window {
    my ($g, $strand) = @_;
    my $start = $strand eq '+' ? $g - $C : $g + 2 + $C - $L;      # 1-based
    return undef if $start < 1 || $start + $L - 1 > $CS->length;
    my $w = uc $CS->subseq($start, $start + $L - 1);
    return undef if $w =~ /[^ACGT]/;
    $w = Bio::PrimarySeq->new(-seq => $w, -alphabet => 'dna')->revcom->seq if $strand eq '-';
    return $w;
}

@SAMPLES = ();    # [window, class, strand, g]
my (%n, %canon, %other);
for my $k (sort keys %SITE) {
    my ($strand, $g) = split /:/, $k;
    my $y = $SITE{$k};
    my $w = window($g, $strand) // next;
    $n{$y}++;
    my $d = substr($w, $C, 2);
    if ($d eq $DINUC{$y}) { $canon{$y}++; push @SAMPLES, [ $w, $y, $strand, $g ] }
    else                  { $other{$y}{$d}++ }
}
for my $y (1, 2) {
    my @o = sort { $other{$y}{$b} <=> $other{$y}{$a} || $a cmp $b } keys %{ $other{$y} };
    printf "%-8s %6d sites, %5.2f%% with %s; others: %s\n", $CLASS[$y], $n{$y},
           100 * $canon{$y} / $n{$y}, $DINUC{$y},
           join(', ', map { "$_ ($other{$y}{$_})" } @o[ 0 .. ($#o < 2 ? $#o : 2) ]);
}
undef;
```

```
donor      7772 sites, 96.14% with GT; others: GC (176), GG (21), CT (15)
acceptor   8214 sites, 98.45% with AG; others: TG (14), AC (13), CT (13)
```

## 5. Decoys

For each real site, one decoy: a random position inside a gene (genes drawn in proportion to their length) that has
the same dinucleotide in the center and is not an annotated site.

```perl
my @cum;
my $tot = 0;
for (@GENES) { $tot += $_->[1] - $_->[0] + 1; push @cum, $tot }
# anonymous subs, not named ones: in IPerl a named sub does not see this cell's "my" variables
my $random_gene = sub {    # binary search on the cumulative lengths
    my $r = u() * $tot;
    my ($lo, $hi) = (0, $#cum);
    while ($lo < $hi) { my $m = int(($lo + $hi) / 2); $cum[$m] > $r ? ($hi = $m) : ($lo = $m + 1) }
    return $GENES[$lo];
};
my %used;
my $t0 = time;
for my $y (1, 2) {
    my $target = int($NEG * scalar(grep { $_->[1] == $y } @SAMPLES) + 0.5);
    my ($k, $tries) = (0, 0);
    while ($k < $target && $tries++ < 1000 * $target) {
        my ($s, $e, $strand) = @{ $random_gene->() };
        my $g = $s + int(u() * ($e - $s));
        next if exists $SITE{"$strand:$g"} || $used{"$strand:$g"};
        my $w = window($g, $strand) // next;
        next unless substr($w, $C, 2) eq $DINUC{$y};
        $used{"$strand:$g"} = 1;
        push @SAMPLES, [ $w, 0, $strand, $g ];
        $k++;
    }
    printf "%d decoys with %s in the center (target %d)\n", $k, $DINUC{$y}, $target;
}
printf "%d windows in total, %.1f s\n", scalar @SAMPLES, time - $t0;
undef;
```

```
7472 decoys with GT in the center (target 7472)
8087 decoys with AG in the center (target 8087)
31118 windows in total, 4.2 s
```

## 6. What tells a real site apart: the consensus by position

Positions -10 to +11 around the center; `|` marks the exon/intron boundary. An upper-case letter appears in at least
50% of the windows, lower case in at least 35%, `n` means no base dominates. Below each line, the frequency of that
base in tenths. Real donors show the known `AG|GTAAGT` motif and acceptors the pyrimidine (C/T) tract before `AG|`;
the decoys show nothing beyond their central dinucleotide. This is what the network has to discover by itself.

```perl
my @BASES = qw(A C G T);
my $consensus = sub {
    my ($sel, $cut) = @_;
    my @w = map { $_->[0] } grep { $sel->($_) } @SAMPLES;
    my ($cons, $freq) = ('', '');
    my $inv = 1 / @w;       # (not $c{...} / @w: VS Code's checker reads that '/' as a regex)
    for my $p ($C - 10 .. $C + 11) {
        my %c = map { $_ => 0 } @BASES;
        $c{ substr($_, $p, 1) }++ for @w;
        my ($top) = sort { $c{$b} <=> $c{$a} } @BASES;
        my $f = $c{$top} * $inv;
        $cons .= ($p - $C == $cut ? '|' : '') . ($f >= 0.5 ? $top : $f >= 0.35 ? lc $top : 'n');
        $freq .= ($p - $C == $cut ? ' ' : '') . int(9.99 * $f);
    }
    return ($cons, $freq);
};
for my $r ([ 'donor',     sub { $_[0][1] == 1 }, 0 ],
           [ 'decoy GT',  sub { $_[0][1] == 0 && substr($_[0][0], $C, 2) eq 'GT' }, 0 ],
           [ 'acceptor',  sub { $_[0][1] == 2 }, 2 ],
           [ 'decoy AG',  sub { $_[0][1] == 0 && substr($_[0][0], $C, 2) eq 'AG' }, 2 ]) {
    my ($cons, $freq) = $consensus->(@$r[ 1, 2 ]);
    printf "%-9s %s\n%-9s %s\n", $r->[0], $cons, '', $freq;
}
undef;
```

```
donor     nnnnnnncAG|GTaAGtnnnnnn
          2222223468 994674323223
decoy GT  nnnnnnnnnt|GTgnnnnnnnnn
          2222222223 993323222223
acceptor  ttttttttnCAG|gnnnnnnnnn
          444433443799 4322222222
decoy AG  nnnnnnnnnnAG|nnnnnnnnnn
          222222222399 2222222222
```

## 7. Train / validation / test by chromosome blocks, and one-hot tensors

Each 500 kb block goes as a whole to train (70%), validation (15%) or test (15%). `one_hot` from `AI::Telar::Bio`
turns each list of sequences into a PDL `(N, 400, 4)`, the layout of a Peras sequence input.

```perl
my (%part_of, %nblocks);
%PART = ();
for my $m (@SAMPLES) {
    my $blk = int(($m->[3] - 1) / $BLOCK);
    unless (exists $part_of{$blk}) {            # first window of this block: draw its part
        my $r = u();
        $part_of{$blk} = $r < 0.70 ? 'train' : ($r < 0.85 ? 'val' : 'test');
        $nblocks{ $part_of{$blk} }++;
    }
    push @{ $PART{ $part_of{$blk} } }, $m;
}
for my $p (qw(train val test)) {
    my @m = AI::Telar::RNG::shuffle(@{ $PART{$p} });
    $D{$p}{meta} = \@m;
    $D{$p}{x} = one_hot([ map { $_->[0] } @m ], alphabet => 'dna', length => $L);
    $D{$p}{y} = pdl(float, [ map { $_->[1] } @m ]);
    my @c = map { ($D{$p}{y} == $_)->sum } 0 .. 2;
    printf "%-5s %3d blocks  x %-12s  none %5d  donor %5d  acceptor %5d\n",
           $p, $nblocks{$p}, join('x', $D{$p}{x}->dims), @c;
}
undef;
```

```
train  45 blocks  x 17795x400x4   none  8998  donor  4200  acceptor  4597
val    19 blocks  x 8392x400x4    none  4237  donor  2034  acceptor  2121
test   13 blocks  x 4931x400x4    none  2324  donor  1238  acceptor  1369
```

## 8. The model

Two convolution + pooling blocks reduce the 400 positions to 25. `Flatten` then keeps *where* each motif is: a real
site sits in the center of the window, and a global pooling would not tell the center from the edges.

```perl
my $inp = Input(shape => [ $L, 4 ]);
my $x = Conv1D(32, 11, padding => 'same', activation => 'relu', name => 'conv1')->($inp);
$x = MaxPooling1D(4)->($x);                                                      # 100 positions
$x = Conv1D(64, 11, padding => 'same', activation => 'relu', name => 'conv2')->($x);
$x = MaxPooling1D(4)->($x);                                                      # 25 positions
$x = Dropout(0.3)->(Flatten()->($x));
$x = Dense(64, activation => 'relu')->($x);
my $out = Dense(3, activation => 'softmax')->($x);
$MODEL = Model(inputs => $inp, outputs => $out, name => 'splice_cnn');
$MODEL->summary;
undef;
```

```
Model: "splice_cnn"
___________________________________________________________________________
Layer (type)                    Output Shape        Param #   Connected to
===========================================================================
input_layer (InputLayer)        (None, 400, 4)            0   
conv1 (Conv1D)                  (None, 400, 32)        1440   input_layer
max_pooling1d (MaxPooling1D)    (None, 100, 32)           0   conv1
conv2 (Conv1D)                  (None, 100, 64)       22592   max_pooling1d
max_pooling1d_1 (MaxPooling1D)  (None, 25, 64)            0   conv2
flatten (Flatten)               (None, 1600)              0   max_pooling1d_1
dropout (Dropout)               (None, 1600)              0   flatten
dense (Dense)                   (None, 64)           102464   dropout
dense_1 (Dense)                 (None, 3)               195   dense
===========================================================================
Total params: 126691
___________________________________________________________________________
```

## 9. Training

Adam, learning rate 1e-3, batch 128, 10 epochs. Validation is reported after each epoch.

```perl
$MODEL->compile(optimizer => Adam(learning_rate => 1e-3),
                loss      => 'sparse_categorical_crossentropy',
                metrics   => ['accuracy']);
$HIST = $MODEL->fit($D{train}{x}, $D{train}{y}, batch_size => $BATCH, epochs => $EPOCHS,
                    validation_data => [ $D{val}{x}, $D{val}{y} ]);
undef;
```

```
Epoch   0: loss=0.842581, accuracy=0.610724, val_loss=0.624412, val_accuracy=0.731173  (1.1 s)
Epoch   1: loss=0.537626, accuracy=0.770178, val_loss=0.414665, val_accuracy=0.829123  (1.0 s)
Epoch   2: loss=0.361934, accuracy=0.854260, val_loss=0.271817, val_accuracy=0.898713  (0.9 s)
Epoch   3: loss=0.277795, accuracy=0.893660, val_loss=0.243519, val_accuracy=0.909318  (0.9 s)
Epoch   4: loss=0.244171, accuracy=0.908386, val_loss=0.213321, val_accuracy=0.921592  (0.9 s)
Epoch   5: loss=0.220679, accuracy=0.916254, val_loss=0.219199, val_accuracy=0.917541  (1.1 s)
Epoch   6: loss=0.201668, accuracy=0.924966, val_loss=0.201838, val_accuracy=0.926001  (1.3 s)
Epoch   7: loss=0.186737, accuracy=0.929631, val_loss=0.217629, val_accuracy=0.919685  (1.1 s)
Epoch   8: loss=0.184004, accuracy=0.931430, val_loss=0.205580, val_accuracy=0.923379  (1.3 s)
Epoch   9: loss=0.162612, accuracy=0.939804, val_loss=0.199116, val_accuracy=0.924809  (1.4 s)
```

## 10. Evaluation

Metrics with [PDL::ML::Metrics](https://metacpan.org/pod/PDL::ML::Metrics): accuracy, precision, recall and F1 per
class, and the confusion matrix. Validation first, then the test set, once.

```perl
sub report {
    my ($name, $x, $y) = @_;
    my $prob = $MODEL->predict($x, batch_size => $BATCH);          # (N, 3)
    my $pred = $prob->xchg(0, 1)->maximum_ind->long;               # predicted class
    my $true = $y->long;
    printf "=== %s: %d windows ===\nAccuracy: %.2f%%\n", $name, $true->nelem, 100 * accuracy($true, $pred);
    printf "%-9s %9s %9s %9s\n", '', 'precision', 'recall', 'F1';
    printf "%-9s %9.4f %9.4f %9.4f\n", $CLASS[$_], precision_recall_f1($true, $pred, $_) for 0 .. 2;
    print "Confusion matrix (rows: true class, columns: predicted; none, donor, acceptor):",
          confusion_matrix($true, $pred, 3), "\n";
    return $pred;
}
report('Validation', $D{val}{x}, $D{val}{y});
$D{test}{pred} = report('Test', $D{test}{x}, $D{test}{y});
undef;
```

```
=== Validation: 8392 windows ===
Accuracy: 92.48%
          precision    recall        F1
none         0.9246    0.9266    0.9256
donor        0.9333    0.9425    0.9379
acceptor     0.9168    0.9043    0.9105
Confusion matrix (rows: true class, columns: predicted; none, donor, acceptor):
[
 [3926  137  174]
 [ 117 1917    0]
 [ 203    0 1918]
]

=== Test: 4931 windows ===
Accuracy: 91.40%
          precision    recall        F1
none         0.9015    0.9178    0.9096
donor        0.9260    0.9297    0.9279
acceptor     0.9251    0.8934    0.9090
Confusion matrix (rows: true class, columns: predicted; none, donor, acceptor):
[
 [2133   92   99]
 [  87 1151    0]
 [ 146    0 1223]
]
```

## 11. What the first-layer filters look for

The 32 filters of `conv1` span 11 bases. For each one, the base with the largest weight at each position: upper case
when it clearly stands out from the other three, lower case when it does not. The 10 filters with the largest total
weight are shown. Compare them with the consensus of section 6: some filters usually match the donor motif
(`AG|GTAAGT`) or the pyrimidine tract followed by the acceptor's `AG`.

```perl
my ($K1, $F1) = (11, 32);
my @BASES = qw(A C G T);
my $W = $MODEL->module->{params}{conv1_W}->to_array_flat;       # weights [1, K, 4, F]
my $w = sub { my ($j, $c, $f) = @_; $W->[ ($j * 4 + $c) * $F1 + $f ] };
my @info;
for my $f (0 .. $F1 - 1) {
    my ($cons, $norm) = ('', 0);
    for my $j (0 .. $K1 - 1) {
        my @v = map { $w->($j, $_, $f) } 0 .. 3;
        $norm += $_**2 for @v;
        my @o = sort { $v[$b] <=> $v[$a] } 0 .. 3;
        $cons .= $v[ $o[0] ] - $v[ $o[1] ] > 0.3 ? $BASES[ $o[0] ] : lc $BASES[ $o[0] ];
    }
    push @info, [ $f, $cons, sqrt $norm ];
}
printf "filter %2d  %s  (norm %.2f)\n", @$_ for (sort { $b->[2] <=> $a->[2] } @info)[ 0 .. 9 ];
undef;
```

```
filter 17  ttttttttcAg  (norm 0.97)
filter 18  attaaGGTaag  (norm 0.95)
filter 29  tttttaggtag  (norm 0.94)
filter 30  ccccgGtaagt  (norm 0.80)
filter 12  cttttctttcc  (norm 0.79)
filter 16  gTaggtattgc  (norm 0.79)
filter  7  ttaggtgGggc  (norm 0.75)
filter  3  cctttctgcag  (norm 0.72)
filter 26  gggtaagcccg  (norm 0.71)
filter 11  tagtctgagcc  (norm 0.69)
```

## 12. Back to the genome: some test errors

Every window keeps its strand and coordinate, so each error can be looked up in a genome browser (for example
[UCSC](https://genome.ucsc.edu/), assembly hg38). Shown: 30 bases on each side of the center.

```perl
my @m = @{ $D{test}{meta} };
my @pred = $D{test}{pred}->list;
my @err = grep { $pred[$_] != $m[$_][1] } 0 .. $#m;
printf "%d errors out of %d test windows\n", scalar @err, scalar @m;
for my $i (@err[ 0 .. ($#err < 9 ? $#err : 9) ]) {
    my ($w, $y, $strand, $g) = @{ $m[$i] };
    printf "%s:%d(%s)  true %-8s predicted %-8s %s [%s] %s\n", $CHROM, $g, $strand, $CLASS[$y], $CLASS[ $pred[$i] ],
           lc substr($w, $C - 30, 30), substr($w, $C, 2), lc substr($w, $C + 2, 30);
}
undef;
```

```
424 errors out of 4931 test windows
chr22:38823254(-)  true none     predicted acceptor ggggttgggggacctgtgtccaggtggccc [AG] ctgcccctgagcctgaaggacaatggctgg
chr22:40848340(-)  true acceptor predicted none     aggaagaaaaacctgatagtaagaaggtgg [AG] gaagacttaaaggcagacgaaccatcaagt
chr22:38632913(-)  true none     predicted acceptor ttcatgttctcatctccattctcttcatcc [AG] ctgtggcctgggttcccaccctcacccact
chr22:23945616(-)  true none     predicted donor    tcattctgttgaacctgcatgttttctcag [GT] cagattgcttggtggcacttctttaatttc
chr22:38700918(-)  true donor    predicted none     gcacggcccagttggcggcgcgcactccag [GT] ggcggccggctgcggtgaggggaccgccag
chr22:37958582(+)  true none     predicted acceptor caccttttgttctaattattgtccacaact [AG] ttgtccaaacctctttctcctctatgcctt
chr22:40575152(-)  true none     predicted donor    atttaatctgtatagtaaatttgttagtag [GT] acgatcctcattttataccacaggaaactt
chr22:37686074(+)  true none     predicted donor    aaattaaaggaaaaaaatatccaaagtagg [GT] tagtacaggaaatttgggccattcacgagt
chr22:23824960(+)  true none     predicted donor    agggcacaggggagatgggatgaaggtaag [GT] gggactcaggtgcccccggggtcacttcag
chr22:36326036(-)  true acceptor predicted none     cccttttgatggattatggttgaacccagc [AG] tgtcctcgctaggtgagctgcacgtttact
```

## 13. Save the model

The architecture goes to a JSON file and the weights to a `.params` file; `load_model` reads them back.

```perl
$MODEL->save("$DIR/splice_cnn");
print "saved $DIR/splice_cnn.json and $DIR/splice_cnn.params\n";
undef;
```

```
saved ../data/genomics/splice_cnn.json and ../data/genomics/splice_cnn.params
```

