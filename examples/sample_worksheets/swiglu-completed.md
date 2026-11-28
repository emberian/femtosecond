# FEMTOSECOND WORKSHEET L00-swiglu_gate-m005-k000-n000

Use the exponential postcard with delta = |h1|. Enter the clip flag (true or false), digits u and v, E and its remainder. Put D = 10000 + E. Multiply h1 by 10000 if h1 ≥ 0, or by E if h1 < 0. Add floor(D/2), divide by D, and enter the floor quotient (silu_vals) and nonnegative remainder. Finally divide silu_vals × h3 + 500 by 1000 to obtain the gated value and remainder.

Read each numbered line from left to right, starting at the index in brackets.

```text
h1[0]:     -1138     -1191       342       875       210      -194
h1[6]:      -132       607         7      -407       506       386
h1[12]:      -588       257       167      -199       348      -950
h1[18]:      -583        65      -788       246      -130       635
h3[0]:      -498      -521      -153        61       -90       135
h3[6]:       -30        45      -431       460        16       372
h3[12]:     -1023      -703       823      -807       188       -43
h3[18]:      -533       653        80      -397       128      -984
```

## Return

```text
clipped[0]:     false     false     false     false     false     false
clipped[6]:     false     false     false     false     false     false
clipped[12]:     false     false     false     false     false     false
clipped[18]:     false     false     false     false     false     false
exp_u[0]:        11        11         3         8         2         1
exp_u[6]:         1         6         0         4         5         3
exp_u[12]:         5         2         1         1         3         9
exp_u[18]:         5         0         7         2         1         6
exp_v[0]:        38        91        42        75        10        94
exp_v[6]:        32         7         7         7         6        86
exp_v[12]:        88        57        67        99        48        50
exp_v[18]:        83        65        88        46        30        35
exp_vals[0]:      3205      3039      7104      4168      8105      8236
exp_vals[6]:      8763      5450      9930      6656      6029      6798
exp_vals[12]:      5554      7733      8462      8195      7061      3868
exp_vals[18]:      5582      9371      4548      7819      8780      5299
exp_rems[0]:      3283      8770       312      6561      6300      8944
exp_rems[6]:      4880       840      5000      5790      1100       808
exp_rems[12]:      8270      9402      1896      2736       648       792
exp_rems[18]:      7260      5000      3628       850      6792      7128
silu_vals[0]:      -276      -278       200       618       116       -88
silu_vals[6]:       -62       393         4      -163       316       230
silu_vals[12]:      -210       145        90       -90       204      -265
silu_vals[18]:      -209        34      -246       138       -61       415
silu_rems[0]:      3892     11912      7752      1260      8872     16102
silu_rems[6]:     15971      5875       245     14264      2850      4859
silu_rems[12]:      8365      7581     17651     15842      8086      7354
silu_rems[18]:     10123      1071      2258      9887     13570      8564
gated_vals[0]:       137       145       -31        38       -10       -12
gated_vals[6]:         2        18        -2       -75         5        86
gated_vals[12]:       215      -102        74        73        38        11
gated_vals[18]:       111        22       -20       -55        -8      -408
gated_rems[0]:       948       338       900       198        60       620
gated_rems[6]:       360       185       776       520       556        60
gated_rems[12]:       330       565       570       130       852       895
gated_rems[18]:       897       702       820       714       692       140
```

Annotation: SwiGLU via base-100 exp postcard
