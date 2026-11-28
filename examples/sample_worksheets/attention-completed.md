# FEMTOSECOND WORKSHEET L00-rope_causal_attn-m000-k000-n000

Work token by token. For each adjacent pair (a,b) of Q and K, rotate to (a×cos − b×sin, a×sin + b×cos), dividing each by 1000. For token t, dot rotated Q[t] with each rotated K[j] for j = 0 through t. Multiply each dot by kappa and divide by 1000000 for its score. Circle a largest score and record its zero-based index. Use the postcard on largest − score to fill the clip flag (true/false), digits, E and remainder. Sum E across the row. Divide 1000×E by this sum to get probs. For each component divide the sum of probs[j]×V[j] by 1000 to get att_out.

For every division by D above, add floor(D/2) before taking the floor quotient and nonnegative remainder. Q, K, V and outputs are flattened token first, then component. Each token has one cosine and sine per pair.

Read each numbered line from left to right, starting at the index in brackets.

```text
Head 0    tokens 2    components 8    kappa 354
Q[0]:      -864        13      1805      -269      1851     -1865
Q[6]:      -700      3229      1682      -259       723       264
Q[12]:      1224     -1385      -500      5193
K[0]:      -309      -728       564      -882     -1585     -4404
K[6]:      8642       405       -79      1135       782     -1242
K[12]:     -1406     -2986      8269       384
V[0]:      -391       983      -522        14       628        15
V[6]:       -58      -380      -966       201        54       -13
V[12]:        87      -414       140      -219
cos[0]:      1000      1000      1000      1000       540       995
cos[6]:      1000      1000
sin[0]:         0         0         0         0       841       100
sin[6]:        10         1
```

## Return

```text
q_rot[0]:      -864        13      1805      -269      1851     -1865
q_rot[6]:      -700      3229      1126      1275       693       335
q_rot[12]:      1238     -1373      -505      5193
q_rot_rems[0]:       500       500       500       500       500       500
q_rot_rems[6]:       500       500       599       202       485       480
q_rot_rems[12]:       350       740       307         0
k_rot[0]:      -309      -728       564      -882     -1585     -4404
k_rot[6]:      8642       405      -997       546       902     -1158
k_rot[12]:     -1376     -3000      8269       392
k_rot_rems[0]:       500       500       500       500       500       500
k_rot_rems[6]:       500       500       305       961       790       910
k_rot_rems[12]:       360       440       116       769
t0.scores[0]:       726
t0.score_rems[0]:    469040
t0.argmax_idx[0]:         0
t0.clipped[0]:     false
t0.exp_u[0]:         0
t0.exp_v[0]:         0
t0.exp_vals[0]:     10000
t0.exp_rems[0]:      5000
t0.exp_sum[0]:     10000
t0.probs[0]:      1000
t0.prob_rems[0]:      5000
t1.scores[0]:       228        30
t1.score_rems[0]:      3410    946478
t1.argmax_idx[0]:         0
t1.clipped[0]:     false     false
t1.exp_u[0]:         0         1
t1.exp_v[0]:         0        98
t1.exp_vals[0]:     10000      8203
t1.exp_rems[0]:      5000      4168
t1.exp_sum[0]:     18203
t1.probs[0]:       549       451
t1.prob_rems[0]:     15654      2548
att_out[0]:      -391       983      -522        14       628        15
att_out[6]:       -58      -380      -650       630      -262         2
att_out[12]:       384      -178        31      -307
att_out_rems[0]:       500       500       500       500       500       500
att_out_rems[6]:       500       500       175       818       276       323
att_out_rems[12]:       509        21       798       111
```

Annotation: RoPE + causal Softmax via postcard
