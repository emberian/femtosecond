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
q_rot[0]: _________ _________ _________ _________ _________ _________
q_rot[6]: _________ _________ _________ _________ _________ _________
q_rot[12]: _________ _________ _________ _________
q_rot_rems[0]: _________ _________ _________ _________ _________ _________
q_rot_rems[6]: _________ _________ _________ _________ _________ _________
q_rot_rems[12]: _________ _________ _________ _________
k_rot[0]: _________ _________ _________ _________ _________ _________
k_rot[6]: _________ _________ _________ _________ _________ _________
k_rot[12]: _________ _________ _________ _________
k_rot_rems[0]: _________ _________ _________ _________ _________ _________
k_rot_rems[6]: _________ _________ _________ _________ _________ _________
k_rot_rems[12]: _________ _________ _________ _________
t0.scores[0]: ____________________
t0.score_rems[0]: ____________________
t0.argmax_idx[0]: ____________________
t0.clipped[0]: ____________________
t0.exp_u[0]: ____________________
t0.exp_v[0]: ____________________
t0.exp_vals[0]: ____________________
t0.exp_rems[0]: ____________________
t0.exp_sum[0]: ____________________
t0.probs[0]: ____________________
t0.prob_rems[0]: ____________________
t1.scores[0]: _________ _________
t1.score_rems[0]: _________ _________
t1.argmax_idx[0]: ____________________
t1.clipped[0]: _________ _________
t1.exp_u[0]: _________ _________
t1.exp_v[0]: _________ _________
t1.exp_vals[0]: _________ _________
t1.exp_rems[0]: _________ _________
t1.exp_sum[0]: ____________________
t1.probs[0]: _________ _________
t1.prob_rems[0]: _________ _________
att_out[0]: _________ _________ _________ _________ _________ _________
att_out[6]: _________ _________ _________ _________ _________ _________
att_out[12]: _________ _________ _________ _________
att_out_rems[0]: _________ _________ _________ _________ _________ _________
att_out_rems[6]: _________ _________ _________ _________ _________ _________
att_out_rems[12]: _________ _________ _________ _________
```

Annotation: ______________________________
