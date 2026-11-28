# Token 8 · layer 0 · attention · row 0

Use the postcard for the two query-key dots. Subtract the self dot from the past dot, round and strike two digits, add 50, subtract the lag and clip to [1,99]. For each value pair use the postcard for past cents with past value and (100 minus past cents) with self value. Add, round and strike two digits. Rounding adds half a unit to the magnitude before striking digits and restoring the sign.

```text
Value[0] -1 -2 18 -8 4 8 -29 16
Lag[0] 1
Query[0] -3 -2 -6 -29 14 -36 31 -15
Key[0] -13 24 -24 -11 4 6 8 -21
Past key[0] 29 -2 21 -19 16 24 2 -3
Past value[0] 1 1 -4 17 -13 -8 14 8
```

## Return

```text
Self dot = ______
Past dot = ______
Past cents = ______
Output = ______ ______ ______ ______ ______ ______ ______ ______
```
