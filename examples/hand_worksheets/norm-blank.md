# Token 8 · layer 0 · norm · row 0

Round each raw sum and strike one digit. Add its skip input. Sum the eight magnitudes and select the first sufficient threshold on the card. Strike that many digits from each magnitude, restore its sign and clip to ±99. Rounding adds half a unit to the magnitude before striking digits and restoring the sign.

```text
Raw[0] -18 90 -201 194 -92 -164 34 -35
Skip[0] -20 7 -38 46 -17 -3 11 -7
```

## Return

```text
Residual = ______ ______ ______ ______ ______ ______ ______ ______
Magnitude sum = ______
Places = ______
Output = ______ ______ ______ ______ ______ ______ ______ ______
```
