# Token 8 · layer 0 · gate · row 0

Add 24 to the first input and clip to [0,99]. Combine with the second input using the postcard, round and strike one digit, then clip to ±99. Rounding adds half a unit to the magnitude before striking digits and restoring the sign.

```text
First[0] -8 5 -21 15 16 -18 -12 -29
Second[0] -43 -18 8 6 -5 -7 8 16
```

## Return

```text
Output = ______ ______ ______ ______ ______ ______ ______ ______
```
