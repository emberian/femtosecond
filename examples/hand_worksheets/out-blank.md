# Token 8 · layer 0 · out · row 0

Start each row at zero. Read each sign and add or subtract its input. Skip zeros. Copy the eight row totals and sum them down the column. Rounding adds half a unit to the magnitude before striking digits and restoring the sign.

```text
Input[0] 0 -1 9 2 -3 2 -12 13 -69 -52 2 23 -20 -4 10 0
Input[16] 5 -38 33 -34 0 73 0 -28 -6 -33 30 0 2 10 -30 -42
Input[32] -40 3 7 -11 0 0 0 -10
Row 0[0] + . + - . . + - - . - . . - . .
Row 0[16] + + + . . - . . + - . . - . + .
Row 0[32] . + - - - . + .
Row 1[0] . + . . - - + + - . . . . . . .
Row 1[16] + . - . . . . . - - + - . . . .
Row 1[32] . . . + + . . +
Row 2[0] + . + . + . + . . . - - + . + +
Row 2[16] . + . + . - . - . + - . . + + .
Row 2[32] - . . . - . - .
Row 3[0] . . + - - . . + . . . + . . - .
Row 3[16] . - . . . + . . + . + . - . - -
Row 3[32] + . - . + . + .
Row 4[0] + . . . . . . . - - - - . . + .
Row 4[16] - . . . - - - + . . . + . - . +
Row 4[32] + . . . . + . .
Row 5[0] . . - + + . + . . . + - - + . -
Row 5[16] + + - . . . . + . + . . . . . +
Row 5[32] - + . + + - - .
Row 6[0] . . - + . . + . - . - . + + - .
Row 6[16] . . . . . . . . . . - . . . . .
Row 6[32] - . . . . - . -
Row 7[0] . + + . - - + . . - - . + . . .
Row 7[16] . + . + . . . . . . . . . . + .
Row 7[32] - . . . - . - .
```

## Return

```text
Row sums = ______ ______ ______ ______ ______ ______ ______ ______
Column sum = ______
```
