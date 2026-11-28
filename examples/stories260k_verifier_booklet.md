# The verifier's desk · stories260K

**Statement** Token IDs in order __________  Claimed final raw logits, page(s) __________

**Supplies** Six-digit place-value columns on paper, a ten-sided die marked 0–9, scratch paper, a pencil or abacus, the official quantized weight book, and the crowd's first-message packet. One d10 suffices. The book has 264,128 signed entries. The worked example uses token IDs 1 and 42. A fresh session needs fresh rolls.

### Before you roll

1. Read the model header. For this edition d=64, h=172, L=5, H=8, KV heads=4, head size=8, vocabulary=512 and context capacity=512. The classifier reuses the embedding book. The attention scale is 354, the RMS epsilon is 640 and the RMS numerator is 64,000,000,000,000.
2. Write down the claimed 512 raw integers, in vocabulary order. Take custody of the entire packet including the three-column multiplicity sheet. Have the crowd write its counts **before** it sees any dice. For two tokens the counts sum to 7,360. Keep the public table at the back of this booklet separate from their counts.
3. Check the page shapes. There are two embedding rows, two cosine and two sine rows, five layer bundles, a final gain and a last-position norm and classifier. A layer has two gain vectors, two sets of norm responses, seven projections, eight attention heads and 344 SwiGLU responses. A projection's partials are ordered token, output, dyadic block, then decimal place from 0 through 5. The two-token packet contains 39,072 partials. An altered page ends the session.
4. Keep one list of weight claims with columns **tensor / point / value**. Do not consult your weight book until the final roll. The crowd can use its own copy to answer.

**Packet key for the numerical example.** All arrays run left to right from index zero. Within a layer, `ga,gf` are the two copied gains and `a,f` are the token-ordered norm rows. A norm row reads `g,y,r` for gain factor, quotient vector and remainder vector. The `dense` sequence is Q, K, V, O, W1, W3, W2. Each gives `block_log,partials,out,rem`. The block exponent fixes the number of channel bits inside a block. The classifier's `rem` is empty. A head writes its rotated words and remainders as `q,qr,k,kr`, then its causal rows and its output and remainders. Within a causal row `sr,pr` are score and probability remainders. Each SwiGLU cell writes `s,sr,g,gr` for SiLU and gated quotients and remainders. At the end `gain,last,cls` are the final copied gain, norm response and raw projection.

### Field card

A scalar on a proof sheet is three integers (a,b,c), each between 0 and 999982. Integers on the ordinary worksheet pages retain their signs and decimal place values. For a roll, write six ordered digits, including leading zeros. Cross out any group from 999983 to 999999 and repeat **that group**. Three accepted groups give one scalar. Log every attempt. For β only, also redraw the whole triple if it is the negative of a public table key.

For a base product, separate the last six digits. Add 17 times the prefix to the suffix. Repeat until one subtraction of 999983, if needed, brings the result into range. For subtraction, add the prime when negative.

| Multiplicands | Temporary cells | Product, component by component |
|---|---|---|
| (a,b,c) times (d,e,f) | s=bf+ce, t=cf | ad+s, ae+bd+s+t, af+be+cd+t |

To fold two cells at r, write **left + r(right−left)**. To evaluate a table at a list of coordinates, fold adjacent pairs at its first coordinate, fold the new pairs at the second, and continue. Pad each axis up to a power of two with zeros. To obtain a Boolean basis on one axis, start with 1. For each coordinate r split each old u into u−ur on the zero side and ur on the one side. The first coordinate corresponds to the units bit of an index.

### Integer stage sheet · repeat for every layer

| Read | Enter or check |
|---|---|
| x and attention gain | Check x between −500000 and 500000 and the gain between −9999 and 9999. Form M=640+Σx². Verify G²M≤64·10¹²<(G+1)²M and 0≤G≤316227. For each i check xᵢ G gainᵢ+500000=1000000yᵢ+rᵢ. |
| Q, K, V | Run the projection sheet for dimensions (out,in)=(64,64),(32,64),(32,64). Use these rounded outputs as head inputs. |
| RoPE | Head j uses KV head floor(j/2). At position t and each coordinate pair (a,b), check the rounded outputs of ac−bs and as+bc using that position's cosine c and sine s. Divisor 1000. |
| Masked scores | Only keys 0 through t appear. Multiply the integer dot of rotated query and key by 354. Check division by 1000000. The claimed maximizing index must be the first with that score. |
| Exponential and probabilities | For every distance max−score enforce the postcard card below. Sum all E values to S>0. Check 1000E+floor(S/2)=PS+r, 0≤P≤1000 and 0≤r<S. |
| Value mix and residual | Check the rounded weighted value sum at divisor 1000. Concatenate heads in order, run the (64,64) output projection, add its output to x and range-check. |
| FFN | Repeat the norm sheet on the residual. Use the (172,64) W1 and W3 projections. For each W1 result h₁, use its absolute value as the postcard distance. Take N=10000h₁ for h₁≥0, otherwise N=Eh₁. Check the rounded division N/(10000+E), multiply that result by h₃ and check the rounded division by 1000. |
| Next layer | Run the (64,172) W2 projection, add its output to the first residual, range-check, and carry that result forward. |

Every rounded division means **numerator + floor(divisor/2) = divisor × quotient + remainder**, with 0≤remainder<divisor. Use the bounded signed interval for every activation and every score. For the last token after layer five, perform the final norm and a (512,64) projection. Match its **unrounded** products to the announced integers.

**Two-digit carry scratch.** Multiply magnitudes, restore the sign, and preserve the leading carry. In each base-100 column copy a,b,old,in,low,out. Every cell must lie in 00–99. Check a×b+old+in=low+100×out, move out one column left, and start the next product only after recording it.

| a | b | old | in | low | out |
|---|---|---|---|---|---|
| 99 | 99 | 99 | 99 | 99 | 99 |
| ___ | ___ | ___ | ___ | ___ | ___ |

### Address card

Columns vary fastest. Each tensor's padded length is the product of its padded axes. To lift a point, append the bits of offset divided by padded length, least significant first, stopping at 19 total coordinates. For W1 and W3, pad the output rows to 256. For W2, pad the input stride to 256. The embedding and tied classifier start at zero. Fill every unused book slot with an implicit zero.

| Layer | Att gain | Wq | Wk | Wv | Wo | FFN gain | W1 | W3 | W2 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| 0 | 344064 | 278528 | 319488 | 321536 | 282624 | 344128 | 32768 | 49152 | 65536 |
| 1 | 344192 | 286720 | 323584 | 325632 | 290816 | 344256 | 81920 | 98304 | 114688 |
| 2 | 344320 | 294912 | 327680 | 329728 | 299008 | 344384 | 131072 | 147456 | 163840 |
| 3 | 344448 | 303104 | 331776 | 333824 | 307200 | 344512 | 180224 | 196608 | 212992 |
| 4 | 344576 | 311296 | 335872 | 337920 | 315392 | 344640 | 229376 | 245760 | 262144 |

Final gain offset 344704, cosine 339968, sine 342016. Both frequency tables have 512 rows of four integers.

**Signed decimal scratch.** Start with the magnitude and incoming carry zero. Read ordinary digits from right to left. An up arrow carries one to the next place. After six places the carry must be zero. Reverse each output sign for a negative input.

| Incoming carry / printed digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1 | 2 | 3 | 4 | 5 | −4↑ | −3↑ | −2↑ | −1↑ |
| 1 | 1 | 2 | 3 | 4 | 5 | −4↑ | −3↑ | −2↑ | −1↑ | 0↑ |

### Projection sheet

1. For a copied embedding, gain or frequency row, roll its column point and evaluate the supplied row. Append the Boolean row index and the tensor's high book bits. File this point and value. The order in the example is embeddings, cosine rows, sine rows, then both gains for a layer before its projections. The final gain comes before the classifier.
2. Read the block size 2^block_log. All worked matrices use one block per row. Expand |x| from the units place: use the units digit if ≤5, otherwise subtract ten from it and carry one to the next place. Restore the sign of x to each of the six digits. For instance 768 has finished digits −2,−3,−2,1,0,0. For each reported partial C require |C|≤249995. Multiply by its decimal place value, sum across bits and blocks, and check the exact output and remainder. Use zero padding for the two unused digit slots, channels and tokens.
3. Roll coordinates for **decimal place, token, output channel, block**, in that order. Evaluate the submitted C table at these points. This is the first running sum. For each input channel j, evaluate its signed decimal digits at the place and token points to obtain Xdigit[j].
4. For each input-channel bit, receive **all three** quadratic coefficients A₀,A₁,A₂. Put A₃=0 on your sheet. A book requiring subblocks uses a fourth coefficient in the high block-index rounds. Check 2A₀+A₁+A₂+A₃ equals the running sum. Then roll r and set the new sum to ((A₃r+A₂)r+A₁)r+A₀. Save r in order, low bit first.
5. Receive w. Check the ending sum equals w × Xdigit(r) × eq(block point, high channel coordinates). For two arbitrary points evaluate eq as the product of (1−x)+(2x−1)y per coordinate. File w at the point channel coordinates followed by output coordinates and high tensor bits.

| Step | Running sum before | A₀ | A₁ | A₂ | A₃ | Endpoint sum OK | Fresh die groups | New sum |
|---|---|---|---|---|---|---|---|---|
| ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ | ___ |

The first worked projection starts at (713700,103706,836938). Its coefficients are (449023,579987,124635), (74304,373470,910353), (741333,570228,677298). The example roll (601478,718474,411695) gives (782184,500298,865602).

### Postcard, lookup tree and terminal

For a distance below 10000, check distance=100u+v. Read the crowd's claimed hi and lo values, and check hi×lo+5000=10000E+r. For a clipped distance require u=v=E=r=0. In both cases form four lookup keys from the two digits and their two table values. With h₁<0 the sign changes the SiLU numerator only.

For each chunk roll β. Write (1,β+key) for query leaves and (−count,β+key) for each public row. Pad with (0,1). The key triples are (0,j,0), (1,j,hi[j]), (2,j,lo[j]). Receive the root. Reject on a nonzero numerator or zero denominator. At depth i:

1. Roll a. The starting sum is P+aD. Play i cubic rounds with all four coefficients using the projection sheet's endpoint rule. At depth zero there are no polynomial rows.
2. Receive P₀,D₀,P₁,D₁. Check the ending sum equals eq(previous point,r) × (P₀D₁+P₁D₀+aD₀D₁). At depth zero the empty product is 1.
3. Roll t. Fold P₀,P₁ and D₀,D₁ separately at t. Write the new point as t followed by the i round coordinates. Continue. After the last depth, fold the **actual packet leaves** at this point and match both results. For the two-token edition there are 8,192 padded leaves and 13 depths.

**Final book pass.** Check that 53 weight claims are on file for this edition. Roll γ. Combine the listed values with powers starting at 1. Play 19 quadratic rounds, using only three coefficients. At the resulting r*, combine eq(claim point,r*) with the same powers to get K. Open the weight book and visit every real entry in order, checking |w|≤9999. For each projection matrix, sum the absolute weights per declared block per row and reject a sum over 49999. When several block sizes occur for a tensor, check the widest. Include the implicit zeros prescribed by each stride. Keep a left value at each unfinished height, fold when the right sibling finishes, and carry the result upward. The last value is W*. Accept only when W*×K equals the last running sum. The practice run ends with W*=(167953,323091,457142), K=(424695,139664,173778), and product (439929,852486,776375).

### Model table and multiplicity card

Copy each row's three counts before rolling. The counts printed here belong to the worked two-token packet only. Use the blank columns for a live session. Ordering inside the packet is all 100 digit rows, then all 100 hi rows, then all 100 lo rows. The table values are fixed across prompts.

| j | hi | lo | Worked counts (digit, hi, lo) | Live digit | Live hi | Live lo |
|---:|---:|---:|---|---|---|---|
| 0 | 10000 | 10000 | 362, 256, 106 | ______ | ______ | ______ |
| 1 | 9048 | 9990 | 197, 177, 20 | ______ | ______ | ______ |
| 2 | 8187 | 9980 | 200, 180, 20 | ______ | ______ | ______ |
| 3 | 7408 | 9970 | 172, 156, 16 | ______ | ______ | ______ |
| 4 | 6703 | 9960 | 150, 129, 21 | ______ | ______ | ______ |
| 5 | 6065 | 9950 | 164, 149, 15 | ______ | ______ | ______ |
| 6 | 5488 | 9940 | 151, 129, 22 | ______ | ______ | ______ |
| 7 | 4966 | 9930 | 134, 118, 16 | ______ | ______ | ______ |
| 8 | 4493 | 9920 | 100, 80, 20 | ______ | ______ | ______ |
| 9 | 4066 | 9910 | 104, 82, 22 | ______ | ______ | ______ |
| 10 | 3679 | 9900 | 99, 81, 18 | ______ | ______ | ______ |
| 11 | 3329 | 9891 | 76, 55, 21 | ______ | ______ | ______ |
| 12 | 3012 | 9881 | 48, 30, 18 | ______ | ______ | ______ |
| 13 | 2725 | 9871 | 55, 30, 25 | ______ | ______ | ______ |
| 14 | 2466 | 9861 | 35, 25, 10 | ______ | ______ | ______ |
| 15 | 2231 | 9851 | 41, 25, 16 | ______ | ______ | ______ |
| 16 | 2019 | 9841 | 44, 27, 17 | ______ | ______ | ______ |
| 17 | 1827 | 9831 | 30, 17, 13 | ______ | ______ | ______ |
| 18 | 1653 | 9822 | 27, 14, 13 | ______ | ______ | ______ |
| 19 | 1496 | 9812 | 37, 16, 21 | ______ | ______ | ______ |
| 20 | 1353 | 9802 | 27, 14, 13 | ______ | ______ | ______ |
| 21 | 1225 | 9792 | 27, 8, 19 | ______ | ______ | ______ |
| 22 | 1108 | 9782 | 20, 3, 17 | ______ | ______ | ______ |
| 23 | 1003 | 9773 | 22, 7, 15 | ______ | ______ | ______ |
| 24 | 907 | 9763 | 20, 4, 16 | ______ | ______ | ______ |
| 25 | 821 | 9753 | 29, 3, 26 | ______ | ______ | ______ |
| 26 | 743 | 9743 | 22, 6, 16 | ______ | ______ | ______ |
| 27 | 672 | 9734 | 22, 1, 21 | ______ | ______ | ______ |
| 28 | 608 | 9724 | 10, 0, 10 | ______ | ______ | ______ |
| 29 | 550 | 9714 | 30, 3, 27 | ______ | ______ | ______ |
| 30 | 498 | 9704 | 18, 2, 16 | ______ | ______ | ______ |
| 31 | 450 | 9695 | 24, 0, 24 | ______ | ______ | ______ |
| 32 | 408 | 9685 | 20, 2, 18 | ______ | ______ | ______ |
| 33 | 369 | 9675 | 26, 0, 26 | ______ | ______ | ______ |
| 34 | 334 | 9666 | 32, 2, 30 | ______ | ______ | ______ |
| 35 | 302 | 9656 | 16, 1, 15 | ______ | ______ | ______ |
| 36 | 273 | 9646 | 14, 0, 14 | ______ | ______ | ______ |
| 37 | 247 | 9637 | 18, 1, 17 | ______ | ______ | ______ |
| 38 | 224 | 9627 | 24, 1, 23 | ______ | ______ | ______ |
| 39 | 202 | 9618 | 14, 0, 14 | ______ | ______ | ______ |
| 40 | 183 | 9608 | 21, 0, 21 | ______ | ______ | ______ |
| 41 | 166 | 9598 | 22, 0, 22 | ______ | ______ | ______ |
| 42 | 150 | 9589 | 17, 1, 16 | ______ | ______ | ______ |
| 43 | 136 | 9579 | 11, 0, 11 | ______ | ______ | ______ |
| 44 | 123 | 9570 | 25, 0, 25 | ______ | ______ | ______ |
| 45 | 111 | 9560 | 11, 1, 10 | ______ | ______ | ______ |
| 46 | 101 | 9550 | 18, 0, 18 | ______ | ______ | ______ |
| 47 | 91 | 9541 | 23, 1, 22 | ______ | ______ | ______ |
| 48 | 82 | 9531 | 17, 0, 17 | ______ | ______ | ______ |
| 49 | 74 | 9522 | 24, 0, 24 | ______ | ______ | ______ |
| 50 | 67 | 9512 | 25, 0, 25 | ______ | ______ | ______ |
| 51 | 61 | 9503 | 8, 0, 8 | ______ | ______ | ______ |
| 52 | 55 | 9493 | 18, 0, 18 | ______ | ______ | ______ |
| 53 | 50 | 9484 | 21, 0, 21 | ______ | ______ | ______ |
| 54 | 45 | 9474 | 21, 1, 20 | ______ | ______ | ______ |
| 55 | 41 | 9465 | 17, 0, 17 | ______ | ______ | ______ |
| 56 | 37 | 9455 | 18, 0, 18 | ______ | ______ | ______ |
| 57 | 33 | 9446 | 16, 0, 16 | ______ | ______ | ______ |
| 58 | 30 | 9436 | 20, 0, 20 | ______ | ______ | ______ |
| 59 | 27 | 9427 | 14, 0, 14 | ______ | ______ | ______ |
| 60 | 25 | 9418 | 15, 0, 15 | ______ | ______ | ______ |
| 61 | 22 | 9408 | 23, 0, 23 | ______ | ______ | ______ |
| 62 | 20 | 9399 | 14, 0, 14 | ______ | ______ | ______ |
| 63 | 18 | 9389 | 20, 1, 19 | ______ | ______ | ______ |
| 64 | 17 | 9380 | 14, 0, 14 | ______ | ______ | ______ |
| 65 | 15 | 9371 | 19, 0, 19 | ______ | ______ | ______ |
| 66 | 14 | 9361 | 15, 0, 15 | ______ | ______ | ______ |
| 67 | 12 | 9352 | 19, 0, 19 | ______ | ______ | ______ |
| 68 | 11 | 9343 | 15, 0, 15 | ______ | ______ | ______ |
| 69 | 10 | 9333 | 8, 0, 8 | ______ | ______ | ______ |
| 70 | 9 | 9324 | 21, 0, 21 | ______ | ______ | ______ |
| 71 | 8 | 9315 | 20, 0, 20 | ______ | ______ | ______ |
| 72 | 7 | 9305 | 11, 0, 11 | ______ | ______ | ______ |
| 73 | 7 | 9296 | 16, 0, 16 | ______ | ______ | ______ |
| 74 | 6 | 9287 | 19, 0, 19 | ______ | ______ | ______ |
| 75 | 6 | 9277 | 15, 0, 15 | ______ | ______ | ______ |
| 76 | 5 | 9268 | 15, 0, 15 | ______ | ______ | ______ |
| 77 | 5 | 9259 | 13, 0, 13 | ______ | ______ | ______ |
| 78 | 4 | 9250 | 16, 0, 16 | ______ | ______ | ______ |
| 79 | 4 | 9240 | 20, 0, 20 | ______ | ______ | ______ |
| 80 | 3 | 9231 | 11, 0, 11 | ______ | ______ | ______ |
| 81 | 3 | 9222 | 18, 1, 17 | ______ | ______ | ______ |
| 82 | 3 | 9213 | 27, 0, 27 | ______ | ______ | ______ |
| 83 | 2 | 9204 | 13, 0, 13 | ______ | ______ | ______ |
| 84 | 2 | 9194 | 12, 0, 12 | ______ | ______ | ______ |
| 85 | 2 | 9185 | 14, 0, 14 | ______ | ______ | ______ |
| 86 | 2 | 9176 | 11, 0, 11 | ______ | ______ | ______ |
| 87 | 2 | 9167 | 19, 0, 19 | ______ | ______ | ______ |
| 88 | 2 | 9158 | 14, 0, 14 | ______ | ______ | ______ |
| 89 | 1 | 9148 | 13, 0, 13 | ______ | ______ | ______ |
| 90 | 1 | 9139 | 17, 0, 17 | ______ | ______ | ______ |
| 91 | 1 | 9130 | 19, 0, 19 | ______ | ______ | ______ |
| 92 | 1 | 9121 | 15, 0, 15 | ______ | ______ | ______ |
| 93 | 1 | 9112 | 11, 0, 11 | ______ | ______ | ______ |
| 94 | 1 | 9103 | 12, 0, 12 | ______ | ______ | ______ |
| 95 | 1 | 9094 | 24, 0, 24 | ______ | ______ | ______ |
| 96 | 1 | 9085 | 21, 0, 21 | ______ | ______ | ______ |
| 97 | 1 | 9076 | 17, 0, 17 | ______ | ______ | ______ |
| 98 | 1 | 9066 | 14, 0, 14 | ______ | ______ | ______ |
| 99 | 1 | 9057 | 22, 0, 22 | ______ | ______ | ______ |
