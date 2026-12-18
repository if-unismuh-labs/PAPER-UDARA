# Kutipan input evaluasi PM2.5 (rev08)

Sumber: `paper/01_IEEE_Paper_PM25_rev08_Research_Method_Equations.docx` (Bab III bagian D–F dan kerangka Bab IV); LaTeX: `paper/rumus_bab3_rev08.tex`.
Persamaan ditulis dua kali: LaTeX sumber yang membangkitkan OMML Word, dan MathML yang diturunkan langsung dari OMML dokumen dengan OMML2MML.XSL Office (simbol dan subskrip apa adanya). Nomor persamaan sama dengan naskah. Dokumen Word hanya dibaca.

## Bab III

### D. Outage Simulation and Temporal Data Partitioning

Each experimental unit is an outage block at one target station. Consider a local episode whose peak occurs at 14:00 GMT. For a 12-h block with the peak in the central position, we hide all measurements at that station from 08:00 to 19:00, reconstruct these 12 h with the information allowed for each method, and compare the reconstruction with the hidden observations, which are stored separately as the reference.

We split the data by GMT year into training (2016–2022), validation (2023), and test (2024–2025) sets. Episodes, blocks, and their edge hours were formed within each split, so no block or edge hour crosses a split boundary. Model settings will be tuned on the validation year, and the test years will be evaluated once with frozen settings. Spatial leakage needs similar care. Distance-matching cross-validation was proposed so that test-to-training distances during validation resemble those of the intended prediction task [31], [32]; in our design, the temporal split, the joint masking of collocated POCs, and the removal of neighbor relations between co-located sites address the analogous risk for neighbor features.

Blocks last L = 6, 12, or 24 h and always contain the episode peak. Block k starts at τk and places the peak at index ⌊fL⌋, counting from zero:

**Persamaan (10)** `blok`

```latex
\mathcal{B}_{k}=\left\{\tau_{k},\tau_{k}+1,\ldots,\tau_{k}+L-1\right\},\qquad \tau_{k}=t_{p}-\left\lfloor fL\right\rfloor,\quad f\in\left\{0.75,0.50,0.25\right\}
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>=</mo><mfenced open="{" close="}" separators=""><mrow><msub><mrow><mi>τ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>,</mo><msub><mrow><mi>τ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>+</mo><mn>1</mn><mo>,</mo><mo>…</mo><mo>,</mo><msub><mrow><mi>τ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>+</mo><mi>L</mi><mo>−</mo><mn>1</mn></mrow></mfenced><mo>,</mo><mtext> </mtext><mtext> </mtext><msub><mrow><mi>τ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>=</mo><msub><mrow><mi>t</mi></mrow><mrow><mi>p</mi></mrow></msub><mo>−</mo><mfenced open="⌊" close="⌋" separators=""><mrow><mi>f</mi><mi>L</mi></mrow></mfenced><mo>,</mo><mtext> </mtext><mi>f</mi><mo>∈</mo><mfenced open="{" close="}" separators=""><mrow><mn>0.75,0.50,0.25</mn></mrow></mfenced><mo>#</mo><mfenced separators="|"><mrow><mn>10</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

where f = 0.75 places the peak late in the block, so the outage covers mainly the rising limb, f = 0.50 places it centrally, and f = 0.25 places it early, so the outage covers mainly the falling limb. For L = 6, 12, and 24 h, the peak falls at block hours 5, 10, and 19 in the late position, 4, 7, and 13 in the central position, and 2, 4, and 7 in the early position. These block lengths follow the range used in prior PM2.5 studies [4], [13]. A block is eligible only if the target is valid in every block hour and in the two edge hours, and at least three neighbors are valid in every block hour:

**Persamaan (11)** `kelayakan_blok`

```latex
\prod_{t=\tau_{k}-1}^{\tau_{k}+L}o_{s,t}=1\quad\text{and}\quad \min_{t\in\mathcal{B}_{k}}\sum_{j\in\mathcal{N}_{r}(s)}o_{j,t}\geq 3
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><mrow><munderover><mo stretchy="true">∏</mo><mrow><mi>t</mi><mo>=</mo><msub><mrow><mi>τ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>−</mo><mn>1</mn></mrow><mrow><msub><mrow><mi>τ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>+</mo><mi>L</mi></mrow></munderover><mrow/></mrow><msub><mrow><mi>o</mi></mrow><mrow><mi>s</mi><mo>,</mo><mi>t</mi></mrow></msub><mo>=</mo><mn>1</mn><mtext> </mtext><mtext>a</mtext><mtext>n</mtext><mtext>d</mtext><mtext> </mtext><munder><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi></mrow><mrow><mi>t</mi><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></munder><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>j</mi><mo>∈</mo><msub><mrow><mi>𝒩</mi></mrow><mrow><mi>r</mi></mrow></msub><mo>(</mo><mi>s</mi><mo>)</mo></mrow></munder><mrow/></mrow><msub><mrow><mi>o</mi></mrow><mrow><mi>j</mi><mo>,</mo><mi>t</mi></mrow></msub><mo>≥</mo><mn>3</mn><mo>#</mo><mfenced separators="|"><mrow><mn>11</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

An episode therefore does not automatically supply all nine combinations of length and position. All POCs at the target site are masked together, so a collocated instrument cannot act as a neighbor. Temporal features will be computed after masking, so hidden values cannot enter through lags, moving averages, or other aggregates. Observations after the block remain available, because the task is retrospective reconstruction. The eligibility rule guarantees only one valid edge hour on each side. [If a model uses a longer context, state whether blocks with incomplete context are dropped or the missing context is handled inside the model; dropping them would shrink the common sample.]

In the training years, 363 of the 898 target stations provided at least one eligible local or regional block with r = 50 km. The 4,570 local episodes with eligible blocks yielded 38,150 blocks, and the 6,027 regional episodes yielded 51,251. The median episode supplied all nine blocks, which overlap because they share the peak hour. Across episodes at the same station, 31,439 of these 89,401 blocks overlapped a block from another episode, and 560 were identical to one. A block enters the main peak-recovery sample only if no valid hour in the symmetric difference between the episode and the block reaches the peak value:

**Persamaan (12)** `sampel_utama_puncak`

```latex
\xi_{k}=\mathbf{1}\left[x_{s,t}<x_{s,t_{p}}\quad\forall t\in\left(\left[a_{e},b_{e}\right]\triangle\mathcal{B}_{k}\right)\text{ with }o_{s,t}=1\right]
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msub><mrow><mi>ξ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>=</mo><mn>1</mn><mfenced open="[" close="]" separators=""><mrow><msub><mrow><mi>x</mi></mrow><mrow><mi>s</mi><mo>,</mo><mi>t</mi></mrow></msub><mo>&lt;</mo><msub><mrow><mi>x</mi></mrow><mrow><mi>s</mi><mo>,</mo><msub><mrow><mi>t</mi></mrow><mrow><mi>p</mi></mrow></msub></mrow></msub><mtext> </mtext><mo>∀</mo><mi>t</mi><mo>∈</mo><mfenced separators=""><mrow><mfenced open="[" close="]" separators=""><mrow><msub><mrow><mi>a</mi></mrow><mrow><mi>e</mi></mrow></msub><mo>,</mo><msub><mrow><mi>b</mi></mrow><mrow><mi>e</mi></mrow></msub></mrow></mfenced><mo>△</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></mfenced><mtext> with </mtext><msub><mrow><mi>o</mi></mrow><mrow><mi>s</mi><mo>,</mo><mi>t</mi></mrow></msub><mo>=</mo><mn>1</mn></mrow></mfenced><mo>#</mo><mfenced separators="|"><mrow><mn>12</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

The symmetric difference △ covers two cases. Hours of episode e outside the block would leave an equal maximum observable, and hours inside the block but outside episode e may carry a higher value, which would replace the target peak. Of the 89,401 training entries with r = 50 km, 687 fail for the first reason, 4,720 for the second, and 28 for both, so the rule removes 5,379 entries (6.0%), including 3,418 of the 28,080 24-h entries. Of the 4,469 entries with a higher value inside the block, 2,385 contain the peak of another, higher episode at the same station; the rest contain a short spike that does not form an episode or part of another episode whose peak lies outside the block. The rule leaves 84,022 entries (36,192 local and 47,830 regional), each on a distinct physical block; in 2023 it leaves 22,272 of 23,632 entries. A perfect-reconstruction test, in which ŷt = yt in every block hour and the earliest-maximum rule is applied to both series, returned zero peak bias, zero absolute peak magnitude error, and zero peak timing error for every retained entry in both periods and both radii. Under the same test, 4,469 excluded training entries returned a nonzero bias. For a sensitivity analysis, we also store the maximum observed value of each block and its earliest hour.

Control blocks measure false alarms. For each target station, calendar month, block length, and radius, we drew one control block at random with a fixed seed among the start hours that satisfy the eligibility rule (11), have no observed hour at or above θ in the block, and have no hour of a target episode within 24 h of the block. This gave 60,805 control blocks with r = 50 km and 100,600 with r = 100 km in the training years, and 12,619 and 20,833 in 2023. All methods are evaluated on the same block identifiers, so configurations A and B share targets, blocks, and reference values. We therefore report scenario entries, unique physical blocks, and unique episodes separately.

### E. Reconstruction Models and Baselines

Table II lists the information available to each method. For each masked hour, configuration A uses a target feature vector 𝐡t and configuration B adds a neighbor feature vector 𝐠t:

**Persamaan (13)** `konfigurasi_ab`

```latex
\hat{y}_{t}^{A}=F_{A}\left(\mathbf{h}_{t}\right),\qquad \hat{y}_{t}^{B}=F_{B}\left(\mathbf{h}_{t},\mathbf{g}_{t}\right),\qquad t\in\mathcal{B}_{k}
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msubsup><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>t</mi></mrow><mrow><mi>A</mi></mrow></msubsup><mo>=</mo><msub><mrow><mi>F</mi></mrow><mrow><mi>A</mi></mrow></msub><mfenced separators=""><mrow><msub><mrow><mi>𝐡</mi></mrow><mrow><mi>t</mi></mrow></msub></mrow></mfenced><mo>,</mo><mtext> </mtext><mtext> </mtext><msubsup><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>t</mi></mrow><mrow><mi>B</mi></mrow></msubsup><mo>=</mo><msub><mrow><mi>F</mi></mrow><mrow><mi>B</mi></mrow></msub><mfenced separators=""><mrow><msub><mrow><mi>𝐡</mi></mrow><mrow><mi>t</mi></mrow></msub><mo>,</mo><msub><mrow><mi>𝐠</mi></mrow><mrow><mi>t</mi></mrow></msub></mrow></mfenced><mo>,</mo><mtext> </mtext><mtext> </mtext><mi>t</mi><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>#</mo><mfenced separators="|"><mrow><mn>13</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

where FA and FB are the same algorithm fitted separately. The vector 𝐡t holds target-station information outside the block: the values before and after the block, the position of hour t relative to the block edges, and the hour of day, day of week, and season. The vector 𝐠t holds the concurrent values of neighbors within r, their change relative to the block edges, their distances, and the number of neighbors available. [Fix the exact lags, neighbor ordering, and aggregation before training.] Within each algorithm, A and B will use the same blocks, training data, tuning budget, and random seeds, so the A–B difference isolates the contribution of neighbor features.

The five learners span linear, tree-ensemble, and neural models: ridge regression, random forest, XGBoost, LightGBM, and a multilayer perceptron (MLP). XGBoost performed better than several deep tabular models on the datasets used to propose those models and required much less tuning [33], and a recent survey concluded that tree-based methods remain strong baselines in low-dimensional and small-data settings [34]. Ridge regression shows how much of the reconstruction a linear combination of the inputs can explain, and the MLP tests whether a neural learner gains more from neighbor features than the tree ensembles. Hyperparameters will be tuned on the 2023 validation blocks with the same budget for A and B. [Insert search spaces, budget, and MLP architecture.]

Two baselines need no training. Linear interpolation draws a straight line between the two valid edge hours of the block and uses no neighbor data. IDW estimates each hidden hour from the neighbors that are valid at that hour:

**Persamaan (14)** `idw`

```latex
\hat{y}_{t}^{\mathrm{IDW}}=\frac{\sum_{j\in\mathcal{N}_{r,t}(s)}D_{sj}^{-\beta}\,x_{j,t}}{\sum_{j\in\mathcal{N}_{r,t}(s)}D_{sj}^{-\beta}},\qquad \mathcal{N}_{r,t}(s)=\left\{j\in\mathcal{N}_{r}(s):o_{j,t}=1\right\}
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msubsup><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>t</mi></mrow><mrow><mi mathvariant="normal">I</mi><mi mathvariant="normal">D</mi><mi mathvariant="normal">W</mi></mrow></msubsup><mo>=</mo><mfrac><mrow><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>j</mi><mo>∈</mo><msub><mrow><mi>𝒩</mi></mrow><mrow><mi>r</mi><mo>,</mo><mi>t</mi></mrow></msub><mo>(</mo><mi>s</mi><mo>)</mo></mrow></munder><mrow/></mrow><msubsup><mrow><mi>D</mi></mrow><mrow><mi>s</mi><mi>j</mi></mrow><mrow><mo>−</mo><mi>β</mi></mrow></msubsup><msub><mrow><mi>x</mi></mrow><mrow><mi>j</mi><mo>,</mo><mi>t</mi></mrow></msub></mrow><mrow><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>j</mi><mo>∈</mo><msub><mrow><mi>𝒩</mi></mrow><mrow><mi>r</mi><mo>,</mo><mi>t</mi></mrow></msub><mo>(</mo><mi>s</mi><mo>)</mo></mrow></munder><mrow/></mrow><msubsup><mrow><mi>D</mi></mrow><mrow><mi>s</mi><mi>j</mi></mrow><mrow><mo>−</mo><mi>β</mi></mrow></msubsup></mrow></mfrac><mo>,</mo><mtext> </mtext><mtext> </mtext><msub><mrow><mi>𝒩</mi></mrow><mrow><mi>r</mi><mo>,</mo><mi>t</mi></mrow></msub><mo>(</mo><mi>s</mi><mo>)</mo><mo>=</mo><mfenced open="{" close="}" separators=""><mrow><mi>j</mi><mo>∈</mo><msub><mrow><mi>𝒩</mi></mrow><mrow><mi>r</mi></mrow></msub><mo>(</mo><mi>s</mi><mo>)</mo><mo>:</mo><msub><mrow><mi>o</mi></mrow><mrow><mi>j</mi><mo>,</mo><mi>t</mi></mrow></msub><mo>=</mo><mn>1</mn></mrow></mfenced><mo>#</mo><mfenced separators="|"><mrow><mn>14</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

where the distance power is β = 2 in the main analysis; an edge-corrected IDW variant would be reported only as a sensitivity option if it is run. The A–B difference estimates the incremental value of neighbor features for each algorithm, following the paired logic used for meteorological inputs [16] and for graph-based network correction of ozone [5]. Using values both before and after the outage block is consistent with bidirectional and past–future designs [14], [15].

TABLE II

Models and Available Information

| Method | Role | Target values outside block | Hour position and calendar features | Neighbor values during block | Fitted on 2016–2022 |
|---|---|---|---|---|---|
| Linear interpolation | Temporal baseline | Edge hours only | No | No | No |
| IDW | Spatial baseline (β = 2) | No | No | Yes | No |
| Ridge regression | Linear learner; A and B | Yes | Yes | B only | Yes |
| Random forest | Bagged trees; A and B | Yes | Yes | B only | Yes |
| XGBoost | Boosted trees; A and B | Yes | Yes | B only | Yes |
| LightGBM | Boosted trees; A and B | Yes | Yes | B only | Yes |
| MLP | Neural network; A and B | Yes | Yes | B only | Yes |

Configurations A and B differ only in the neighbor features. The five learners are tuned on 2023 validation blocks; linear interpolation has no fitted parameters, and IDW has only the distance power.

### F. Evaluation Metrics and Statistical Analysis

Equations (1)–(12) and (22) are implemented in the processing code, and (15)–(18) passed the perfect-reconstruction test in Section III-D; (13), (14), (19)–(21), and (23) define the evaluation that will run after training. Evaluation moves from hourly values to the peak. Hourly errors use all eligible blocks, with each unique physical block counted once (89,121 in the training years with r = 50 km). For block k with observed values yt and reconstructed values ŷt (µg/m³), the hourly errors are

**Persamaan (15)** `mae_rmse`

```latex
\mathrm{MAE}_{k}=\frac{1}{L}\sum_{t\in\mathcal{B}_{k}}\left|\hat{y}_{t}-y_{t}\right|,\qquad \mathrm{RMSE}_{k}=\sqrt{\frac{1}{L}\sum_{t\in\mathcal{B}_{k}}\left(\hat{y}_{t}-y_{t}\right)^{2}}
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msub><mrow><mi mathvariant="normal">M</mi><mi mathvariant="normal">A</mi><mi mathvariant="normal">E</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mi>L</mi></mrow></mfrac><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>t</mi><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></munder><mrow/></mrow><mfenced open="|" close="|" separators=""><mrow><msub><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>t</mi></mrow></msub><mo>−</mo><msub><mrow><mi>y</mi></mrow><mrow><mi>t</mi></mrow></msub></mrow></mfenced><mo>,</mo><mtext> </mtext><mtext> </mtext><msub><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi><mi mathvariant="normal">E</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>=</mo><msqrt><mfrac><mrow><mn>1</mn></mrow><mrow><mi>L</mi></mrow></mfrac><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>t</mi><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></munder><mrow/></mrow><msup><mrow><mfenced separators=""><mrow><msub><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>t</mi></mrow></msub><mo>−</mo><msub><mrow><mi>y</mi></mrow><mrow><mi>t</mi></mrow></msub></mrow></mfenced></mrow><mrow><mn>2</mn></mrow></msup></msqrt><mo>#</mo><mfenced separators="|"><mrow><mn>15</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

[Decide whether summaries average these block-level errors, giving each block equal weight, or pool all masked hours, which gives a 24-h block four times the weight of a 6-h block.] Because every block contains the true peak, we search for the reconstructed peak inside the block. The peak magnitude bias and absolute error (µg/m³), the peak timing error (h), and the duration error above θ (h) are

**Persamaan (16)** `bias_besaran_puncak`

```latex
b_{k}=\max_{t\in\mathcal{B}_{k}}\,\hat{y}_{t}-y_{t_{p}},\qquad E_{k}^{\mathrm{mag}}=\left|b_{k}\right|
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msub><mrow><mi>b</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>=</mo><munder><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">x</mi></mrow><mrow><mi>t</mi><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></munder><msub><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>t</mi></mrow></msub><mo>−</mo><msub><mrow><mi>y</mi></mrow><mrow><msub><mrow><mi>t</mi></mrow><mrow><mi>p</mi></mrow></msub></mrow></msub><mo>,</mo><mtext> </mtext><mtext> </mtext><msubsup><mrow><mi>E</mi></mrow><mrow><mi>k</mi></mrow><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">g</mi></mrow></msubsup><mo>=</mo><mfenced open="|" close="|" separators=""><mrow><msub><mrow><mi>b</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></mfenced><mo>#</mo><mfenced separators="|"><mrow><mn>16</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

**Persamaan (17)** `galat_waktu_puncak`

```latex
E_{k}^{\mathrm{time}}=\left|\hat{t}_{p}-t_{p}\right|,\qquad \hat{t}_{p}=\min\left\{t\in\mathcal{B}_{k}:\hat{y}_{t}=\max_{t'\in\mathcal{B}_{k}}\,\hat{y}_{t'}\right\}
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msubsup><mrow><mi>E</mi></mrow><mrow><mi>k</mi></mrow><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">m</mi><mi mathvariant="normal">e</mi></mrow></msubsup><mo>=</mo><mfenced open="|" close="|" separators=""><mrow><msub><mrow><mover accent="true"><mrow><mi>t</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>p</mi></mrow></msub><mo>−</mo><msub><mrow><mi>t</mi></mrow><mrow><mi>p</mi></mrow></msub></mrow></mfenced><mo>,</mo><mtext> </mtext><mtext> </mtext><msub><mrow><mover accent="true"><mrow><mi>t</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>p</mi></mrow></msub><mo>=</mo><mi>m</mi><mi>i</mi><mi>n</mi><mfenced open="{" close="}" separators=""><mrow><mi>t</mi><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>:</mo><msub><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>t</mi></mrow></msub><mo>=</mo><munder><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">x</mi></mrow><mrow><msup><mrow><mi>t</mi></mrow><mrow><mo>′</mo></mrow></msup><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></munder><msub><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><msup><mrow><mi>t</mi></mrow><mrow><mo>′</mo></mrow></msup></mrow></msub></mrow></mfenced><mo>#</mo><mfenced separators="|"><mrow><mn>17</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

**Persamaan (18)** `galat_durasi`

```latex
E_{k}^{\mathrm{dur}}=\left|\sum_{t\in\mathcal{B}_{k}}\mathbf{1}\left[\hat{y}_{t}\geq\theta\right]-\sum_{t\in\mathcal{B}_{k}}\mathbf{1}\left[y_{t}\geq\theta\right]\right|
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msubsup><mrow><mi>E</mi></mrow><mrow><mi>k</mi></mrow><mrow><mi mathvariant="normal">d</mi><mi mathvariant="normal">u</mi><mi mathvariant="normal">r</mi></mrow></msubsup><mo>=</mo><mfenced open="|" close="|" separators=""><mrow><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>t</mi><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></munder><mrow><mn>1</mn></mrow></mrow><mfenced open="[" close="]" separators=""><mrow><msub><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>t</mi></mrow></msub><mo>≥</mo><mi>θ</mi></mrow></mfenced><mo>−</mo><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>t</mi><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></munder><mrow><mn>1</mn></mrow></mrow><mfenced open="[" close="]" separators=""><mrow><msub><mrow><mi>y</mi></mrow><mrow><mi>t</mi></mrow></msub><mo>≥</mo><mi>θ</mi></mrow></mfenced></mrow></mfenced><mo>#</mo><mfenced separators="|"><mrow><mn>18</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

so a positive bk means overestimation, and ties in the reconstructed maximum resolve to the earliest hour, as for the observed peak in (4). In the main peak-recovery sample (ξk = 1), ytp is also the maximum of the hidden segment. Scoring peak magnitude and peak timing separately follows the evaluation of flood forecasts by peak discharge and time-to-peak bias [24] and the forecasting of peak electricity demand [25]. A block counts as a missed episode when the reconstruction stays below θ at every masked hour, although the hidden peak reaches θ by construction. A control block counts as a false alarm when its reconstruction contains an episode under (2)–(3), that is, at least d = 3 h at or above θ with gaps shorter than g = 2 h; the evaluation window is the masked hours of the control block only. The two rates use the set 𝒦e of main-sample entries and the set 𝒦c of control blocks as denominators, where ℰ(·) returns the episodes of a series:

**Persamaan (19)** `episode_terlewat`

```latex
\mathrm{MR}=\frac{1}{\left|\mathcal{K}_{e}\right|}\sum_{k\in\mathcal{K}_{e}}\mathbf{1}\left[\max_{t\in\mathcal{B}_{k}}\,\hat{y}_{t}<\theta\right]
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><mi>M</mi><mi>R</mi><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mfenced open="|" close="|" separators=""><mrow><msub><mrow><mi>𝒦</mi></mrow><mrow><mi>e</mi></mrow></msub></mrow></mfenced></mrow></mfrac><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>k</mi><mo>∈</mo><msub><mrow><mi>𝒦</mi></mrow><mrow><mi>e</mi></mrow></msub></mrow></munder><mrow><mn>1</mn></mrow></mrow><mfenced open="[" close="]" separators=""><mrow><munder><mrow><mi mathvariant="normal">m</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">x</mi></mrow><mrow><mi>t</mi><mo>∈</mo><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></munder><msub><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><mi>t</mi></mrow></msub><mo>&lt;</mo><mi>θ</mi></mrow></mfenced><mo>#</mo><mfenced separators="|"><mrow><mn>19</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

**Persamaan (20)** `alarm_palsu`

```latex
\mathrm{FAR}=\frac{1}{\left|\mathcal{K}_{c}\right|}\sum_{k\in\mathcal{K}_{c}}\mathbf{1}\left[\mathcal{E}\left(\hat{y}_{\mathcal{B}_{k}}\right)\neq\varnothing\right]
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><mi>F</mi><mi>A</mi><mi>R</mi><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mfenced open="|" close="|" separators=""><mrow><msub><mrow><mi>𝒦</mi></mrow><mrow><mi>c</mi></mrow></msub></mrow></mfenced></mrow></mfrac><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>k</mi><mo>∈</mo><msub><mrow><mi>𝒦</mi></mrow><mrow><mi>c</mi></mrow></msub></mrow></munder><mrow><mn>1</mn></mrow></mrow><mfenced open="[" close="]" separators=""><mrow><mi>ℰ</mi><mfenced separators=""><mrow><msub><mrow><mover accent="true"><mrow><mi>y</mi></mrow><mo>^</mo></mover></mrow><mrow><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub></mrow></msub></mrow></mfenced><mo>≠</mo><mi>∅</mi></mrow></mfenced><mo>#</mo><mfenced separators="|"><mrow><mn>20</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

Missed blocks remain in all other metrics. [A peak timing tolerance ±δ, if used, would define a secondary success rate.] For each algorithm and each absolute error metric m ∈ {MAE, RMSE, mag, time, dur}, the paired change for block k and its mean over the set 𝒦 of blocks in a stratum are

**Persamaan (21)** `delta_berpasangan`

```latex
\Delta_{k}^{m}=E_{k}^{m}\left(A\right)-E_{k}^{m}\left(B\right),\qquad \bar{\Delta}^{m}=\frac{1}{\left|\mathcal{K}\right|}\sum_{k\in\mathcal{K}}\Delta_{k}^{m}
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msubsup><mrow><mi>Δ</mi></mrow><mrow><mi>k</mi></mrow><mrow><mi>m</mi></mrow></msubsup><mo>=</mo><msubsup><mrow><mi>E</mi></mrow><mrow><mi>k</mi></mrow><mrow><mi>m</mi></mrow></msubsup><mfenced separators=""><mrow><mi>A</mi></mrow></mfenced><mo>−</mo><msubsup><mrow><mi>E</mi></mrow><mrow><mi>k</mi></mrow><mrow><mi>m</mi></mrow></msubsup><mfenced separators=""><mrow><mi>B</mi></mrow></mfenced><mo>,</mo><mtext> </mtext><mtext> </mtext><msup><mrow><mover accent="false"><mrow><mi>Δ</mi></mrow><mo>¯</mo></mover></mrow><mrow><mi>m</mi></mrow></msup><mo>=</mo><mfrac><mrow><mn>1</mn></mrow><mrow><mfenced open="|" close="|" separators=""><mrow><mi>𝒦</mi></mrow></mfenced></mrow></mfrac><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>k</mi><mo>∈</mo><mi>𝒦</mi></mrow></munder><mrow/></mrow><msubsup><mrow><mi>Δ</mi></mrow><mrow><mi>k</mi></mrow><mrow><mi>m</mi></mrow></msubsup><mo>#</mo><mfenced separators="|"><mrow><mn>21</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

A positive Δ means that neighbor features reduced the error. For the signed bias bk, we report the values of A and B side by side rather than their difference. Δ will be summarized separately for local and regional episodes; indeterminate episodes are reported as a separate descriptive group and are not pooled with either class. We will compute 95% confidence intervals with a bootstrap that resamples event clusters, so that one regional event observed at many stations is not counted as independent evidence. The footprint Fe of an episode joins its classification window and all its blocks, and two episodes are linked when their footprints overlap and their sites lie within 50 km, measured with true distances even for the seven pairs whose neighbor relation was removed:

**Persamaan (22)** `hubung_klaster`

```latex
F_{e}=\left[a_{e}-3,\;b_{e}+3\right]\cup\bigcup\limits_{k\in\mathcal{K}(e)}\mathcal{B}_{k},\qquad e\sim e'\Leftrightarrow F_{e}\cap F_{e'}\neq\varnothing\quad\text{and}\quad D_{s(e)s(e')}\leq 50\;\mathrm{km}
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msub><mrow><mi>F</mi></mrow><mrow><mi>e</mi></mrow></msub><mo>=</mo><mfenced open="[" close="]" separators=""><mrow><msub><mrow><mi>a</mi></mrow><mrow><mi>e</mi></mrow></msub><mo>−</mo><mn>3</mn><mo>,</mo><mtext> </mtext><msub><mrow><mi>b</mi></mrow><mrow><mi>e</mi></mrow></msub><mo>+</mo><mn>3</mn></mrow></mfenced><mo>∪</mo><mrow><munder><mo stretchy="true">⋃</mo><mrow><mi>k</mi><mo>∈</mo><mi>𝒦</mi><mo>(</mo><mi>e</mi><mo>)</mo></mrow></munder><mrow/></mrow><msub><mrow><mi>ℬ</mi></mrow><mrow><mi>k</mi></mrow></msub><mo>,</mo><mtext> </mtext><mtext> </mtext><mi>e</mi><mo>~</mo><msup><mrow><mi>e</mi></mrow><mrow><mo>′</mo></mrow></msup><mo>⇔</mo><msub><mrow><mi>F</mi></mrow><mrow><mi>e</mi></mrow></msub><mo>∩</mo><msub><mrow><mi>F</mi></mrow><mrow><msup><mrow><mi>e</mi></mrow><mrow><mo>′</mo></mrow></msup></mrow></msub><mo>≠</mo><mi>∅</mi><mtext> </mtext><mtext>a</mtext><mtext>n</mtext><mtext>d</mtext><mtext> </mtext><msub><mrow><mi>D</mi></mrow><mrow><mi>s</mi><mo>(</mo><mi>e</mi><mo>)</mo><mi>s</mi><mo>(</mo><msup><mrow><mi>e</mi></mrow><mrow><mo>′</mo></mrow></msup><mo>)</mo></mrow></msub><mo>≤</mo><mn>50</mn><mtext> </mtext><mi>k</mi><mi>m</mi><mo>#</mo><mfenced separators="|"><mrow><mn>22</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

Clusters are the connected components of this relation, and the same 50-km link serves both radii. In the training years, this gave 3,214 clusters with r = 50 km (median one episode; the largest held 174 episodes and 1.7% of entries, spanning 14 days and 185 km in one state) and 6,186 clusters with r = 100 km; 2023 gave 692 and 1,536 clusters. Linking within the 100-km analysis radius instead chained a 36-day, 893-km sequence of California smoke episodes in 2020 into a single cluster, which is why the link distance is fixed at 50 km. In replicate b, the resampled set 𝒢(b) of clusters G carries all blocks of each cluster with both A and B results, which keeps the pairing intact:

**Persamaan (23)** `bootstrap_klaster`

```latex
\bar{\Delta}^{m,(b)}=\frac{\sum_{G\in\mathcal{G}^{(b)}}\sum_{k\in G}\Delta_{k}^{m}}{\sum_{G\in\mathcal{G}^{(b)}}\left|G\right|},\qquad \mathrm{CI}_{95}=\left[Q_{0.025}\left(\bar{\Delta}^{m,(b)}\right),\;Q_{0.975}\left(\bar{\Delta}^{m,(b)}\right)\right]
```

MathML dari OMML dokumen:

```xml
<math><mtable><mtr><mtd><mrow><maligngroup/><msup><mrow><mover accent="false"><mrow><mi>Δ</mi></mrow><mo>¯</mo></mover></mrow><mrow><mi>m</mi><mo>,</mo><mo>(</mo><mi>b</mi><mo>)</mo></mrow></msup><mo>=</mo><mfrac><mrow><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>G</mi><mo>∈</mo><msup><mrow><mi>𝒢</mi></mrow><mrow><mo>(</mo><mi>b</mi><mo>)</mo></mrow></msup></mrow></munder><mrow/></mrow><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>k</mi><mo>∈</mo><mi>G</mi></mrow></munder><mrow/></mrow><msubsup><mrow><mi>Δ</mi></mrow><mrow><mi>k</mi></mrow><mrow><mi>m</mi></mrow></msubsup></mrow><mrow><mrow><munder><mo stretchy="true">∑</mo><mrow><mi>G</mi><mo>∈</mo><msup><mrow><mi>𝒢</mi></mrow><mrow><mo>(</mo><mi>b</mi><mo>)</mo></mrow></msup></mrow></munder><mrow/></mrow><mfenced open="|" close="|" separators=""><mrow><mi>G</mi></mrow></mfenced></mrow></mfrac><mo>,</mo><mtext> </mtext><mtext> </mtext><msub><mrow><mi mathvariant="normal">C</mi><mi mathvariant="normal">I</mi></mrow><mrow><mn>95</mn></mrow></msub><mo>=</mo><mfenced open="[" close="]" separators=""><mrow><msub><mrow><mi>Q</mi></mrow><mrow><mn>0.025</mn></mrow></msub><mfenced separators=""><mrow><msup><mrow><mover accent="false"><mrow><mi>Δ</mi></mrow><mo>¯</mo></mover></mrow><mrow><mi>m</mi><mo>,</mo><mo>(</mo><mi>b</mi><mo>)</mo></mrow></msup></mrow></mfenced><mo>,</mo><mtext> </mtext><msub><mrow><mi>Q</mi></mrow><mrow><mn>0.975</mn></mrow></msub><mfenced separators=""><mrow><msup><mrow><mover accent="false"><mrow><mi>Δ</mi></mrow><mo>¯</mo></mover></mrow><mrow><mi>m</mi><mo>,</mo><mo>(</mo><mi>b</mi><mo>)</mo></mrow></msup></mrow></mfenced></mrow></mfenced><mo>#</mo><mfenced separators="|"><mrow><mn>23</mn></mrow></mfenced></mrow></mtd></mtr></mtable></math>
```

where Qq is the q quantile over replicates. Control blocks have no episodes, so the confidence interval of the false-alarm rate resamples stations. [Insert the number of bootstrap replicates.]

The design links to the research questions as follows. RQ1 uses the peak magnitude, peak timing, and duration errors, together with missed episodes, in the main peak-recovery sample. RQ2 compares Δ between local and regional episodes with r = 50 km and repeats the comparison with r = 100 km, both on the full sample of each radius and on the episodes eligible under both radii. RQ3 stratifies Δ by block length, peak position within the block, and the number of neighbors valid during the block. RQ4 compares the ranking of methods by hourly MAE with their ranking by absolute peak magnitude error.

## Bab IV (kerangka)

### IV. Results

### A. Data Coverage and Eligible Episodes

[Insert the number of eligible sites, valid station–hours (2016–2025), and test outage blocks by length and phase.]

[Insert the number of test episodes in 2024–2025, split into local, regional, and indeterminate, and the number of control blocks.]

[Insert the distribution of available neighbors within r for test episodes (median and interquartile range).]

### B. Overall Reconstruction Performance

Fig. 4 will show one local and one regional test episode, selected by the rule in Section IV-E, before the aggregate results.

[Insert Fig. 4 here after evaluation on the 2024–2025 test set.]

Fig. 4. Observed and reconstructed hourly PM2.5 for one local and one regional test episode.

Table III will report hourly and episode-level performance on the held-out 2024–2025 outage blocks, and Fig. 5 will show the distributions of peak magnitude, peak timing, and duration errors for all methods.

TABLE III

Held-Out Reconstruction Performance (2024–2025 Test Set)

| Method | Config. | Hourly MAE (µg/m³) | Hourly RMSE (µg/m³) | Peak magnitude abs. error (µg/m³) | Peak magnitude bias (µg/m³) | Peak timing abs. error (h) | Duration abs. error (h) | Missed episodes (%) | False alarms (% of control blocks) |
|---|---|---|---|---|---|---|---|---|---|
| [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] | [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] | [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] | [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] | [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] | [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] | [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] | [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] | [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] | [Rows: linear interpolation, IDW, and Ridge, RF, XGBoost, LightGBM, MLP in configurations A and B; values to be filled after testing] |

Hourly metrics will be computed over masked hours, episode metrics over test episodes, and false alarms over control blocks without episodes. Population sizes: [insert number of outage blocks, episodes, and control blocks].

[Insert Fig. 5 here after evaluation on the 2024–2025 test set.]

Fig. 5. Peak magnitude, peak timing, and duration errors for all methods and configurations.

[Insert the method with the lowest hourly MAE and the method with the lowest absolute peak magnitude error, with values and units.]

### C. Added Value of Neighboring Stations

Fig. 6 will present the main result: Δ for each algorithm and episode type, with 95% event-clustered confidence intervals.

[Insert Fig. 6 here after evaluation on the 2024–2025 test set.]

Fig. 6. Change in peak magnitude error after adding neighboring-station data, stratified by local and regional episodes.

[Insert Δ peak magnitude error (µg/m³), Δ peak timing error (h), and Δ duration error (h) for local and regional episodes, per algorithm, with 95% CI.]

[State for which algorithms and episode types the CI excludes zero, and the sign of Δ.]

### D. Sensitivity to Outage Conditions and Network Density

Fig. 7 will show how Δ changes with outage block length, outage phase, and the number of available neighbors.

[Insert Fig. 7 here after evaluation on the 2024–2025 test set.]

Fig. 7. Added value of neighbor data by outage block length, outage phase, and number of neighbors within radius r.

[Insert Δ by block length and phase, and by neighbor-count bins, with CI; report results for alternative radius and neighbor settings.]

Fig. 8 will relate hourly error to peak reconstruction error across methods (RQ4).

[Insert Fig. 8 here after evaluation on the 2024–2025 test set.]

Fig. 8. Hourly MAE versus peak reconstruction error across methods and configurations.

[Insert the rank correlation between hourly and peak-based method rankings with its CI.]

### E. Representative Reconstructions and Failure Cases

Selection rule, fixed before results are viewed: for each episode type, Fig. 4 shows the test episode closest to the median peak magnitude among episodes with complete neighbor data. Failure cases are the episodes with the largest positive and negative Δ [Insert identifiers in the supplementary material].

## Lampiran: seluruh persamaan Bab III

(1) `agregasi_poc` — LaTeX: `x_{s,t}=\operatorname{median}\left\{v_{s,c,t}:c\in\mathcal{C}_{s,t}\right\},\qquad o_{s,t}=\mathbf{1}\left[\left|\mathcal{C}_{s,t}\right|>0\right]`

(2) `jam_di_atas_ambang` — LaTeX: `u_{s,t}=o_{s,t}\,\mathbf{1}\left[x_{s,t}\geq\theta\right]`

(3) `episode` — LaTeX: `\left\{\begin{array}{l}u_{s,a_{e}}=u_{s,b_{e}}=1,\quad b_{e}-a_{e}+1\geq d\\\sum_{t'=t}^{t+g-1}u_{s,t'}\geq 1\quad\forall t\in\left[a_{e},b_{e}-g+1\right]\\\sum_{t=a_{e}-g}^{a_{e}-1}u_{s,t}=\sum_{t=b_{e}+1}^{b_{e}+g}u_{s,t}=0\end{array}\right.`

(4) `jam_puncak` — LaTeX: `t_{p}=\min\left\{t\in\left[a_{e},b_{e}\right]:o_{s,t}=1,\;x_{s,t}=\max_{t'\in\left[a_{e},b_{e}\right],\,o_{s,t'}=1}x_{s,t'}\right\}`

(5) `himpunan_tetangga` — LaTeX: `\mathcal{N}_{r}(s)=\left\{j\neq s:D_{sj}\leq r,\;\left\{s,j\right\}\notin\mathcal{P}\right\}`

(6) `tetangga_melapor` — LaTeX: `\rho_{j,e}=\mathbf{1}\left[\frac{1}{\left|W_{e}\right|}\sum_{t\in W_{e}}o_{j,t}\geq 0.5\right],\qquad W_{e}=\left[a_{e}-3,\;b_{e}+3\right]\cap\mathcal{T}`

(7) `partisipasi` — LaTeX: `\pi_{j,e}=\rho_{j,e}\,\mathbf{1}\left[\sum_{t\in W_{e}}\varepsilon_{j,t}\geq 1\right]`

(8) `proporsi_tetangga` — LaTeX: `\phi_{e}=\frac{n_{e}^{\mathrm{part}}}{n_{e}^{\mathrm{rep}}}=\frac{\sum_{j\in\mathcal{N}_{r}(s)}\pi_{j,e}}{\sum_{j\in\mathcal{N}_{r}(s)}\rho_{j,e}}`

(9) `kelas_episode` — LaTeX: `\mathrm{class}(e)=\left\{\begin{array}{ll}\mathrm{regional}, & n_{e}^{\mathrm{rep}}\geq 3\text{ and }\phi_{e}\geq 0.50\\\mathrm{local}, & n_{e}^{\mathrm{rep}}\geq 3\text{ and }\phi_{e}\leq 0.25\\\mathrm{indeterminate}, & \text{otherwise}\end{array}\right.`

(10) `blok` — LaTeX: `\mathcal{B}_{k}=\left\{\tau_{k},\tau_{k}+1,\ldots,\tau_{k}+L-1\right\},\qquad \tau_{k}=t_{p}-\left\lfloor fL\right\rfloor,\quad f\in\left\{0.75,0.50,0.25\right\}`

(11) `kelayakan_blok` — LaTeX: `\prod_{t=\tau_{k}-1}^{\tau_{k}+L}o_{s,t}=1\quad\text{and}\quad \min_{t\in\mathcal{B}_{k}}\sum_{j\in\mathcal{N}_{r}(s)}o_{j,t}\geq 3`

(12) `sampel_utama_puncak` — LaTeX: `\xi_{k}=\mathbf{1}\left[x_{s,t}<x_{s,t_{p}}\quad\forall t\in\left(\left[a_{e},b_{e}\right]\triangle\mathcal{B}_{k}\right)\text{ with }o_{s,t}=1\right]`

(13) `konfigurasi_ab` — LaTeX: `\hat{y}_{t}^{A}=F_{A}\left(\mathbf{h}_{t}\right),\qquad \hat{y}_{t}^{B}=F_{B}\left(\mathbf{h}_{t},\mathbf{g}_{t}\right),\qquad t\in\mathcal{B}_{k}`

(14) `idw` — LaTeX: `\hat{y}_{t}^{\mathrm{IDW}}=\frac{\sum_{j\in\mathcal{N}_{r,t}(s)}D_{sj}^{-\beta}\,x_{j,t}}{\sum_{j\in\mathcal{N}_{r,t}(s)}D_{sj}^{-\beta}},\qquad \mathcal{N}_{r,t}(s)=\left\{j\in\mathcal{N}_{r}(s):o_{j,t}=1\right\}`

(15) `mae_rmse` — LaTeX: `\mathrm{MAE}_{k}=\frac{1}{L}\sum_{t\in\mathcal{B}_{k}}\left|\hat{y}_{t}-y_{t}\right|,\qquad \mathrm{RMSE}_{k}=\sqrt{\frac{1}{L}\sum_{t\in\mathcal{B}_{k}}\left(\hat{y}_{t}-y_{t}\right)^{2}}`

(16) `bias_besaran_puncak` — LaTeX: `b_{k}=\max_{t\in\mathcal{B}_{k}}\,\hat{y}_{t}-y_{t_{p}},\qquad E_{k}^{\mathrm{mag}}=\left|b_{k}\right|`

(17) `galat_waktu_puncak` — LaTeX: `E_{k}^{\mathrm{time}}=\left|\hat{t}_{p}-t_{p}\right|,\qquad \hat{t}_{p}=\min\left\{t\in\mathcal{B}_{k}:\hat{y}_{t}=\max_{t'\in\mathcal{B}_{k}}\,\hat{y}_{t'}\right\}`

(18) `galat_durasi` — LaTeX: `E_{k}^{\mathrm{dur}}=\left|\sum_{t\in\mathcal{B}_{k}}\mathbf{1}\left[\hat{y}_{t}\geq\theta\right]-\sum_{t\in\mathcal{B}_{k}}\mathbf{1}\left[y_{t}\geq\theta\right]\right|`

(19) `episode_terlewat` — LaTeX: `\mathrm{MR}=\frac{1}{\left|\mathcal{K}_{e}\right|}\sum_{k\in\mathcal{K}_{e}}\mathbf{1}\left[\max_{t\in\mathcal{B}_{k}}\,\hat{y}_{t}<\theta\right]`

(20) `alarm_palsu` — LaTeX: `\mathrm{FAR}=\frac{1}{\left|\mathcal{K}_{c}\right|}\sum_{k\in\mathcal{K}_{c}}\mathbf{1}\left[\mathcal{E}\left(\hat{y}_{\mathcal{B}_{k}}\right)\neq\varnothing\right]`

(21) `delta_berpasangan` — LaTeX: `\Delta_{k}^{m}=E_{k}^{m}\left(A\right)-E_{k}^{m}\left(B\right),\qquad \bar{\Delta}^{m}=\frac{1}{\left|\mathcal{K}\right|}\sum_{k\in\mathcal{K}}\Delta_{k}^{m}`

(22) `hubung_klaster` — LaTeX: `F_{e}=\left[a_{e}-3,\;b_{e}+3\right]\cup\bigcup\limits_{k\in\mathcal{K}(e)}\mathcal{B}_{k},\qquad e\sim e'\Leftrightarrow F_{e}\cap F_{e'}\neq\varnothing\quad\text{and}\quad D_{s(e)s(e')}\leq 50\;\mathrm{km}`

(23) `bootstrap_klaster` — LaTeX: `\bar{\Delta}^{m,(b)}=\frac{\sum_{G\in\mathcal{G}^{(b)}}\sum_{k\in G}\Delta_{k}^{m}}{\sum_{G\in\mathcal{G}^{(b)}}\left|G\right|},\qquad \mathrm{CI}_{95}=\left[Q_{0.025}\left(\bar{\Delta}^{m,(b)}\right),\;Q_{0.975}\left(\bar{\Delta}^{m,(b)}\right)\right]`
