# Multi-Horizon Conformal Prediction for Indoor Farm Relative Humidity Forecasting: A Comparative Empirical Analysis of Temporal Miscalibration, Directional Miscoverage, and Interval Adaptivity under Abrupt Humidity Transitions

![Zenodo DOI pending](assets/doi.svg) [![Citation metadata in CFF format](assets/cite.svg)](CITATION.cff) [![한국어](assets/ko.svg)](README.ko.md)

**SeungMin Lee** &nbsp; <a href="https://orcid.org/0009-0004-3054-4196"><img align="middle" src="assets/orcid.svg" alt="ORCID 0009-0004-3054-4196"></a> <a href="https://scholar.google.com/citations?user=TU0-UfQAAAAJ&amp;hl=ko"><img align="middle" src="assets/scholar.svg" alt="Google Scholar"></a> <a href="mailto:lsngmin@naver.com"><img align="middle" src="assets/email.svg" alt="Email SeungMin Lee"></a><br>
Department of Smart City, Catholic Kwandong University, Republic of Korea<br>
*Project work in food technology and smart farming*

[![Original dataset on Mendeley Data](assets/dataset.svg)](https://doi.org/10.17632/rmvgvkg8vn.1) [![Prediction interval comparison code](assets/intervals.svg)](run_intervals.py) [![All experimental results in CSV format](assets/results.svg)](results/) [![All figures in SVG and PDF formats](assets/figures.svg)](figures/) [![Code under MIT](assets/license.svg)](LICENSE-MIT) [![Research materials under CC BY 4.0](assets/research-license.svg)](LICENSE-CC-BY-4.0)

## Research Objective

This study compares Split Conformal Prediction (Split CP) and Reservoir Conformal Prediction (ResCP) to investigate the conditions under which prediction intervals fail to cover observed values and when performance differences between the two methods begin to emerge. Rolling Conformal Prediction (Rolling CP) is also included to distinguish the effects of incorporating recent prediction errors from those of similarity-based weighting of historical errors.

Split CP maintains the prediction interval width determined during the calibration period. We examine the frequency and magnitude of deviations beyond the prediction interval when abrupt changes lead to larger prediction errors.

Unlike Split CP, ResCP constructs a new prediction interval at each forecasting step. It assigns greater weights to historical prediction errors associated with temporal error patterns similar to those observed recently. We investigate the extent to which this approach addresses the limitations of the fixed interval width used in Split CP.

Unlike ResCP, Rolling CP adjusts prediction intervals by assigning equal weights to recently observed prediction errors. By including Rolling CP in the comparison, we examine the extent to which incorporating recent prediction errors alone addresses the limitations of Split CP and assess how similarity-based weighting influences prediction interval construction.

To contribute to improving the reliability of environmental forecasting in smart farming, we use relative humidity data collected from an indoor farm to investigate the limitations of each method and their underlying causes under abrupt environmental changes.

## Research Workflow

![From humidity readings to prediction intervals and evaluation](figures/fig01_workflow.svg)

**Fig. 1. Experimental Workflow** &nbsp; <a href="figures/fig01_workflow.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 1 PDF"></a>

The bar heights illustrate the relative weights each calibration method assigns to past forecast errors.

All three methods use forecast errors from the same support vector regression (SVR) model. We used a univariate time series of relative humidity to keep the input variable fixed across methods. We calculated each residual by subtracting the SVR forecast from the observed value. Each method then used the available residuals to construct prediction intervals.

**Table 1. Calibration Strategies for Conformal Prediction** &nbsp; <a href="tables/table01_calibration.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 1 PDF"></a>

![Calibration Strategies for Conformal Prediction](tables/table01_calibration.svg)

We evaluated 192 combinations of four crop cycles, four lookback windows, four forecast horizons, and three calibration methods.

## Data

We used an indoor lettuce cultivation dataset released by Pompeo and colleagues in 2023. For univariate forecasting, we used only the relative humidity measurements recorded in `hum_upper` across four crop cycles, T1 through T4.

The sensors recorded relative humidity approximately every 10 seconds, yielding about 60 readings per 10-minute interval. Because some readings were missing, we calculated a 10-minute mean only when at least 30 readings were available, half the expected number. We treated intervals with fewer than 30 readings as missing.

![Relative Humidity by Crop Cycle](figures/fig02_humidity.svg)

**Fig. 2. Relative Humidity by Crop Cycle** &nbsp; <a href="figures/fig02_humidity.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 2 PDF"></a>

Figure 2 shows how relative humidity varied over eight days in each crop cycle. We used the first four days for training, the next two for calibration, and the final two for testing.

> All four cycles show sharp drops in relative humidity over short periods. Even if the cause of these drops is known, they may account for a large share of the total forecast error if the model fails to capture their timing and magnitude. Their potential effects on crop growth also warrant investigation.
>
> Conformal prediction uses past forecast errors to construct prediction intervals. When conditions change abruptly, observations may fall outside these intervals. How quickly does each calibration method adjust its intervals in response to the resulting forecast errors?

For each crop cycle, we identified the longest uninterrupted series of 10-minute means. T2 had the shortest such series at 8 days, 23 hours, and 30 minutes. We therefore selected eight full days per cycle. In each cycle, we started at the earliest midnight followed by eight consecutive days of complete data.

We divided the eight days of each crop cycle into training, calibration, and test periods in a 2:1:1 ratio.

**Table 2. Training, Calibration, and Test Samples** &nbsp; <a href="tables/table02_data_split.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 2 PDF"></a> <a href="tables/table02_data_split.csv"><img align="middle" src="assets/csv.svg" alt="Table 2 CSV"></a>

![Training, Calibration, and Test Samples](tables/table02_data_split.svg)

We trained and validated five candidate models using only the first four days and selected the forecasting model based on validation performance. Over the next two days, we subtracted each forecast from the corresponding observation to obtain residuals for interval calibration. On the final two days, we evaluated the selected model’s point forecasts and the prediction intervals from all three conformal methods. We fitted models separately for each crop cycle and used observations from the same cycle for calibration and testing.

The longest lookback window covers two hours and requires twelve 10-minute means. We therefore excluded the first 11 forecast times of each crop cycle. We also excluded the last 12 forecast times of each training, calibration, and test period so that observations for two-hour forecasts fell within the same period. This allowed us to compare forecasts issued at the same times across all lookback windows and forecast horizons.

## Experimental Setup

### Rationale for Selecting SVR

With only four days of training data per crop cycle, we chose five models that we could train and validate within that period. The candidates were ridge regression, k-nearest neighbors (KNN), support vector regression (SVR), ExtraTrees, and LightGBM. We used only these four days for model selection. In the first fold, we trained each model on days 1 and 2 and validated it on day 3. In the second fold, we extended training through day 3 and validated each model on day 4. We kept each model’s hyperparameters fixed across both folds.

We evaluated all five models using mean absolute error (MAE) and root mean squared error (RMSE). Because RMSE squares errors before averaging, a few large errors can have a greater influence on model rankings. We selected the model with the lowest MAE to prioritize average forecast accuracy across all validation times. We subsequently examined how each calibration method adjusted prediction intervals during abrupt changes in relative humidity.

**Table 3(a). Training and Validation Samples per Crop Cycle** &nbsp; <a href="tables/table03_validation.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 3(a) PDF"></a> <a href="tables/table03_validation.csv"><img align="middle" src="assets/csv.svg" alt="Table 3(a) CSV"></a>

![Training and Validation Samples per Crop Cycle](tables/table03_validation.svg)

Table 3(a) shows how we allocated the 553 training samples per crop cycle reported in Table 2. Fold 1 used 265 samples for training and 132 for validation on day 3. Fold 2 used 409 samples for training and 132 for validation on day 4.

We applied the same cutoff rule as in Table 2. In each fold, we excluded the 12 forecast times from 22:10 through midnight immediately before the validation day because their two-hour targets fell on the validation day. These samples remained part of the 553 used for the final fit. Fold 1 also excluded the 144 samples whose two-hour targets fell on day 4.

On each validation day, we issued 132 forecasts at 10-minute intervals from 00:10 to 22:00.

**Table 3(b). Candidate Model Hyperparameters and Input Standardization** &nbsp; <a href="tables/table03_hyperparameters.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 3(b) PDF"></a> <a href="tables/table03_hyperparameters.csv"><img align="middle" src="assets/csv.svg" alt="Table 3(b) CSV"></a>

![Candidate Model Hyperparameters and Input Standardization](tables/table03_hyperparameters.svg)

We used the hyperparameters listed in Table 3(b) for each candidate model and kept them fixed across all experimental conditions. For ridge regression and SVR, we standardized the inputs using the mean and standard deviation of each feature in the training data.

![Forecast Errors by Validation Fold](figures/fig03_models.svg)

**Fig. 3. Forecast Errors by Validation Fold** &nbsp; <a href="figures/fig03_models.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 3 PDF"></a> <a href="results/model_selection.csv"><img align="middle" src="assets/csv.svg" alt="Figure 3 CSV"></a>

Figures 3(a) and 3(b) show MAE and RMSE for the five candidates in folds 1 and 2, respectively. Green diamonds mark the lowest error for each metric. The horizontal axes use different scales, all in percentage points.

SVR had the lowest MAE in both folds. KNN had the lowest RMSE in fold 1, and SVR had the lowest RMSE in fold 2.

Across both folds, SVR had the lowest MAE in 48 of the 64 combinations of crop cycle, lookback window, and forecast horizon. Ridge regression had the lowest mean MAE for 10-minute forecasts, while LightGBM had the lowest RMSE across all validation forecasts.

SVR had the lowest mean MAE in T1, T2, and T4, but **the highest mean MAE of all five models in T3**.

> To assess how individual crop cycles influenced model selection, we [recalculated MAE after omitting one cycle at a time](results/validation_sensitivity.csv). In fold 1, KNN had the lowest MAE when we omitted either T1 or T4. Across both folds, SVR had the lowest MAE in all four comparisons.

We selected SVR as the point forecasting model because it had the lowest overall MAE. Although other models performed better under some conditions, we used SVR throughout so that all three calibration methods operated on the same point forecasts.

### Experimental Conditions and Evaluation Metrics

For each crop cycle, we refitted SVR on all 553 training samples for each combination of lookback window and forecast horizon. We retained the hyperparameters listed in Table 3(b).

We evaluated SVR on 276 test samples per crop cycle using the same metrics as in model selection, MAE and RMSE. The other four candidates were used only for training and validation.

**Table 4. Experimental Settings for Relative Humidity Forecasting** &nbsp; <a href="tables/table04_settings.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 4 PDF"></a> <a href="tables/table04_settings.csv"><img align="middle" src="assets/csv.svg" alt="Table 4 CSV"></a>

![Experimental Settings for Relative Humidity Forecasting](tables/table04_settings.svg)

We tested lookback windows of 10, 30, 60, and 120 minutes and used the same four durations as forecast horizons.

Varying the lookback window allowed us to examine how the length of the input history affected forecast accuracy. Longer forecast horizons delayed the availability of observed errors. We examined how this delay affected the intervals produced by each calibration method.

The four lookback windows and four forecast horizons yielded 16 combinations per crop cycle and 64 across all four cycles. Applying three calibration methods to each combination yielded 192 experimental conditions.

**Table 5. Prediction Interval Evaluation Metrics** &nbsp; <a href="tables/table05_metrics.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 5 PDF"></a>

![Prediction Interval Evaluation Metrics](tables/table05_metrics.svg)

Each experimental condition included $N=276$ test samples. For forecast $i$, let $y_i$ denote the observation and $L_i$ and $U_i$ the lower and upper prediction bounds.

**Prediction interval coverage probability (PICP)** is the percentage of observations that fall within their prediction intervals. The indicator equals 1 when the observation lies between the bounds or on either bound, and 0 otherwise.

```math
\mathrm{PICP}=\frac{100}{N}\sum_{i=1}^{N}\mathbf{1}\{L_i\le y_i\le U_i\}
```

**Mean prediction interval width (MPIW)** is the average difference between the upper and lower bounds. For example, a relative humidity interval from 60% to 65% has a width of 5 percentage points.

```math
\mathrm{MPIW}=\frac{1}{N}\sum_{i=1}^{N}(U_i-L_i)
```

**The Winkler score** accounts for both interval width and the distance by which an observation falls outside the interval. For an observation inside the interval, the score equals the interval width. At 90% target coverage, an observation outside the interval incurs an additional penalty of 20 times its distance to the nearer bound. We averaged the scores over all 276 test samples in each run.

```math
\begin{aligned}
W_i &= (U_i-L_i)+20\max\{L_i-y_i,\;0,\;y_i-U_i\} \\
\overline{W} &= \frac{1}{N}\sum_{i=1}^{N} W_i
\end{aligned}
```

For each calibration method, we reported the mean of each metric across the 64 combinations of crop cycle, lookback window, and forecast horizon.

We also compared the three methods by crop cycle and forecast horizon. Because each test period lasted only two days, we examined whether differences observed in one cycle recurred in the others.

### Prediction Interval Construction by Calibration Method

We generated SVR forecasts for each combination of crop cycle, lookback window, and forecast horizon. We defined the residual as the observation at the target time minus the corresponding forecast. All three methods targeted 90% coverage and used only residuals whose observations were available when the forecast was issued.

**Table 6. Parameter Settings by Calibration Method** &nbsp; <a href="tables/table06_calibration_settings.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 6 PDF"></a> <a href="tables/table06_calibration_settings.csv"><img align="middle" src="assets/csv.svg" alt="Table 6 CSV"></a>

![Parameter Settings by Calibration Method](tables/table06_calibration_settings.svg)

We ran Split CP and Rolling CP once per combination. To account for variation in random initialization, we ran ResCP five times per combination using seeds 0 through 4. We averaged coverage, mean interval width, and the Winkler score separately across the five runs. In total, we performed 448 runs.

#### Split CP &emsp;&hairsp;&nbsp; <a href="https://arxiv.org/pdf/1604.04173#page=10" title="Lei et al. — Distribution-Free Predictive Inference for Regression, Algorithm 2"><img align="top" height="22" alt="Split CP reference paper" src="assets/split-cp-paper.svg"></a>

We sorted the $n$ absolute calibration errors in ascending order and used the $k$th smallest error as the calibration quantile $q$. For 90% target coverage, we set $\alpha=0.1$.

```math
k=\lceil(n+1)(1-\alpha)\rceil
=\lceil277\times0.9\rceil=250
```

The calibration quantile was the 250th smallest of the 276 absolute calibration errors. We centered the interval on the SVR forecast $\hat{y}_t$ and used this quantile as the half-width of $C_t$. Holding $q$ fixed kept the interval width constant throughout the test period.

```math
C_t=[\hat{y}_t-q,\;\hat{y}_t+q]
```

#### Rolling CP &nbsp; <a href="https://arxiv.org/pdf/2511.13608#page=8" title="Stocker et al. — A Gentle Introduction to Conformal Time Series Forecasting, sliding window"><img align="top" height="22" alt="Rolling CP reference paper" src="assets/rolling-cp-paper.svg"></a>

Whenever a new forecast error became available, we dropped the oldest error and recomputed the 250th smallest absolute error among the most recent 276. We denote the resulting calibration quantile at forecast time $t$ by $q_t$.

```math
C_t=[\hat{y}_t-q_t,\;\hat{y}_t+q_t]
```

#### ResCP &emsp;&ensp;&thinsp;&thinsp;&nbsp; <a href="https://arxiv.org/html/2510.05060v3" title="ResCP v3"><img align="top" height="22" alt="Original ResCP paper" src="assets/paper.svg"></a> <a href="https://github.com/RobertoNeglia/reservoir-conformal-prediction/tree/1d8e560b77890ee1fc7acad591d33b7b3e4b694f/reservoir_conformal_prediction"><img align="top" height="22" alt="Official implementation" src="assets/source.svg"></a>

We compared Section 3.1 and Appendix C of the original paper with `run_RExCP_sampling.py`, `src/reservoir_conformal_residual_sampler.py`, and `configs/sampler/beijing_rnn.yaml` in the official implementation. We followed the paper’s settings for reservoir size, connectivity, and activation function and added no noise. We kept the settings in Table 6 fixed across conditions.

We standardized each newly observed residual using the mean and standard deviation of the calibration residuals and fed it into an echo state network. For the $j$th standardized residual $z_j$, we updated the reservoir state $\mathbf{h}_j$ as follows.

```math
\mathbf{h}_j=0.2\mathbf{h}_{j-1}
+0.8\tanh(W\mathbf{h}_{j-1}+\mathbf{w}_{\mathrm{in}}z_j+\mathbf{b})
```

Here, $W$ is the recurrent weight matrix, $\mathbf{w}_{\mathrm{in}}$ is the input weight vector, and $\mathbf{b}$ is the bias vector. We initialized the state to zero and left it unchanged whenever no new residual was available.

We maintained a separate residual history for each crop cycle, lookback window, and forecast horizon. For example, for a forecast issued at noon for 14:00, we paired the residual observed at 14:00 with the reservoir state at noon. The residual became available for calibration at 14:00.

We ordered the 276 most recent forecasts with known outcomes from oldest to newest. We computed the cosine similarity $s_{t,i}$ between the current reservoir state and the state recorded when past forecast $i$ was issued. We set the similarity to zero if either vector was zero.

```math
w_{t,i}=\frac{(i-1)\exp(s_{t,i}/0.3)}
{\sum_{r=1}^{276}(r-1)\exp(s_{t,r}/0.3)},
\qquad i=1,\ldots,276
```

Following the Beijing example in the official implementation, we weighted past forecasts by both state similarity and recency. Differences from Rolling CP therefore cannot be attributed to similarity weighting alone. We sampled 276 residuals with replacement using these weights, preserving their signs and original units.

Let $Q_t(p)$ denote the quantile at probability $p$ of the resampled residuals. We considered a set $B$ of 100 equally spaced lower quantile levels $\beta$ from 0.001 to 0.099. For each candidate, we set the upper quantile level to $\beta+0.9$ and selected the value $\beta_t$ that yielded the narrowest interval.

```math
\beta_t=\underset{\beta\in B}{\arg\min}
\left[Q_t(\beta+0.9)-Q_t(\beta)\right]
```

```math
C_t=[\hat{y}_t+Q_t(\beta_t),\;\hat{y}_t+Q_t(\beta_t+0.9)]
```

The resulting interval can extend different distances above and below the SVR forecast. We used the test observations to assess whether empirical coverage reached the 90% target.

## SVR Forecasting Results &nbsp;<a href="results/svr_metrics.csv" title="SVR forecast errors by experimental condition"><img align="top" height="42" alt="SVR forecast errors CSV" src="assets/csv-heading.svg"></a>

For each combination of crop cycle, lookback window, and forecast horizon, we trained an SVR model on the first four days and used it to forecast relative humidity during both calibration and testing. The model issued 276 forecasts per period for each of the 64 combinations, yielding **17,664 calibration forecasts and 17,664 test forecasts**.

![Test MAE and RMSE by lookback window and forecast horizon](figures/fig04_errors.svg)

**Fig. 4. Test Errors by Lookback Window and Forecast Horizon** &nbsp; <a href="figures/fig04_errors.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 4 PDF"></a> <a href="results/input_horizon.csv"><img align="middle" src="assets/csv.svg" alt="Figure 4 data CSV"></a>

Rows represent lookback windows and columns represent forecast horizons. Each cell summarizes 1,104 test forecasts across the four crop cycles. An orange border marks the lookback window with the lowest error at each horizon.

The color scales range from 0.456 to 1.371 percentage points (pp) for MAE and from 1.174 to 2.860 pp for RMSE. Darker shades indicate larger errors within each panel. The same shade represents different error magnitudes across panels.

For 10-minute forecasts, the 30-minute lookback yielded an overall MAE of 0.456 pp and an RMSE of 1.174 pp. In T2, its MAE was 0.132 pp lower than that of the one-hour lookback. This difference exceeded the combined reductions in MAE achieved with the one-hour lookback in T1, T3, and T4. For two-hour forecasts, the one-hour lookback yielded the lowest MAE and the two-hour lookback yielded the lowest RMSE.

> In this study, forecasting relative humidity 10 minutes ahead using the previous 30 minutes of data yielded the lowest overall MAE and RMSE. However, the mean MAE for the one-hour lookback differed by only 0.008 pp, and this lookback yielded the lowest MAE in three of the four crop cycles.
>
> The one-hour lookback also yielded the lowest MAE in 8 of the 16 combinations of crop cycle and forecast horizon. These results suggest that when training data are limited and consistency across crop cycles is a priority, a one-hour lookback may be a good first choice for forecasting relative humidity 10 minutes ahead.
>
> We nevertheless retained all 16 combinations of lookback window and forecast horizon to examine how the performance of each conformal prediction method varied with both factors.

## Forecast Error Analysis

All three conformal prediction methods use past forecast errors to construct prediction intervals. Before comparing the methods, we examined the distributions of SVR residuals and absolute errors to see whether large errors tended to occur in one direction. We also examined how closely errors known at forecast time were related to subsequent errors and whether large errors recurred at particular times of day.

### Distributions of Residuals and Absolute Errors

![Residuals and absolute errors by lookback window and forecast horizon](figures/fig05_distribution.svg)

**Fig. 5. Residual and absolute error distributions by lookback window and forecast horizon** &nbsp; <a href="figures/fig05_distribution.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 5 PDF"></a> <a href="results/error_quantiles_by_condition.csv"><img align="middle" src="assets/csv.svg" alt="Figure 5 data CSV"></a>

Figure 5 shows the distributions of residuals and absolute errors for all 16 combinations of lookback window and forecast horizon. Each distribution includes 1,104 test forecasts pooled across four crop cycles. In both panels, the horizontal lines span the 5th to 95th percentiles.

**Figure 5(a)** shows the residuals, calculated by subtracting the forecast from the observed relative humidity. Negative residuals indicate overprediction and positive residuals indicate underprediction. The farther a residual is from zero, the larger the error. White dots mark the medians and green numbers give the 5th percentiles.

For all four lookback windows, the negative tail of the residual distribution extended farther from zero as the forecast horizon increased. **In all 16 combinations, overprediction was more common among the 10% of forecasts with the largest absolute errors than among all forecasts for the same combination.** For one-hour forecasts with a two-hour lookback, SVR overpredicted relative humidity in 44.3% of all forecasts and in 103 of the 111 forecasts with the largest absolute errors, or 92.8%.

**Figure 5(b)** shows the absolute values of the residuals. The closer the absolute error is to zero, the closer the forecast is to the observation. The vertical line inside each box marks the median, and the box spans the 25th to 75th percentiles. **A median farther to the left indicates a smaller typical error. A narrower box indicates less variation among the middle 50% of absolute errors.**

Blue numbers give the 95th percentile of absolute error. For each combination, about 95% of the 1,104 forecasts had an absolute error at or below this value. A lower value means that about 95% of forecasts fell within a smaller margin of error.

For all four lookback windows, the 95th percentile of absolute error increased with the forecast horizon. Extending the lookback from 10 minutes to two hours lowered the 95th percentile for forecasts made 10 minutes, 30 minutes and one hour ahead. For two-hour forecasts, it rose from 7.25 to 7.58 percentage points.

> For one-hour forecasts, extending the lookback from 10 minutes to two hours lowered the 95th percentile of absolute error from 5.93 to 5.08 percentage points. Among the 10% of forecasts with the largest absolute errors, the share of overpredictions rose from 80.2% to 92.8%. **About 95% of forecasts fell within a smaller margin of error, yet observed humidity was more likely to fall below the forecast when errors were large.**
>
> When large overpredictions predominate, observations may frequently fall below the lower prediction limit. Split CP and Rolling CP widen intervals equally in both directions, potentially making the interval wider than necessary.
>
> ResCP can adjust the two limits separately. We therefore examined whether it could reduce the number of observations below the lower limit and achieve 90% coverage with narrower intervals than Split CP and Rolling CP.

### Autocorrelation of Forecast Errors

Rolling CP and ResCP use past forecast errors to update prediction intervals. We examined autocorrelation to assess how informative past errors might be about the error of a new forecast.

Autocorrelation measures the linear association between values of the same time series separated by a given time lag. We used **residual autocorrelation** to examine whether overprediction or underprediction tended to persist and **absolute error autocorrelation** to examine whether large errors tended to follow other large errors.

![Autocorrelation of residuals and absolute errors at lags of 10 to 120 minutes](figures/fig06_acf.svg)

**Fig. 6. Autocorrelation of residuals and absolute errors by time lag** &nbsp; <a href="figures/fig06_acf.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 6 PDF"></a> <a href="results/acf_grid.csv"><img align="middle" src="assets/csv.svg" alt="Figure 6 data CSV"></a>

Figure 6 compares errors from forecasts issued 10 to 120 minutes apart at the same forecast horizon. The solid blue line shows residual autocorrelation and the dashed orange line shows absolute error autocorrelation. Values close to 1 indicate a strong positive linear association, while values close to 0 indicate a weak linear association.

We issued forecasts every 10 minutes using 10-minute averages of relative humidity. We therefore used 10 minutes, the shortest interval between consecutive forecasts, as the reference lag.

For 10-minute forecasts, the error of the previous forecast is available as soon as the next forecast is issued. For two-hour forecasts, it takes another hour and 50 minutes to observe the error of the previous forecast. This delay can prevent prediction intervals from responding immediately to a sudden increase in forecast errors.

**We therefore compared the autocorrelation of errors from consecutive forecasts with the autocorrelation at the shortest lag for which an error was available when constructing the prediction interval.**

Open orange circles show absolute error autocorrelation at a 10-minute lag. Filled orange circles show the correlation with the most recent absolute error available at forecast time. The two values coincide for 10-minute forecasts.

**For all four lookback windows, absolute error autocorrelation at a 10-minute lag increased with the forecast horizon, while the correlation with the most recent available absolute error decreased.**

**Table 7. Absolute error autocorrelation by forecast horizon** &nbsp; <a href="tables/table07_acf.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 7 PDF"></a> <a href="tables/table07_acf.csv"><img align="middle" src="assets/csv.svg" alt="Table 7 CSV"></a>

![Absolute error autocorrelation by forecast horizon](tables/table07_acf.svg)

For each lookback window, we averaged the autocorrelations across the four crop cycles. Table 7 reports the minimum and maximum of these averages across the four lookback windows.

> For two-hour forecasts, absolute errors were strongly correlated with those of forecasts issued 10 minutes earlier. However, the earlier error would only become known an hour and 50 minutes later. The most recent available error came from a forecast issued two hours earlier, and the correlation at that lag was only 0.03 to 0.05.
>
> **At longer forecast horizons, the most strongly correlated recent errors were still unknown at forecast time. By the time an error became available, its association with the new forecast error was much weaker.**
>
> These results suggest that Rolling CP and ResCP may struggle to track recent changes in error magnitude at longer horizons, even when they incorporate each error as soon as it becomes available.

### Forecast Errors by Hour of Day

As the forecast horizon increased, the absolute error of a new forecast became less strongly correlated with the most recent absolute error available at forecast time. We next examined whether large errors recurred at similar times of day.

![Hourly mean absolute error by crop cycle and forecast horizon](figures/fig07_hourly.svg)

**Fig. 7. Hourly mean absolute error by crop cycle and forecast horizon** &nbsp; <a href="figures/fig07_hourly.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 7 PDF"></a> <a href="results/hourly_errors.csv"><img align="middle" src="assets/csv.svg" alt="Figure 7 data CSV"></a>

The horizontal axis in Figure 7 shows the hour of observation according to the data logger. For example, in the two-hour forecast panels, the bar at 23 shows the mean absolute error of forecasts issued between 21:00 and 21:59 for relative humidity observed between 23:00 and 23:59.

At each observation time, we averaged the absolute errors across the four lookback windows. We then grouped these averages by hour of day over the two test days in each crop cycle. The orange bar marks the hour with the highest MAE. The numbers at the top of each panel give the hour and its MAE in percentage points.

For 10-minute forecasts, MAE peaked in the hour beginning at 00:00 in T1, 13:00 in T2, 23:00 in T3 and 22:00 in T4.

**For forecasts made 30 minutes, one hour and two hours ahead, MAE peaked between 23:00 and 23:59 in T1, T2 and T3 and between 22:00 and 22:59 in T4.** In T4, however, the two-hour forecasts had nearly identical MAEs in those two hours. MAE was 6.611 percentage points for the hour beginning at 22:00 and 6.574 for the hour beginning at 23:00, a difference of just 0.037 percentage points.

Across all four crop cycles, two-hour forecasts had an MAE of **7.823 percentage points** between 23:00 and 23:59 and **1.065 percentage points** across all other hours. At 39 of the 48 observation times between 23:00 and 23:59, forecasts from all four lookback windows ranked among the 10% of two-hour forecasts with the largest absolute errors.

> Large errors can recur at similar times of day even when the correlation with the most recent available error is weak. Across crop cycles and lookback windows, large errors tended to cluster between 22:00 and midnight.
>
> For two-hour forecasts, only 48 of the 1,104 test observations fell between 23:00 and 23:59. If the prediction intervals missed all 48 observations but covered every other observation, overall coverage would still be **95.7%**.
>
> **Even when overall coverage meets the target, prediction intervals may be less reliable during the hours when large forecast errors are concentrated.**

We selected the 23:00–23:59 period after examining the test results for each crop cycle. With only two test days per cycle, further evaluation is needed to determine whether large errors also cluster in this hour during other periods.

## Comparison of Prediction Intervals

SVR tended to overpredict relative humidity when forecast errors were large. As the forecast horizon increased, the absolute error of a new forecast became less strongly correlated with the most recent absolute error available at forecast time. Across crop cycles and lookback windows, large errors tended to cluster between 22:00 and midnight.

We examined how these error patterns affected the prediction intervals produced by the three conformal prediction methods. In particular, we assessed at which forecast horizon differences in performance first emerged and whether each method maintained the target coverage during hours when large errors clustered and during abrupt changes in relative humidity.

### Calibration Performance by Lookback Window and Forecast Horizon

![Coverage, mean interval width and Winkler score by lookback window and forecast horizon](figures/fig08_grid.svg)

**Fig. 8. Calibration performance by lookback window and forecast horizon** &nbsp; <a href="figures/fig08_grid.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 8 PDF"></a> <a href="results/interval_grid.csv"><img align="middle" src="assets/csv.svg" alt="Figure 8 data CSV"></a>

**Table 8. Overall performance of the three calibration methods** &nbsp; <a href="tables/table08_performance.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 8 PDF"></a> <a href="results/interval_summary.csv"><img align="middle" src="assets/csv.svg" alt="Table 8 CSV"></a>

![Overall performance of the three calibration methods](tables/table08_performance.svg)

<a href="results/interval_conditions.csv"><img align="middle" src="assets/csv.svg" alt="Results for all 192 conditions CSV"></a> Results for all 192 conditions

Figure 8 compares the three calibration methods across four lookback windows, each specifying how much past relative humidity data SVR used. The horizontal axis shows how far ahead SVR forecast relative humidity. Each point represents the mean across four crop cycles. The dashed gray line marks the 90% coverage target.

**Coverage** ranged from 88.68% to 90.85% for Split CP and from 89.49% to 90.67% for Rolling CP across the 16 combinations of lookback window and forecast horizon. ResCP coverage ranged from 85.62% to 86.99%, falling short of the target in all 16 combinations. When we examined individual crop cycles, ResCP achieved at least 90% coverage in 9 of the 64 conditions.

Some markers overlap because the estimates are close. Split CP and Rolling CP had exactly the same coverage in two cases. Both achieved 89.86% coverage for one-hour forecasts with a 10-minute lookback and 90.49% for two-hour forecasts with a one-hour lookback.

> **Even when coverage was identical, the two methods missed different observations.** For one-hour forecasts with a 10-minute lookback, each method covered 992 of the 1,104 observations. Both covered the same 984 observations. Split CP alone covered 8 additional observations, and Rolling CP alone covered 8 others. For two-hour forecasts with a one-hour lookback, [each method covered 10 observations that the other missed](results/paired_coverage.csv).

**Mean interval width** increased with the forecast horizon for all three methods. Within each condition, Split CP retains the interval width set during calibration throughout the test period. This width varies across conditions because changing the lookback window or forecast horizon changes the SVR errors used for calibration.

ResCP produced the narrowest intervals in all 16 combinations. For example, for two-hour forecasts with a one-hour lookback, mean interval widths were 8.60 percentage points for Split CP, 8.14 for Rolling CP and 6.33 for ResCP. Coverage was 90.49% for both Split CP and Rolling CP and 85.62% for ResCP.

**Winkler scores** were lowest for ResCP at the 10-minute and 30-minute horizons across all four lookback windows. For one-hour forecasts, ResCP had the lowest score only with a two-hour lookback. Split CP had the lowest score for the other three lookback windows and for all four lookback windows at the two-hour horizon.

> Despite falling short of the coverage target, ResCP had the lowest Winkler scores for 10-minute and 30-minute forecasts. The score accounts for both interval width and how far observations fall outside the interval. At these two horizons, ResCP’s narrower intervals kept its score lowest even after accounting for the penalties for missed observations. At the two-hour horizon, ResCP produced the narrowest intervals but had the highest Winkler score.
>
> Figure 6 showed that the correlation between the current absolute error and the most recent available absolute error decreased as the forecast horizon increased. To assess how much the delay in observing errors affected each method, we need to hold the forecasts fixed and vary only when the errors become available for calibration.

### Coverage and Interval Misses During Periods of High Forecast Error

Figure 7 showed that large errors tended to cluster between 22:00 and midnight. Across the four crop cycles, MAE peaked between 23:00 and 23:59 at all four forecast horizons. We therefore examined how often observed relative humidity fell outside the prediction intervals during that hour.

![Coverage and direction of interval misses from 23:00 to 23:59 by lookback window and forecast horizon](figures/fig09_night.svg)

**Fig. 9. Coverage and direction of interval misses from 23:00 to 23:59 by lookback window and forecast horizon** &nbsp; <a href="figures/fig09_night.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 9 PDF"></a> <a href="results/interval_night_grid.csv"><img align="middle" src="assets/csv.svg" alt="Figure 9 data CSV"></a>

**Table 9. Coverage and mean interval width from 23:00 to 23:59 and during other hours by forecast horizon** &nbsp; <a href="tables/table09_night.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 9 PDF"></a> <a href="tables/table09_night.csv"><img align="middle" src="assets/csv.svg" alt="Table 9 CSV"></a>

![Coverage and mean interval width by forecast horizon and hour of observation](tables/table09_night.svg)

<a href="results/interval_by_time.csv"><img align="middle" src="assets/csv.svg" alt="Results by time of day CSV"></a> Results by time of day

Figure 9 shows the percentages of observations that fell below the lower limit, within the interval and above the upper limit, from top to bottom. Each heatmap shows the 16 combinations of lookback window on the vertical axis and forecast horizon on the horizontal axis. Darker colors indicate higher percentages. For each method, the three percentages at the same position in the heatmaps sum to 100%, apart from rounding.

The value of *n* below each forecast horizon counts the observation times between 23:00 and 23:59 for which prediction intervals were available across the four crop cycles. On the final test day, the last forecast was issued at 22:00. For 10-minute and 30-minute forecasts, only the 24 observations from the first test night were available. On the second night, one-hour forecasts were available for 23:00 in each cycle, bringing the total to 28. Two-hour forecasts extended through the full hour on both nights, giving 48 observation times.

**Between 23:00 and 23:59, all three methods fell short of the 90% coverage target in all 16 combinations.** Split CP achieved the highest coverage of 58.33% for 10-minute forecasts with a two-hour lookback. Because the available observation times varied across horizons, we repeated the comparison using only the 24 observation times common to all four horizons. The highest coverage was again 58.33%.

For two-hour forecasts, observed relative humidity fell below the lower limit at the same 27 of 48 observation times for all three methods, regardless of the lookback window. With a one-hour lookback, the percentages of observations above the upper limit were 16.67% for Rolling CP, 25.00% for Split CP and 41.25% for ResCP. The corresponding coverage rates were 27.08%, 18.75% and 2.50%.

The 2.50% coverage for ResCP is the average of five runs at the same 48 observation times. Of the 240 prediction intervals across these runs, 6 contained the observed value.

Table 9 compares 23:00–23:59 with all other hours after averaging over the four lookback windows. **At every forecast horizon, all three methods had lower coverage between 23:00 and 23:59 than during other hours.** Split CP had the same mean interval width in both periods. Rolling CP produced narrower intervals between 23:00 and 23:59. During that hour, ResCP produced wider intervals for 10-minute and 30-minute forecasts and narrower intervals for one-hour and two-hour forecasts.

> In Figure 8, Split CP and Rolling CP both achieved 90.49% overall coverage for two-hour forecasts with a one-hour lookback. Yet between 23:00 and 23:59, Split CP covered 9 of the 48 observations and Rolling CP covered 13.
>
> **The difference came from how often observed humidity exceeded the upper limit.** Observations fell below the lower limit at the same times for both methods, but exceeded the upper limit 12 times for Split CP and 8 times for Rolling CP.

### Prediction Intervals During Drops and Rebounds in Relative Humidity

In the SVR comparison, **10-minute forecasts with a 30-minute lookback** yielded the lowest mean MAE and RMSE across the four crop cycles at 0.456 and 1.174 percentage points, respectively. Even under this condition, coverage between 23:00 and 23:59 was 25.0% for Split CP, 29.2% for Rolling CP and 36.7% for ResCP. We plotted the observations alongside the prediction intervals to identify when the intervals missed the observed values.

![Observed relative humidity and 10-minute prediction intervals with a 30-minute lookback](figures/fig10_examples.svg)

**Fig. 10. Observed relative humidity and 10-minute prediction intervals with a 30-minute lookback** &nbsp; <a href="figures/fig10_examples.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 10 PDF"></a> <a href="results/interval_examples.csv"><img align="middle" src="assets/csv.svg" alt="Figure 10 data CSV"></a>

Figure 10 shows relative humidity from 21:00 on the first test day to 01:00 the following morning in each crop cycle. The dark line traces the observations, and the shaded bands show the prediction intervals issued 10 minutes before each observation. Red dots mark observations outside the intervals. The pale yellow background highlights 23:00–23:59. Figure 9 averages the results of five ResCP runs, while Figure 10 shows the intervals from the first run, with seed 0.

At 23:00 on April 20 in T2, relative humidity had dropped to 44.64%. This observation fell below the lower limits of Split CP and Rolling CP. Only ResCP covered it. By 23:20, relative humidity had risen to 66.05%, exceeding the upper limits of Split CP and ResCP. Only Rolling CP covered this observation.

> Even in the setting where SVR had the lowest average forecast errors over the full test period, all three methods missed more than half of the observations between 23:00 and 23:59. In T2, different methods covered the observation during the drop and during the rebound.

## Analysis of Interval Misses During Abrupt Changes in Relative Humidity

In Figure 10, observations fell outside the prediction intervals during abrupt drops and rebounds even for 10-minute forecasts with a 30-minute lookback, the setting with the lowest average SVR errors. For two-hour forecasts in Figure 9, the same 27 observations fell below the lower limits of all three methods.

At [23:00 on the first test night of T2](results/diagnostics/example.csv), relative humidity was 16.48 percentage points below the forecast issued two hours earlier. At the same time the previous night, it had been 16.57 percentage points below the forecast. All three methods had access to that earlier error during calibration, yet all three missed the next drop.

We examined why a previous error of nearly the same magnitude had so little influence on the lower limits. We also traced how each method used past errors to set its limits as humidity rose again, when only some intervals covered the observations.

### 1. Coverage by Direction and Magnitude of Humidity Change

Figure 5 showed that large SVR errors tended to be overpredictions. We examined how often humidity fell below the prediction intervals during abrupt drops and compared coverage during drops and rises.

Each forecast horizon had 1,104 test observations. Forecasts issued at the same time target different observations at different horizons. To compare the methods against the same humidity readings, we used the 1,060 observation times common to all four horizons.

Relative humidity fell by at least 5 percentage points over the preceding 30 minutes at 27 observation times and rose by at least that much at 21. A single sustained drop can span several consecutive observations, so the 27 observations may include multiple readings from the same event.

![Coverage by change in relative humidity over 30 minutes](figures/fig11_changes.svg)

**Fig. 11. Coverage by change in relative humidity over 30 minutes** &nbsp; <a href="figures/fig11_changes.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 11 PDF"></a> <a href="results/diagnostics/direction.csv"><img align="middle" src="assets/csv.svg" alt="Figure 11 CSV"></a>

**Table 10. Coverage by change in relative humidity over 30 minutes** &nbsp; <a href="tables/table10_changes.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 10 PDF"></a> <a href="tables/table10_changes.csv"><img align="middle" src="assets/csv.svg" alt="Table 10 CSV"></a>

![Coverage by change in relative humidity over 30 minutes](tables/table10_changes.svg)

When relative humidity changed by less than 5 percentage points in either direction over 30 minutes, mean coverage ranged from 90.65% to 93.72% across methods. For rises of at least 5 percentage points, coverage ranged from 47.14% to 60.12%. For drops of that magnitude, it ranged from 4.17% to 8.24%.

For [30-minute forecasts](results/diagnostics/matched_change.csv), **all 27 observations following a drop of at least 5 percentage points fell below the lower limits of all three methods.** At this horizon, the change occurred over the forecast period itself. For a forecast issued at 22:30 for 23:00, for example, we measured the change from 22:30 to 23:00.

For two-hour forecasts, we examined all 4,416 forecasts across 1,104 observation times and four lookback windows. All three methods missed 347 of the 442 forecasts in the [top 10% by absolute SVR error](results/diagnostics/shared_failures.csv). They jointly missed only 3 of the remaining 3,974 forecasts. We counted a ResCP miss here only when all five runs missed the observation.

> At the same threshold of 5 percentage points over 30 minutes, coverage was lower during drops than during rises. At the 30-minute horizon, none of the methods set the lower limit low enough to cover any of the 27 observations following a drop.

### 2. Effects of Updating Calibration Errors on Coverage by Crop Cycle

Overall coverage in Figure 8 was 89.78% for Split CP and 90.13% for Rolling CP, a difference of just 0.35 percentage points. We paired the two methods on all 17,664 forecasts to count how often replacing older errors with recent ones brought an observation inside the interval and how often it moved an observation outside.

![Observations gained and lost when switching from Split CP to Rolling CP](figures/fig12_switch.svg)

**Fig. 12. Observations gained and lost when switching from Split CP to Rolling CP** &nbsp; <a href="figures/fig12_switch.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 12 PDF"></a> <a href="results/diagnostics/rolling_switch.csv"><img align="middle" src="assets/csv.svg" alt="Figure 12 CSV"></a>

**Table 11. Absolute errors and coverage by crop cycle and calibration method** &nbsp; <a href="tables/table11_cycles.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 11 PDF"></a> <a href="tables/table11_cycles.csv"><img align="middle" src="assets/csv.svg" alt="Table 11 CSV"></a>

![Absolute errors and coverage by crop cycle and calibration method](tables/table11_cycles.svg)

The [250th absolute error](results/diagnostics/scale_check.csv) in Table 11 is the 250th smallest of the 276 absolute errors in each condition. Split CP subtracts this calibration value from the SVR forecast to set the lower limit and adds it to set the upper limit. After testing, we computed the same statistic for the test period to assess how well the calibration width matched subsequent errors.

T2 had the highest [test MAE for SVR](results/diagnostics/trials.csv) at 0.99 percentage points, yet it also had the highest Split CP coverage at 93.23%. In T2, the 250th absolute error averaged 3.55 percentage points during calibration and 2.49 during testing.

Of the 205 observations that only Rolling CP covered, 170 came from T4. Of the 144 observations that only Split CP covered, 132 came from T1.

- **T4** — Switching to Rolling CP increased mean width from 3.16 to 4.80 percentage points and coverage from 84.26% to 88.00%.
- **T1** — Switching to Rolling CP reduced mean width from 6.38 to 4.62 percentage points and coverage from 91.30% to 88.47%.

> Rolling CP covered 61 more observations overall. In T4, widening the intervals brought coverage closer to 90%. In T1, narrowing them moved coverage slightly farther from the target.

### 3. Comparing Forecasts at Matched Observation Times

In Figure 9, the two-hour forecasts included all observations from 23:00 to 23:59 on the final test day. The 10-minute forecasts included none of them. Since errors were unusually large during that hour, the mix of observation times could affect comparisons across horizons. We repeated the analysis in Figure 8 using the 1,060 observation times common to all four horizons.

**Table 12. Coverage by lookback window** &nbsp; <a href="tables/table12_lookback.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 12 PDF"></a> <a href="tables/table12_lookback.csv"><img align="middle" src="assets/csv.svg" alt="Table 12 CSV"></a>

![Coverage by lookback window](tables/table12_lookback.svg)

The [lookback window](results/diagnostics/matched_lookback.csv) in Table 12 specifies how much humidity history SVR used. Each calibration method still used 276 errors at every lookback length. Extending the lookback from 10 minutes to two hours reduced the mean ResCP interval width from 4.23 to 3.70 percentage points. Coverage rose from 87.71% to 88.00% and remained below target.

**Table 13. Coverage and lowest Winkler score by forecast horizon** &nbsp; <a href="tables/table13_horizons.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 13 PDF"></a> <a href="tables/table13_horizons.csv"><img align="middle" src="assets/csv.svg" alt="Table 13 CSV"></a>

![Coverage and lowest Winkler score by forecast horizon](tables/table13_horizons.svg)

Using [all available observation times](results/interval_horizons.csv), ResCP coverage fell from 86.81% at the 10-minute horizon to 85.98% at the two-hour horizon. Using only [matched observation times](results/diagnostics/matched_horizon.csv), it rose from 87.59% to 88.67%.

For one-hour forecasts, Split CP had the lowest Winkler score across all observations, while ResCP had the lowest score for matched observations. For two-hour forecasts, Split CP still had the lowest score after matching at 13.40, followed by Rolling CP at 13.44 and ResCP at 14.02.

> The decline in ResCP coverage with increasing forecast horizon in Figure 8 did not persist after matching observation times. The observation times included in the comparison therefore matter when interpreting the apparent effect of the forecast horizon.

### 4. Effect of Delayed Error Feedback

In Figure 6, the [correlation with the most recent available absolute error](results/acf_mean.csv) was 0.54 for 10-minute forecasts and 0.04 for two-hour forecasts. Increasing the horizon changes both the delay before an error becomes available and the errors SVR makes.

We held the 10-minute SVR forecasts fixed and varied only [when each error became available for calibration](results/diagnostics/feedback.csv). For example, the error of a forecast issued at 14:00 for 14:10 can be calculated at 14:10. We compared using it immediately with waiting until 16:00. In both cases, we excluded the first 12 forecast times in each condition and evaluated the remaining 264.

**Table 14. Effects of delayed feedback on 10-minute forecasts** &nbsp; <a href="tables/table14_feedback.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 14 PDF"></a> <a href="tables/table14_feedback.csv"><img align="middle" src="assets/csv.svg" alt="Table 14 CSV"></a>

![Effects of delayed feedback on 10-minute forecasts](tables/table14_feedback.svg)

Split CP uses no new test errors, so all three metrics in Table 14 remained unchanged. Delaying feedback by 1 hour and 50 minutes increased the Winkler score from 6.52 to 6.63 for Rolling CP and from 5.70 to 6.50 for ResCP. For ResCP, mean width increased from 1.81 to 2.18 percentage points even as coverage fell from 87.64% to 87.29%.

For 30-minute forecasts, ResCP coverage changed little, from 87.36% to 87.41%. Mean width increased from 2.97 to 3.49 percentage points and the Winkler score rose from 10.31 to 11.15.

> Delaying feedback raised the Winkler scores of both Rolling CP and ResCP even for 10-minute forecasts. This experiment isolates the effect of delay on short-horizon forecasts. It cannot establish how much of the error at the two-hour horizon is attributable to delay alone.

#### Interval Width After Observing a Humidity Drop

We examined how quickly each method widened newly issued intervals after a sharp drop in relative humidity. For each crop cycle, we set time zero at the first reading after 21:00 that was at least 5 percentage points below the reading 30 minutes earlier. We used the first test night because it provided two hours of follow-up.

![Width of newly issued two-hour prediction intervals relative to the time of drop detection](figures/fig13_response.svg)

**Fig. 13. Width of newly issued two-hour prediction intervals relative to the time of drop detection** &nbsp; <a href="figures/fig13_response.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 13 PDF"></a> <a href="results/diagnostics/response.csv"><img align="middle" src="assets/csv.svg" alt="Figure 13 CSV"></a>

**Table 15. Two-hour prediction interval widths before and after detection of a humidity drop** &nbsp; <a href="tables/table15_response.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 15 PDF"></a> <a href="tables/table15_response.csv"><img align="middle" src="assets/csv.svg" alt="Table 15 CSV"></a>

![Two-hour prediction interval widths before and after detection of a humidity drop](tables/table15_response.svg)

The horizontal axis in Figure 13 shows when forecasts were issued relative to detection. At 0 minutes, the methods had just observed the drop and issued intervals for two hours ahead. At −10 minutes, they had issued the preceding set of intervals.

At detection, 50% of ResCP intervals were at least 10% wider than the intervals issued 10 minutes earlier. Neither Split CP nor Rolling CP reached that threshold in any case. Two hours after detection, the proportions relative to the same baseline were 96.25% for ResCP, 25% for Rolling CP and 0% for Split CP. We also examined [intervals issued six hours earlier](results/diagnostics/earlier_window.csv) and the [first time each interval widened by at least 10%](results/diagnostics/first_widening.csv).

> ResCP often widened its intervals as soon as the drop became visible. But a two-hour interval issued at 23:00 applies to 01:00 the following day. **To cover the observation at 23:00, the lower limit of the interval issued at 21:00 had to be low enough.**

### 5. Misses Below and Above the Interval Before and After a Rebound

For two-hour forecasts in Figure 9, 56.25% of observations fell below the lower limit for all three methods. They missed the same observations on the lower side, yet the percentages above the upper limit were 17.19% for Rolling CP, 25.00% for Split CP and 40.31% for ResCP. We examined whether these upper-limit misses clustered as humidity rose again.

We used **two-hour forecasts** because they covered the full hour from 23:00 to 23:59 on both test nights. The 48 observations during this hour accounted for 4.35% of the 1,104 observation times but a much larger [share of the total Winkler score](results/diagnostics/night_share.csv). Their shares were 24.55% for Split CP, 26.02% for Rolling CP and 30.96% for ResCP.

We defined the rebound as the first time relative humidity rose at least 5 percentage points above the lowest reading recorded since the drop began. Of the 48 observations from 23:00 to 23:59, 25 preceded the rebound, including periods when humidity remained low. The other 23 fell between the first rebound reading and 23:50, inclusive.

![Coverage and distances from the SVR forecast to the interval limits before and after the rebound](figures/fig14_rebound.svg)

**Fig. 14. Coverage and distances from the SVR forecast to the interval limits before and after the rebound** &nbsp; <a href="figures/fig14_rebound.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 14 PDF"></a> <a href="results/diagnostics/phase.csv"><img align="middle" src="assets/csv.svg" alt="Figure 14 CSV"></a>

**Table 16. Coverage and lower- and upper-limit misses before and after the rebound** &nbsp; <a href="tables/table16_rebound.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 16 PDF"></a> <a href="tables/table16_rebound.csv"><img align="middle" src="assets/csv.svg" alt="Table 16 CSV"></a>

![Coverage and lower- and upper-limit misses before and after the rebound](tables/table16_rebound.svg)

In Figure 14, the distance from the SVR forecast to the lower limit shows how far humidity can fall below the forecast while remaining inside the interval. The distance to the upper limit shows how far it can rise above the forecast.

**Before the rebound, all 25 observations fell below the lower limits of all three methods.** After the rebound, the share below the lower limit fell to 8.70% for every method. The share above the upper limit reached 35.87% for Rolling CP, 52.17% for Split CP and 84.13% for ResCP.

After the rebound, the upper limit averaged 4.26 percentage points above the SVR forecast for Rolling CP, 3.50 for Split CP and 1.25 for ResCP. The ResCP interval extended an average of 3.44 percentage points below the forecast but only 1.25 above it.

Setting the [rebound threshold](results/diagnostics/rebound_check.csv) to 3, 5 or 7 percentage points yielded 24, 23 or 22 post-rebound observations, respectively. At every threshold, Rolling CP had the highest mean coverage, followed by Split CP and ResCP.

> The [results by crop cycle](results/diagnostics/phase_trial.csv) show how much T4 contributed to the average advantage of Rolling CP. In T4, post-rebound coverage was 50% for Rolling CP and 10% for Split CP. In T2, Split CP led by 2.78 percentage points. The methods tied in T3, and T1 had no rebound during this hour.

#### Influence of Large Historical Errors on Interval Limits

We examined how much a large error on a previous night could lower the prediction limit for a subsequent drop.

Split CP and Rolling CP use the 250th smallest of 276 absolute errors as the distance from the forecast to either limit. Suppose observed humidity falls 10 percentage points below the SVR forecast. To cover that observation, the 250th absolute error must be at least 10 percentage points. This means that **at least 27 errors**, those ranked 250th through 276th, **must be at least 10 percentage points**.

The 25 pre-rebound observations and four lookback windows yielded 100 forecasts. For each forecast, we counted [past absolute errors at least as large as the current absolute error](results/diagnostics/history_rank.csv). The average count was 12.50 for Split CP and 9.92 for Rolling CP. Only 2 forecasts for Split CP and 3 for Rolling CP had no such errors in their calibration history. Neither method reached 27 in any case.

> Most calibration histories contained errors at least as large as the error during the drop. They occurred too infrequently to raise the 250th absolute error enough to cover the observation.

ResCP assigns unequal weights to historical errors, so we also measured their combined weight. Before the rebound, past residuals at or below the observed residual received an average of 2.00% of the weight. After the rebound, past residuals at or above the observed residual received 10.15%. We measured these shares before resampling. The resampled errors determined the actual interval limits.

We examined [960 sets of weights](results/diagnostics/weights.csv) across 48 observation times, four lookback windows and five initializations. Every set included the error from the same time on the previous day. That single error received 0.41% of the weight on average. The full window extending 30 minutes before and after that time received 2.73% in total. The same window received 2.64% with recency weighting alone and 2.45% with uniform weights.

We recalculated the intervals [after excluding this window on the previous day](results/diagnostics/remove_day.csv). For Split CP and Rolling CP, we recalculated the quantile rank using the remaining sample size. For ResCP, we held the reservoir state fixed and rescaled the remaining weights to sum to 1.

Coverage from 23:00 to 23:59 remained at 18.75% for Split CP, fell from 26.56% to 20.83% for Rolling CP and fell from 3.44% to 1.67% for ResCP.

> The drop in coverage after removing these records suggests they helped Rolling CP and ResCP cover some observations. Even with similarity weighting, ResCP assigned the previous day’s window only 0.28 percentage points more weight on average than uniform weighting did.

#### The Drop and Rebound on the First Test Night of T2

On April 20 in T2, humidity was low at 23:00 and had risen again by 23:30. Figure 10 showed 10-minute forecasts with a 30-minute lookback. Table 17 examines the same night using two-hour forecasts with a one-hour lookback. The intervals for 23:00 and 23:30 were issued at 21:00 and 21:30, respectively. We show ResCP results for seed 0.

**Table 17. Residuals and distances from the SVR forecast to the interval limits in T2** &nbsp; <a href="tables/table17_example.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 17 PDF"></a> <a href="tables/table17_example.csv"><img align="middle" src="assets/csv.svg" alt="Table 17 CSV"></a>

![Residuals and distances from the SVR forecast to the interval limits in T2](tables/table17_example.svg)

At 23:00, observed humidity was 16.48 percentage points below the forecast. Both Split CP and Rolling CP had only 3 past absolute errors of that magnitude or larger, well short of the 27 needed. ResCP assigned 0.44% of the weight to the error at the same time the previous day. The lower limits extended only 3.94, 3.88 and 4.09 percentage points below the forecast for Split CP, Rolling CP and ResCP, respectively. All three missed the observation.

At 23:30, observed humidity was 0.81 percentage points above the forecast. The upper limits of Split CP and Rolling CP extended 3.94 and 3.78 percentage points above the forecast, respectively. ResCP allowed 4.00 percentage points below the forecast but only 0.22 above it.

> The ResCP interval was 4.22 percentage points wide, yet an observation just 0.81 percentage points above the forecast exceeded its upper limit. This led us to examine how many more observations the intervals could cover if we shifted their centers while keeping their widths fixed.

### 6. Effects of Error Selection and Interval Construction on ResCP Coverage After a Rebound

To examine why ResCP missed so many observations after the rebound, we tested how its error selection and interval construction affected coverage. We first reproduced the original limits for all 320 runs across 64 conditions and five seeds. We then [changed one step at a time](replay_components.py) and compared each variant with the original ResCP results.

![Effects of changing interval construction at the same post-rebound observation times](figures/fig15_replay.svg)

**Fig. 15. Effects of changing interval construction at the same post-rebound observation times** &nbsp; <a href="figures/fig15_replay.pdf"><img align="middle" src="assets/pdf.svg" alt="Figure 15 PDF"></a> <a href="results/diagnostics/component.csv"><img align="middle" src="assets/csv.svg" alt="Figure 15 CSV"></a>

**Table 18. Post-rebound performance of ResCP variants** &nbsp; <a href="tables/table18_variants.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 18 PDF"></a> <a href="tables/table18_variants.csv"><img align="middle" src="assets/csv.svg" alt="Table 18 CSV"></a>

![Post-rebound performance of ResCP variants](tables/table18_variants.svg)

Post-rebound coverage was 7.17% for ResCP and ranged from 6.52% to 7.61% [across seeds](results/diagnostics/component_seed.csv). Removing only similarity weighting raised coverage to 7.83%. Removing only recency weighting raised it to 17.83%.

**Centering each interval on the SVR forecast while preserving its width raised coverage from 7.17% to 27.61%, a gain of 20.43 percentage points.** For the 23:30 example in Table 17, the interval would retain its width of 4.22 percentage points and extend about 2.11 percentage points on either side of the forecast. It would then cover the observation 0.81 percentage points above the forecast.

Keeping the original center and adopting the Rolling CP width at each observation time increased mean width from 4.69 to 8.53 percentage points and raised coverage to 38.26%. We tested each change separately against the original intervals, so the two gains cannot be added.

The equal-tail variant in Table 18 used the 5th and 95th percentiles of the signed residuals. These percentiles can lie at unequal distances from zero. Using absolute errors from the same sample to construct symmetric intervals around the SVR forecast yielded 40.43% post-rebound coverage.

> After a rebound, shifting the center or increasing the width improved coverage more than removing similarity weighting alone. The gain from shifting the center at fixed width suggests that placing the upper limit too close to the forecast contributed to the misses.
>
> Across the [full test period](results/diagnostics/components_overall.csv), symmetric intervals based on absolute errors from the same sample raised coverage from 86.47% to 90.09%. Mean width also increased from 3.89 to 5.40 percentage points, and the Winkler score worsened from 11.85 to 12.19.

### 7. Coverage From 23:00 to 23:59 in Additional T3 Test Periods

We checked whether the three methods also missed the same observations during this hour on other nights. We searched for complete eight-day windows after the original eight days. Only T3 provided two additional windows that overlapped neither the original period nor each other.

In each window, we retrained SVR on the first four days, calibrated on the next two and tested on the last two. The two windows, four lookback lengths, four forecast horizons and three methods yielded [96 additional conditions](results/diagnostics/repeat_periods.csv). We excluded them from the original overall averages.

**Table 19. Two-hour forecast coverage by time of day in additional T3 test periods** &nbsp; <a href="tables/table19_replication.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 19 PDF"></a> <a href="tables/table19_replication.csv"><img align="middle" src="assets/csv.svg" alt="Table 19 CSV"></a>

![Two-hour forecast coverage by time of day in additional T3 test periods](tables/table19_replication.svg)

Table 19 reports the two-hour forecasts for the two additional periods. On July 26–27 and August 5–6, **all 24 observations between 23:00 and 23:59 fell below the lower limits of all three methods.** Coverage during the remaining hours ranged from 88.47% to 93.66%.

On all four nights, the [first rebound occurred at midnight](results/diagnostics/repeat_clock.csv). In chronological order, midnight coverage was 100%, 100%, 75% and 0% for both Split CP and Rolling CP, and 5%, 100%, 5% and 0% for ResCP. At each midnight, coverage is the share of intervals across the four lookback windows that contained the observation, averaged over five runs for ResCP.

> All three methods again missed observations while humidity remained low. Since none of these nights saw a rebound before midnight, they could not confirm the ranking of the methods after a rebound during the 23:00–23:59 period.

### Scope and Limitations of the Analysis

We used relative humidity measurements from one indoor farm. We selected the 23:00–23:59 period after identifying when large errors clustered in the test data. We could not determine whether lighting or other control equipment contributed to the drops.

We identified drops and rebounds retrospectively from the observations. The changes to interval center and width help explain why the original intervals missed observations. We did not test whether a method could anticipate a rebound at forecast time and achieve the same gains in practice.

[Reproduction instructions](#reproducibility) describe the analysis steps. The [diagnostic results](results/diagnostics) include [hourly results](results/diagnostics/by_hour.csv), [lookback and horizon combinations](results/diagnostics/matched.csv), [variants by crop cycle](results/diagnostics/component_trial.csv), [weights by cycle](results/diagnostics/weights_trial.csv) and [weights by seed](results/diagnostics/weights_seed.csv).

## Comparison with Prior Work

We compared our findings across four crop cycles and two additional periods in T3 with research on greenhouse forecasting and conformal prediction for time series.

### Overall Coverage and Coverage During Abrupt Changes

A [probabilistic forecasting study of greenhouse microclimates](https://doi.org/10.3390/agriculture15232461) evaluated the coverage of 90% prediction intervals for temperature, relative humidity and carbon dioxide concentration. [Bhatnagar et al.](https://proceedings.mlr.press/v202/bhatnagar23a.html) examined how performance over short intervals can diverge from performance over the full evaluation period.

In Figure 11, coverage fell below 10% for all three methods when humidity dropped by at least 5 percentage points in 30 minutes. **We identified these drops after observing humidity.** Coverage for this subset describes performance during observed drops. It cannot establish a coverage guarantee for a time window specified in advance.

> For indoor farm monitoring, overall coverage can obscure both how often intervals miss abrupt changes and how far observations fall outside their limits.

### Selecting Historical Errors by Time of Day and Similarity

[ResCP, introduced by Neglia et al.](https://arxiv.org/abs/2510.05060v3), assigns more weight to past errors when the reservoir state resembles the current state. [Nardone](https://arxiv.org/abs/2612.38862) compared grouping the same errors by time of day and by learned state. Grouping by time of day yielded lower Winkler scores on some datasets where large errors recurred at regular hours.

In our study, ResCP assigned an average of 2.73% of the weight to the 30 minutes on either side of the same time the previous day, including that time. Removing these records reduced coverage between 23:00 and 23:59 for Rolling CP and ResCP and left Split CP coverage unchanged. Whether increasing their weight would improve performance remains an open question.

### Timing of Error Feedback and Interval Updates

[Wang and Hyndman](https://arxiv.org/abs/2410.13115) address both the delay in observing multi-step forecast errors and the dependence between errors over time. In Figure 13, ResCP widened newly issued intervals soon after a drop was observed. The interval issued two hours earlier for the drop itself remained unchanged.

> A method can respond quickly to new errors and still miss the onset of a drop. Assessing anticipation requires examining the interval issued before the change.

### Interval Width, Placement and Direction of Misses

[Cuonzo and Deliu](https://arxiv.org/abs/2606.18199) adjust the probabilities of missing below and above the interval separately. [Jin et al.](https://arxiv.org/abs/2608.10553) select similar historical errors, construct asymmetric intervals and calibrate the remaining errors. These approaches motivate examining how error selection and interval placement each contribute to coverage.

After the rebound in Figure 14, 8.70% of observations fell below the lower limit for every method, while upper-limit misses ranged from 35.87% to 84.13%. In Figure 15, recentering ResCP intervals at fixed width improved coverage by 20.43 percentage points. This result concerns our ResCP analysis. We did not evaluate the methods from the two cited studies on this dataset.

This comparison draws on selected studies of greenhouse microclimates and conformal time series forecasting. The arXiv links refer to public manuscripts. Among the studies reviewed, we found no direct comparison of these three methods during drops and rebounds under the same indoor farm conditions.

## Findings and Limitations

**Rolling CP came closest to the 90% coverage target overall, yet it missed all 25 observations before the rebound between 23:00 and 23:59.** Split CP and ResCP also missed all 25. The distance below the lower limit reveals a difference that coverage alone cannot show.

**Table 20. Overall performance and interval misses before and after the rebound** &nbsp; <a href="tables/table20_summary.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 20 PDF"></a> <a href="tables/table20_summary.csv"><img align="middle" src="assets/csv.svg" alt="Table 20 CSV"></a>

![Overall performance and interval misses before and after the rebound](tables/table20_summary.svg)

The first two rows summarize [all 192 conditions](results/interval_summary.csv). The last two rows cover only [two-hour forecasts for 23:00–23:59](results/diagnostics/phase.csv). All 25 pre-rebound observations fell below the lower limit, so we also report the mean distance below it. We calculated this distance by dividing the mean miss penalty in the CSV field `penalty` by 20. The post-rebound comparison includes 23 observation times.

### Performance Across Forecast Horizons

ResCP had the lowest mean Winkler score for 10- and 30-minute forecasts. At one hour, Split CP scored slightly lower than ResCP when we compared [forecasts issued at the same times](results/interval_horizons.csv), 13.82 versus 13.83. When we compared [forecasts for the same observation times](results/diagnostics/matched_horizon.csv), ResCP scored lower than Split CP, 12.20 versus 12.42. **At two hours, ResCP had the highest mean Winkler score of the three methods in both comparisons.**

### Findings by Calibration Method

- **Split CP** kept its calibration width fixed. Before the rebound, it produced the widest intervals and the smallest mean distance below the lower limit. In T4, large errors became more common during testing than during calibration, and coverage reached only 84.26%.
- **Rolling CP** raised coverage in T4 to 88.00%. In T1, the intervals narrowed and coverage fell from 91.30% to 88.47%. Rolling CP had the highest mean post-rebound coverage, although Split CP led in T2 and the two methods tied in T3.
- **ResCP** produced the narrowest intervals overall and quickly widened new intervals after a drop was observed. After the rebound, its upper limit averaged just 1.25 percentage points above the forecast. Centering the intervals on the SVR forecast at fixed width raised coverage from 7.17% to 27.61%.

> Before the rebound, all three methods had 0% coverage, yet the mean distance below the lower limit differed by as much as 2.56 percentage points across methods. Reporting this distance shows the severity of misses during a drop.

### Factors Affecting Coverage After the Rebound

Across the 23 post-rebound observations between 23:00 and 23:59, two-hour forecasts achieved 55.43% coverage with Rolling CP and 39.13% with Split CP. T4 accounted for 10 of these observations. When we excluded T4 from the [cycle-level results](results/diagnostics/phase_trial.csv) and recalculated coverage over the remaining 13 observations, the ranking reversed. Split CP covered 61.54% and Rolling CP covered 59.62%.

For the same 23 observations, we [removed each weighting component of ResCP separately](results/diagnostics/component.csv). Relative to the original ResCP intervals, coverage increased by 0.65 percentage points without similarity weighting and by 10.65 percentage points without recency weighting. Centering the original intervals on the SVR forecasts while preserving their widths increased coverage by 20.43 percentage points.

> During the observed rebounds, removing recency weighting or shifting the interval center improved coverage more than removing similarity weighting.

### Additional Evaluation and Limits to Generalization

On four additional nights in T3, all 24 observations between 23:00 and 23:59 again fell below every method’s lower limit. **These nights confirmed the common pattern of misses before the rebound.** Because humidity first rebounded at midnight on all four nights, we could not assess the post-rebound ranking during the preceding hour.

The comparison used four crop cycles at one facility and a common set of SVR forecasts. Several consecutive 10-minute readings can belong to the same drop, so 25 observation times need not represent 25 separate events. Coverage within phases defined from observed humidity provides limited evidence about other facilities or forecasting models.

> At this indoor farm, even methods with overall coverage close to 90% frequently missed sharp drops in relative humidity. To assess interval reliability in smart farming, we recommend reporting overall coverage alongside **how far observations fell below the lower limit during drops and how often they exceeded the upper limit after rebounds as interval width and position varied**.

## Future Research

> **Can two-hour forecasts reduce the distance that humidity falls below the lower limit during rare but recurring drops while preserving the usual interval width?**

For Split CP and Rolling CP, errors of comparable magnitude occurred too rarely to set the interval width. ResCP assigned an average weight of 0.41% to the error at the same time on the previous day. A follow-up study could examine how to use such records at forecast time.

The evaluation should use only information available when issuing a forecast and measure both the frequency and magnitude of lower-limit misses during drops. Tracking typical interval width and upper-limit misses after rebounds would help determine whether any gains came from consistently widening intervals or shifting them downward. Developing a new method and testing it at other facilities remain future work.

## Reproducibility

Run the following commands from the repository root using **Python 3.12**.

```sh
python -m pip install pandas==3.1.2
python inspect_data.py
python make_windows.py
```

These commands download the source data and create 12 CSV files for training, calibration and testing in `data/windows/`.

To reproduce model selection and generate forecasts and errors for all 64 conditions, run the following commands.

```sh
python -m pip install scikit-learn==1.10.0 lightgbm==4.7.0
python validate_models.py
python predict_svr.py
```

The following commands compute and verify the prediction intervals. The full experiment records require about 1.3 GB of local storage.

```sh
python run_intervals.py
python check_intervals.py
```

The checks verify that changing future observations leaves earlier intervals unchanged. They also reconstruct the intervals from saved weights and errors and compare the resulting metrics for each method.

Use the saved forecasts to analyze the three methods, repeat the evaluation on additional periods and regenerate the 15 figures and 23 tables.

```sh
python -m pip install matplotlib==3.11.2
python diagnose_intervals.py
python replay_components.py
python repeat_periods.py
python make_figures.py
python plot_intervals.py
python plot_diagnostics.py
python plot_workflow.py
python make_tables.py
```

Figures and tables are saved in `figures/` and `tables/`. Detailed results are available as CSV files in `results/`. Regenerating the Korean SVG tables requires a Korean font such as Malgun Gothic or Noto Sans KR. The PDF icons below figures and above tables open numbered copies with English captions. After preprocessing, the 10-minute averages for each crop cycle used in Figure 2 are available in `data/`.

<details>
<summary>Guide to result files</summary>

**Table 21. Guide to experimental results** &nbsp; <a href="tables/table21_files.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 21 PDF"></a>

![Guide to experimental results](tables/table21_files.svg)

<details>
<summary>Direct links to CSV files</summary>

[interval_summary.csv](results/interval_summary.csv) | [interval_conditions.csv](results/interval_conditions.csv) | [interval_runs.csv](results/interval_runs.csv) | [interval_horizons.csv](results/interval_horizons.csv) | [interval_grid.csv](results/interval_grid.csv) | [interval_trials.csv](results/interval_trials.csv) | [rescp_seeds.csv](results/rescp_seeds.csv) | [rescp_pairs.csv](results/rescp_pairs.csv) | [interval_night_trials.csv](results/interval_night_trials.csv) | [interval_by_time.csv](results/interval_by_time.csv) | [model_selection.csv](results/model_selection.csv) | [svr_metrics.csv](results/svr_metrics.csv) | [input_horizon.csv](results/input_horizon.csv) | [error_direction.csv](results/error_direction.csv) | [error_quantiles.csv](results/error_quantiles.csv) | [acf_by_condition.csv](results/acf_by_condition.csv) | [hourly_errors.csv](results/hourly_errors.csv) | [acf_mean.csv](results/acf_mean.csv) | [acf_grid.csv](results/acf_grid.csv)

</details>

In the time-of-day files, `all` includes all observation times available at each horizon. The `shared` subset includes only times common to all four horizons. The fields `below_pct` and `above_pct` give the percentages of observations below the lower limit and above the upper limit, respectively. Split CP and Rolling CP use the seed label `-1`.

In the detailed ResCP files, `states` stores the reservoir states at forecast time, `past` gives the row indices of historical records and `draws` gives the positions sampled within those records. Use `origin` and `target_time` to locate the records in time.

In the CSV files, `lookback` and `horizon` count 10-minute steps. The fields `horizon_minutes` and `lag_minutes` are in minutes.

In the detailed files, `origin` is the forecast issue time and `target_time` is the observation time. The field `residual` is the observation minus the forecast. A positive residual means observed humidity exceeded the forecast.

</details>

## Licenses

**Table 22. Licenses for research materials and code** &nbsp; <a href="tables/table22_licenses.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 22 PDF"></a> &nbsp; [MIT](LICENSE-MIT) | [CC BY 4.0](LICENSE-CC-BY-4.0)

![Licenses for research materials and code](tables/table22_licenses.svg)

When reusing the research materials, credit [this repository by SeungMin Lee](https://github.com/lsngmin/indoor-climate-cp), link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and indicate any changes.

Jean Pompeo published the [original dataset on Mendeley Data in 2023](https://doi.org/10.17632/rmvgvkg8vn.1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We averaged relative humidity readings over 10-minute intervals and selected a continuous segment for each crop cycle.

We consulted [Roberto Neglia’s official ResCP implementation](https://github.com/RobertoNeglia/reservoir-conformal-prediction/tree/1d8e560b77890ee1fc7acad591d33b7b3e4b694f), released under the MIT License. The repository includes the [original copyright notice and license](third-party/ResCP-LICENSE.txt).
