# Multi-Horizon Conformal Prediction for Indoor Farm Relative Humidity Forecasting: A Comparative Empirical Analysis of Temporal Miscalibration, Directional Miscoverage, and Interval Adaptivity under Abrupt Humidity Transitions

![Zenodo DOI 발급 전](assets/doi.svg) [![인용 정보 CFF](assets/cite.svg)](CITATION.cff) [![한국어](assets/ko.svg)](README.ko.md)

**SeungMin Lee** &nbsp; <a href="https://orcid.org/0009-0004-3054-4196"><img align="middle" src="assets/orcid.svg" alt="ORCID 0009-0004-3054-4196"></a> <a href="https://scholar.google.com/citations?user=TU0-UfQAAAAJ&amp;hl=ko"><img align="middle" src="assets/scholar.svg" alt="Google Scholar"></a> <a href="mailto:lsngmin@naver.com"><img align="middle" src="assets/email.svg" alt="Email SeungMin Lee"></a><br>
Department of Smart City, Catholic Kwandong University, Republic of Korea<br>
*Project work in food technology and smart farming*

[![Mendeley Data 원본 데이터](assets/dataset.svg)](https://doi.org/10.17632/rmvgvkg8vn.1) [![예측구간 비교 코드](assets/intervals.svg)](run_intervals.py) [![전체 실험 결과 CSV](assets/results.svg)](results/) [![전체 그림 SVG 및 PDF](assets/figures.svg)](figures/) [![코드 MIT](assets/license.svg)](LICENSE-MIT) [![연구 자료 CC BY 4.0](assets/research-license.svg)](LICENSE-CC-BY-4.0)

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

## 상대습도 급변 시 예측구간을 벗어난 원인 분석

과거 30분간의 상대습도 데이터를 입력하여 10분 뒤의 상대습도를 예측한 경우 SVR의 평균 예측 오차가 가장 작았습니다. 그림 10에서는 이 조건에서도 상대습도가 급격히 하락하거나 반등할 때 실제 관측값이 예측구간을 벗어나는 모습을 확인했습니다. 그림 9에서 2시간 뒤 예측을 보면 세 기법 모두 같은 27개 시점에서 실제 상대습도가 하한보다 낮았습니다.

특히 [T2의 첫 평가일 밤 11시](results/diagnostics/example.csv)에는 실제 상대습도가 2시간 전 SVR 예측값보다 16.48%p 낮았습니다. 전날 같은 시각에도 예측값보다 16.57%p 낮았고, 세 기법 모두 이 기록을 보정에 사용했습니다. 그런데도 다음 날 밤 11시의 실제 상대습도는 세 기법이 산출한 예측구간의 하한보다 낮았습니다.

이처럼 비슷한 오차가 과거에도 발생했는데 예측구간에 충분히 반영되지 않은 이유를 살펴봤습니다. 또한 상대습도가 다시 상승하는 과정에서 일부 기법만 실제 관측값을 포함한 이유를 확인하기 위해 각 기법이 과거 오차를 반영하는 방식과 예측구간의 상한과 하한을 정하는 과정을 분석했습니다.

### 1. 상대습도 변화 방향과 크기에 따른 포함률

그림 5에서 큰 오차가 발생한 경우 실제 상대습도보다 높게 예측하는 경향을 확인했습니다. 이러한 과대예측이 상대습도가 급격히 하락하는 시점에도 나타났는지, 이때 세 기법의 포함률은 어느 정도였는지 살펴봤습니다.

예측 시간별로 평가한 시점은 각각 1,104개입니다. 같은 시각에 예측하더라도 10분 뒤와 2시간 뒤에는 비교할 실제 관측값이 서로 다릅니다. 따라서 네 가지 예측 시간 모두에서 예측구간이 있는 측정 시점 1,060개를 대상으로 분석했습니다.

각 시점의 상대습도를 30분 전과 비교했을 때 5%p 이상 하락한 시점은 27개, 5%p 이상 상승한 시점은 21개였습니다. 한 번의 하락이 이어지는 동안 여러 시점이 포함될 수 있으므로 27개 시점이 각각 별개의 하락을 의미하지는 않습니다.

![‘최근 30분간 습도 변화에 따른 포함률’ 비교 그림](figures/fig11_changes.svg)

**Fig. 11. 최근 30분간 습도 변화에 따른 포함률** &nbsp; <a href="figures/fig11_changes.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 11 PDF"></a> <a href="results/diagnostics/direction.csv"><img align="middle" src="assets/csv.svg" alt="최근 30분간 습도 변화에 따른 포함률 CSV"></a>

**Table 10. 30분간 상대습도 변화에 따른 포함률** &nbsp; <a href="tables/table10_changes.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 10 PDF"></a> <a href="tables/table10_changes.csv"><img align="middle" src="assets/csv.svg" alt="Table 10 CSV"></a>

![30분간 상대습도 변화에 따른 포함률](tables/table10_changes.svg)

30분 동안 상대습도 변화가 5%p 미만인 경우 세 기법의 평균 포함률은 90.65%에서 93.72%였습니다. 상대습도가 5%p 이상 상승한 경우에는 47.14%에서 60.12%, 5%p 이상 하락한 경우에는 4.17%에서 8.24%였습니다.

특히 [30분 뒤 예측](results/diagnostics/matched_change.csv)에서는 상대습도가 5%p 이상 하락한 **27개 시점 모두에서 실제 관측값이 세 기법의 하한보다 낮았습니다.** 예를 들어 밤 10시 30분에 11시의 상대습도를 예측했다면, 그 30분 동안 실제 상대습도가 5%p 이상 떨어진 경우입니다.

2시간 뒤 예측에서는 전체 평가 시점 1,104개에 입력 길이 네 가지를 적용한 4,416건을 살펴봤습니다. [SVR의 절대오차가 큰 상위 10%](results/diagnostics/shared_failures.csv)에 해당하는 442건 중 347건에서 세 기법 모두 실제 관측값을 포함하지 못했습니다. 나머지 3,974건에서는 3건에 불과했습니다. ResCP는 다섯 차례 실행에서 모두 관측값을 놓친 경우만 집계했습니다.

> 상대습도가 30분 동안 5%p 이상 변한 경우에도 상승할 때보다 하락할 때 포함률이 낮았습니다. 특히 30분 뒤 예측에서는 세 기법 모두 하한을 충분히 낮추지 못했습니다.

### 2. 최근 예측 오차를 반영했을 때 재배 주기별 포함률 변화

그림 8에서 Split CP와 Rolling CP의 전체 포함률은 각각 89.78%와 90.13%로 차이가 0.35%p에 불과했습니다. 최근 오차를 반영했을 때 기존에 놓쳤던 관측값을 얼마나 더 포함했는지, 반대로 기존에 포함했던 관측값을 놓친 경우는 얼마나 되는지 같은 예측 17,664건을 하나씩 비교했습니다.

![‘Split CP에서 Rolling CP로 바꿨을 때 새로 포함하거나 놓친 예측’ 비교 그림](figures/fig12_switch.svg)

**Fig. 12. Split CP에서 Rolling CP로 바꿨을 때 새로 포함하거나 놓친 예측** &nbsp; <a href="figures/fig12_switch.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 12 PDF"></a> <a href="results/diagnostics/rolling_switch.csv"><img align="middle" src="assets/csv.svg" alt="Split CP에서 Rolling CP로 바꿨을 때 새로 포함하거나 놓친 예측 CSV"></a>

**Table 11. 재배 주기별 절대오차와 보정 기법별 포함률** &nbsp; <a href="tables/table11_cycles.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 11 PDF"></a> <a href="tables/table11_cycles.csv"><img align="middle" src="assets/csv.svg" alt="Table 11 CSV"></a>

![재배 주기별 절대오차와 보정 기법별 포함률](tables/table11_cycles.svg)

표 11의 [250번째 절대오차](results/diagnostics/scale_check.csv)는 각 조건에서 절대오차 276개를 작은 값부터 정렬했을 때 250번째에 해당하는 값입니다. Split CP는 보정 기간에 구한 이 값만큼 SVR 예측값에서 빼고 더해 구간을 정합니다. 평가 기간에도 같은 순서의 값을 구해 보정 기간에 정한 폭이 어느 정도였는지 비교했습니다. 평가 기간의 값은 예측을 마친 뒤에 계산했습니다.

[평가 기간의 SVR 평균 절대오차](results/diagnostics/trials.csv)는 T2에서 0.99%p로 가장 컸지만, Split CP의 포함률도 T2에서 93.23%로 가장 높았습니다. T2에서 보정 기간의 250번째 절대오차는 평균 3.55%p로 평가 기간의 2.49%p보다 컸습니다.

Rolling CP로 바꿨을 때 새로 포함한 205건 중 170건은 T4에서, 새로 놓친 144건 중 132건은 T1에서 발생했습니다.

- **T4**에서는 평균 구간 폭이 3.16%p에서 4.80%p로 넓어지면서 포함률이 84.26%에서 88.00%로 높아졌습니다.
- **T1**에서는 평균 구간 폭이 6.38%p에서 4.62%p로 좁아지면서 포함률이 91.30%에서 88.47%로 낮아졌습니다.

> 전체 평가 기간을 합산하면 Rolling CP가 관측값을 61건 더 포함했습니다. 최근 오차를 반영해 구간을 넓힌 T4에서는 목표 포함률에 가까워졌지만, 구간을 좁힌 T1에서는 보정 기간에 정한 폭을 유지했을 때보다 목표 포함률에서 멀어졌습니다.

### 3. 같은 시각의 상대습도를 예측했을 때의 성능 비교

그림 9에서 평가 마지막 날 밤 11시대의 관측값은 10분 뒤 예측에 포함되지 않았지만 2시간 뒤 예측에는 모두 포함됐습니다. 오차가 큰 시간대의 관측값이 한쪽에만 포함되면 예측 시간에 따른 성능 차이를 해석하기 어렵습니다. 이에 따라 네 가지 예측 시간에 공통으로 포함된 1,060개 시점에서 그림 8의 결과를 다시 확인했습니다.

**Table 12. 과거 입력 길이에 따른 포함률** &nbsp; <a href="tables/table12_lookback.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 12 PDF"></a> <a href="tables/table12_lookback.csv"><img align="middle" src="assets/csv.svg" alt="Table 12 CSV"></a>

![과거 입력 길이에 따른 포함률](tables/table12_lookback.svg)

표 12에서 [입력 길이](results/diagnostics/matched_lookback.csv)는 SVR이 상대습도를 예측할 때 참고한 과거 기록의 길이입니다. 입력 길이를 늘려도 세 기법이 보정에 사용하는 오차는 276개로 같습니다. ResCP의 경우 입력 길이를 10분에서 2시간으로 늘렸을 때 평균 구간 폭은 4.23%p에서 3.70%p로 좁아졌고, 포함률은 87.71%에서 88.00%로 두 경우 모두 목표에 미치지 못했습니다.

**Table 13. 예측 시간별 포함률과 최저 Winkler 점수** &nbsp; <a href="tables/table13_horizons.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 13 PDF"></a> <a href="tables/table13_horizons.csv"><img align="middle" src="assets/csv.svg" alt="Table 13 CSV"></a>

![예측 시간별 포함률과 최저 Winkler 점수](tables/table13_horizons.svg)

[전체 평가 시점](results/interval_horizons.csv)에서 ResCP의 포함률은 10분 뒤 예측에서 86.81%, 2시간 뒤 예측에서 85.98%였습니다. [같은 측정 시점](results/diagnostics/matched_horizon.csv)만 비교하면 각각 87.59%와 88.67%로 오히려 2시간 뒤 예측에서 높았습니다.

1시간 뒤 예측에서 Winkler 점수가 가장 낮은 기법은 전체 시점에서는 Split CP였으나 공통 시점에서는 ResCP였습니다. 2시간 뒤 예측에서는 공통 시점에서도 Split CP가 13.40으로 가장 낮았고, Rolling CP가 13.44, ResCP가 14.02였습니다.

> 그림 8에서 ResCP의 포함률은 예측 시간이 길어질수록 낮아졌습니다. 그러나 동일한 시각의 상대습도를 예측한 결과에서는 이 경향이 이어지지 않았습니다. 전체 포함률이 낮아진 원인을 예측 시간만으로 설명하기 어려운 이유입니다.

### 4. 예측 오차를 늦게 반영했을 때의 성능 변화

그림 6에서 [가장 최근에 확인한 절대오차와의 자기상관](results/acf_mean.csv)은 10분 뒤 예측에서 0.54, 2시간 뒤 예측에서 0.04였습니다. 2시간 뒤를 예측하면 실제 오차를 확인하기까지 더 오래 기다려야 하고, SVR이 예측한 값과 오차의 크기도 함께 바뀝니다.

이번에는 10분 뒤의 상대습도를 예측한 값은 그대로 두고, [오차를 보정에 반영하는 시점](results/diagnostics/feedback.csv)만 늦췄습니다. 예를 들어 오후 2시에 예측한 오후 2시 10분의 상대습도는 2시 10분에 관측할 수 있습니다. 이때 확인한 오차를 바로 사용한 경우와 오후 4시부터 사용한 경우를 비교했습니다. 두 경우 모두 각 조건의 처음 12개 시점을 제외한 264개 시점에서 평가했습니다.

**Table 14. 오차 확인을 늦췄을 때 10분 뒤 예측의 성능 변화** &nbsp; <a href="tables/table14_feedback.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 14 PDF"></a> <a href="tables/table14_feedback.csv"><img align="middle" src="assets/csv.svg" alt="Table 14 CSV"></a>

![오차 확인을 늦췄을 때 10분 뒤 예측의 성능 변화](tables/table14_feedback.svg)

표 14에서 Split CP는 평가 기간에 새 오차를 반영하지 않으므로 세 지표가 모두 그대로였습니다. 오차를 1시간 50분 늦게 반영했을 때 Rolling CP의 Winkler 점수는 6.52에서 6.63으로, ResCP는 5.70에서 6.50으로 높아졌습니다. 특히 ResCP는 평균 구간 폭이 1.81%p에서 2.18%p로 넓어졌는데도 포함률은 87.64%에서 87.29%로 낮아졌습니다.

30분 뒤 예측에서도 ResCP의 포함률은 87.36%에서 87.41%로 거의 유지됐지만, 평균 구간 폭이 2.97%p에서 3.49%p로 넓어지면서 Winkler 점수는 10.31에서 11.15로 높아졌습니다.

> 10분 뒤 예측에서도 오차를 늦게 반영하자 Rolling CP와 ResCP의 Winkler 점수가 높아졌습니다. 다만 이번 실험에서 바꾼 것은 10분 뒤 예측의 오차를 사용하는 시점이므로, 2시간 뒤 예측에서 발생한 구간 이탈을 모두 오차 확인 지연으로 설명할 수는 없습니다.

#### 상대습도 하락을 확인한 이후의 예측구간 폭

상대습도가 급격히 떨어진 사실을 확인한 뒤 각 기법이 새로 산출하는 예측구간이 언제부터 넓어지는지 살펴봤습니다. 네 재배 주기에서 밤 9시 이후 상대습도가 30분 전보다 5%p 이상 낮아진 첫 시각을 0분으로 정했습니다. 이후 2시간 동안의 변화를 확인할 수 있는 첫 평가일 밤을 사용했습니다.

![‘하락을 확인한 시각을 기준으로 새로 낸 2시간 뒤 예측구간의 폭’ 비교 그림](figures/fig13_response.svg)

**Fig. 13. 하락을 확인한 시각을 기준으로 새로 낸 2시간 뒤 예측구간의 폭** &nbsp; <a href="figures/fig13_response.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 13 PDF"></a> <a href="results/diagnostics/response.csv"><img align="middle" src="assets/csv.svg" alt="하락을 확인한 시각을 기준으로 새로 낸 2시간 뒤 예측구간의 폭 CSV"></a>

**Table 15. 습도 하락 확인 전후에 산출한 2시간 뒤 예측구간의 폭** &nbsp; <a href="tables/table15_response.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 15 PDF"></a> <a href="tables/table15_response.csv"><img align="middle" src="assets/csv.svg" alt="Table 15 CSV"></a>

![습도 하락 확인 전후에 산출한 2시간 뒤 예측구간의 폭](tables/table15_response.svg)

그림 13의 가로축은 예측을 수행한 시각입니다. 0분은 하락을 확인한 직후에 산출한 2시간 뒤 예측구간이며, −10분은 하락을 확인하기 10분 전에 산출한 구간입니다.

하락 직전과 비교해 구간 폭이 10% 이상 넓어진 비율은 하락을 확인한 직후 ResCP에서 50%였고, Split CP와 Rolling CP에서는 0%였습니다. 2시간이 지난 뒤에는 ResCP가 96.25%, Rolling CP가 25%, Split CP가 0%였습니다. [같은 날 6시간 앞선 구간](results/diagnostics/earlier_window.csv)과 [처음으로 폭이 10% 이상 넓어진 시점](results/diagnostics/first_widening.csv)도 함께 확인했습니다.

> ResCP는 상대습도 하락을 확인한 직후부터 구간을 넓힌 경우가 많았습니다. 다만 밤 11시에 하락을 확인하고 새로 산출한 구간은 새벽 1시의 상대습도에 해당합니다. **밤 11시의 관측값을 포함하려면 이미 밤 9시에 산출한 구간의 하한이 충분히 낮아야 합니다.**

### 5. 상대습도 반등 전후의 하한 및 상한 이탈률

그림 9에서 2시간 뒤 예측의 하한 이탈률은 세 기법 모두 56.25%였습니다. 같은 시점에 하한을 벗어났는데도 상한 이탈률은 Rolling CP가 17.19%, Split CP가 25.00%, ResCP가 40.31%였습니다. 상한을 벗어난 시점이 상대습도가 다시 오르는 과정에 집중됐는지 살펴봤습니다.

반등 전후의 비교에는 밤 11시대의 관측값을 두 평가일 모두 비교할 수 있는 **2시간 뒤 예측**을 사용했습니다. 이 시간대는 전체 1,104개 시점 중 48개로 4.35%에 해당합니다. 그러나 [전체 Winkler 점수의 합에서 차지한 비율](results/diagnostics/night_share.csv)은 Split CP가 24.55%, Rolling CP가 26.02%, ResCP가 30.96%였습니다.

상대습도가 하락하기 시작한 뒤 그때까지의 최저값보다 5%p 이상 상승한 첫 시점을 반등 시점으로 정했습니다. 밤 11시대의 48개 시점 중 반등 전은 25개, 반등 시점부터 밤 11시 50분까지는 23개였습니다. 하락한 상태로 머물던 시점도 반등 전에 포함했습니다.

![‘반등 전후의 포함률과 SVR 예측값에서 상하한까지의 거리’ 비교 그림](figures/fig14_rebound.svg)

**Fig. 14. 반등 전후의 포함률과 SVR 예측값에서 상하한까지의 거리** &nbsp; <a href="figures/fig14_rebound.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 14 PDF"></a> <a href="results/diagnostics/phase.csv"><img align="middle" src="assets/csv.svg" alt="반등 전후의 포함률과 SVR 예측값에서 상하한까지의 거리 CSV"></a>

**Table 16. 습도 반등 전후의 포함률과 상하한 이탈률** &nbsp; <a href="tables/table16_rebound.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 16 PDF"></a> <a href="tables/table16_rebound.csv"><img align="middle" src="assets/csv.svg" alt="Table 16 CSV"></a>

![습도 반등 전후의 포함률과 상하한 이탈률](tables/table16_rebound.svg)

그림 14에서 SVR 예측값과 하한 사이의 거리는 실제 상대습도가 예측보다 얼마나 낮아져도 구간에 포함되는지를 나타냅니다. 상한까지의 거리는 반대로 실제 상대습도가 예측보다 얼마나 높아져도 포함되는지를 나타냅니다.

**반등 전에는 25개 시점 모두에서 실제 상대습도가 세 기법의 하한보다 낮았습니다.** 반등 후에는 하한 이탈률이 세 기법 모두 8.70%로 낮아졌습니다. 반면 상한 이탈률은 Rolling CP가 35.87%, Split CP가 52.17%, ResCP가 84.13%였습니다.

반등 후 SVR 예측값에서 상한까지의 평균 거리는 Rolling CP가 4.26%p, Split CP가 3.50%p, ResCP가 1.25%p였습니다. ResCP는 예측값보다 낮은 쪽으로는 평균 3.44%p까지 포함했지만, 높은 쪽으로는 1.25%p까지만 포함했습니다.

[반등 기준](results/diagnostics/rebound_check.csv)을 3%p, 5%p, 7%p로 설정했을 때 반등 후 시점은 각각 24개, 23개, 22개였으며 세 경우 모두 평균 포함률은 Rolling CP가 가장 높았고 Split CP, ResCP가 그 뒤를 이었습니다.

> [재배 주기별 결과](results/diagnostics/phase_trial.csv)를 보면 T4에서 반등 후 포함률은 Rolling CP가 50%, Split CP가 10%였습니다. T2에서는 Split CP가 2.78%p 높았고 T3에서는 두 기법의 포함률이 같았습니다. T1은 밤 11시대에 반등하지 않았습니다. 따라서 Rolling CP의 반등 후 평균 포함률이 높았던 데에는 T4의 영향이 컸습니다.

#### 과거에 발생한 큰 오차가 예측구간에 반영된 정도

전날에도 비슷한 하락이 있었다면 당시의 오차가 예측구간의 하한을 얼마나 낮출 수 있었는지 확인했습니다.

Split CP와 Rolling CP는 절대오차 276개를 작은 값부터 정렬해 250번째 값을 구간 폭을 정하는 데 사용합니다. 예를 들어 실제 상대습도가 SVR 예측값보다 10%p 낮았다면 이를 포함하려면 250번째 절대오차가 10%p 이상이어야 합니다. 이 경우 250번째부터 276번째까지 **최소 27개의 절대오차가 10%p 이상**이어야 합니다.

반등 전 25개 시점에 네 가지 입력 길이를 적용한 100건에서 [실제 발생한 절대오차만큼 크거나 더 큰 과거 오차](results/diagnostics/history_rank.csv)가 몇 개였는지 확인했습니다. Split CP는 평균 12.50개, Rolling CP는 평균 9.92개였습니다. 해당 기록이 하나도 없었던 경우는 각각 2건과 3건이었으며, 27개 이상인 경우는 두 기법 모두 없었습니다.

> 대부분의 예측에서 과거에도 비슷한 크기의 오차가 발생한 기록이 있었습니다. 다만 이 기록들이 250번째 절대오차를 현재 오차만큼 키울 정도로 자주 나타나지는 않았습니다.

ResCP는 과거 오차마다 부여하는 가중치가 있으므로 해당 기록이 몇 개였는지와 함께 가중치의 합을 확인했습니다. 반등 전에는 실제 잔차와 같거나 더 작은 과거 잔차에 평균 2.00%의 가중치를 부여했습니다. 반등 후에는 실제 잔차와 같거나 더 큰 과거 잔차에 평균 10.15%를 부여했습니다. 이 비율은 과거 오차를 다시 뽑기 전에 계산한 값이며, 실제 구간은 뽑힌 오차로 정했습니다.

밤 11시대 48개 시점에 입력 길이 네 가지와 초기화 다섯 가지를 적용한 [960건의 가중치 기록](results/diagnostics/weights.csv)을 확인했습니다. 모든 경우에 전날 같은 시각의 오차가 포함돼 있었으며 그 한 시점에 부여한 가중치는 평균 0.41%였습니다. 전날 같은 시각을 기준으로 앞뒤 30분까지 합산하면 평균 2.73%였습니다. 최근 오차에 더 큰 가중치를 부여하고 유사도를 반영하지 않은 경우 이 시간대의 비중은 2.64%, 모든 오차에 같은 가중치를 부여한 경우는 2.45%였습니다.

[전날 같은 시각과 앞뒤 30분의 오차를 제외하고](results/diagnostics/remove_day.csv) 예측구간을 다시 산출했습니다. Split CP와 Rolling CP는 남은 오차 수에 맞춰 보정 분위수의 순위를 다시 구했습니다. ResCP는 오차의 흐름을 나타내는 내부 상태는 유지하고 남은 가중치의 합이 1이 되도록 조정했습니다.

밤 11시대의 포함률은 Split CP가 18.75%로 그대로였으며, Rolling CP는 26.56%에서 20.83%로, ResCP는 3.44%에서 1.67%로 낮아졌습니다.

> 전날 같은 시간대의 기록을 제외했을 때 Rolling CP와 ResCP의 포함률이 낮아진 점을 보면 해당 기록이 일부 관측값을 포함하는 데 도움이 됐습니다. 다만 ResCP가 과거 오차 흐름의 유사도를 반영한 뒤에도 전날 같은 시간대에 부여한 가중치는 균등하게 부여했을 때보다 평균 0.28%p 높았습니다.

#### T2 첫 평가일의 상대습도 하락과 반등 사례

T2의 첫 평가일인 4월 20일에는 밤 11시에 상대습도가 하락한 상태였고, 11시 30분에는 다시 상승했습니다. 그림 10에서는 과거 30분간의 기록으로 10분 뒤의 상대습도를 예측했습니다. 표 17에서는 같은 날 과거 1시간 동안의 상대습도 데이터를 입력하여 2시간 뒤의 상대습도를 예측한 결과를 살펴봤습니다. 밤 11시와 11시 30분의 예측구간은 각각 밤 9시와 9시 30분에 산출했습니다. ResCP는 시드 0의 결과입니다.

**Table 17. T2의 잔차와 예측값에서 구간 경계까지의 거리** &nbsp; <a href="tables/table17_example.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 17 PDF"></a> <a href="tables/table17_example.csv"><img align="middle" src="assets/csv.svg" alt="Table 17 CSV"></a>

![T2의 잔차와 예측값에서 구간 경계까지의 거리](tables/table17_example.svg)

밤 11시에는 실제 상대습도가 예측값보다 16.48%p 낮았습니다. 이 정도의 절대오차가 과거에 발생한 기록은 Split CP와 Rolling CP 모두 3개로, 앞서 확인한 27개에 미치지 못했습니다. ResCP가 전날 같은 시각의 오차에 부여한 가중치는 0.44%였습니다. 세 기법의 하한은 예측값보다 각각 3.94%p, 3.88%p, 4.09%p 낮아 실제 관측값을 포함하지 못했습니다.

밤 11시 30분에는 실제 상대습도가 예측값보다 0.81%p 높았습니다. Split CP와 Rolling CP는 각각 예측값보다 3.94%p, 3.78%p 높은 값까지 포함했습니다. ResCP는 예측값보다 낮은 쪽으로 4.00%p까지 포함했지만 높은 쪽으로는 0.22%p까지만 포함했습니다.

> ResCP의 예측구간 폭은 4.22%p였지만 실제 상대습도가 예측값보다 0.81%p 높았을 때 상한을 벗어났습니다. 이 사례를 바탕으로 구간 폭을 그대로 유지하면서 상한과 하한의 위치만 조정했을 때 관측값을 얼마나 더 포함할 수 있는지 살펴봤습니다.

### 6. 반등 후 ResCP의 오차 선택과 예측구간 설정에 따른 포함률 변화

ResCP가 반등 후 실제 관측값을 자주 놓친 원인이 과거 오차를 선택하는 과정에 있는지, 선택한 오차로 구간을 정하는 과정에 있는지 살펴봤습니다. 먼저 기존 64개 조건에서 시드를 바꿔 실행한 320회의 상한과 하한을 재현했습니다. 이후 [계산 과정](replay_components.py)을 한 번에 한 가지씩 변경하고 매번 원래 ResCP의 결과와 비교했습니다.

![‘같은 반등 시점에서 구간 계산 방식을 바꾼 결과’ 비교 그림](figures/fig15_replay.svg)

**Fig. 15. 같은 반등 시점에서 구간 계산 방식을 바꾼 결과** &nbsp; <a href="figures/fig15_replay.pdf"><img align="middle" src="assets/pdf.svg" alt="그림 15 PDF"></a> <a href="results/diagnostics/component.csv"><img align="middle" src="assets/csv.svg" alt="같은 반등 시점에서 구간 계산 방식을 바꾼 결과 CSV"></a>

**Table 18. ResCP 계산 방식에 따른 반등 후 예측 성능** &nbsp; <a href="tables/table18_variants.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 18 PDF"></a> <a href="tables/table18_variants.csv"><img align="middle" src="assets/csv.svg" alt="Table 18 CSV"></a>

![ResCP 계산 방식에 따른 반등 후 예측 성능](tables/table18_variants.svg)

반등 후 ResCP의 포함률은 7.17%였으며 [초기화에 따른 포함률](results/diagnostics/component_seed.csv)은 6.52%에서 7.61%였습니다. 과거 오차를 선택할 때 유사도에 따른 가중치만 제외하면 포함률은 7.83%였습니다. 최근 오차에 더 큰 가중치를 부여하는 과정만 제외하면 17.83%였습니다.

**예측구간의 폭을 그대로 유지하고 중심을 SVR 예측값에 맞추자 포함률은 7.17%에서 27.61%로 20.44%p 높아졌습니다.** 앞서 표 17의 밤 11시 30분 사례에 적용하면 폭은 4.22%p로 유지하면서 예측값의 위아래로 각각 약 2.11%p까지 포함하게 됩니다. 실제 상대습도는 예측값보다 0.81%p 높았으므로 이 구간에 포함됩니다.

반대로 기존 구간의 중심을 유지하면서 폭만 같은 시점의 Rolling CP 구간 폭으로 바꿨을 때는 평균 폭이 4.69%p에서 8.53%p로 넓어졌고 포함률은 38.26%였습니다. 중심을 옮기는 실험과 폭을 넓히는 실험은 각각 원래 구간에서 시작했으므로 두 효과를 합산할 수 없습니다.

표 18에서 양쪽 끝의 5%씩을 제외한 경우에는 부호가 있는 잔차의 제5백분위수와 제95백분위수를 사용했습니다. 이 두 값의 절댓값은 서로 다를 수 있습니다. 같은 오차 표본에 절댓값을 취해 SVR 예측값을 중심으로 대칭 구간을 만든 경우에는 반등 후 포함률이 40.43%였습니다.

> 반등 후에는 유사도에 따른 가중치를 제외했을 때보다 구간의 중심을 옮기거나 폭을 넓혔을 때 더 많은 관측값을 포함했습니다. 특히 구간 폭을 유지한 채 중심만 옮겨도 포함률이 높아진 점은 반등 후 상한이 예측값에 지나치게 가까웠던 것이 구간 이탈의 한 원인이었음을 시사합니다.
>
> 다만 [전체 평가 기간](results/diagnostics/components_overall.csv)에 같은 표본의 절대오차로 대칭 구간을 만들면 포함률은 86.47%에서 90.09%로 높아졌지만 평균 폭은 3.89%p에서 5.40%p로 넓어졌고 Winkler 점수도 11.85에서 12.19로 높아졌습니다.

### 7. T3 추가 평가 기간의 밤 11시대 포함률

같은 재배 주기에서 평가 기간을 옮겨도 밤 11시대에 세 기법이 실제 상대습도를 함께 놓치는지 확인했습니다. 처음 사용한 8일 이후부터 결측 없이 8일간 측정값이 이어지는 기간을 찾았습니다. 기존 자료와 겹치지 않고 서로도 겹치지 않는 두 구간을 확보할 수 있었던 재배 주기는 T3였습니다.

각 구간에서 처음 4일의 자료로 SVR을 다시 학습하고 이후 2일은 보정에, 마지막 2일은 평가에 사용했습니다. 두 기간에 입력 길이 네 가지, 예측 시간 네 가지, 보정 기법 세 가지를 적용한 [96개 조건](results/diagnostics/repeat_periods.csv)은 앞서 제시한 전체 평균에 포함하지 않았습니다.

**Table 19. T3 추가 평가 기간의 2시간 뒤 예측에 대한 시간대별 포함률** &nbsp; <a href="tables/table19_replication.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 19 PDF"></a> <a href="tables/table19_replication.csv"><img align="middle" src="assets/csv.svg" alt="Table 19 CSV"></a>

![T3 추가 평가 기간의 2시간 뒤 예측에 대한 시간대별 포함률](tables/table19_replication.svg)

표 19는 두 기간의 2시간 뒤 예측 결과입니다. 7월 26일과 27일, 8월 5일과 6일의 밤 11시대에 측정한 **24개 시점 모두 실제 상대습도가 세 기법의 하한보다 낮았습니다.** 그 외 시간대의 포함률은 88.47%에서 93.66%였습니다.

네 밤 모두 [상대습도가 처음 반등한 시각](results/diagnostics/repeat_clock.csv)은 자정이었습니다. 자정의 관측값만 비교했을 때 Split CP와 Rolling CP의 포함률은 날짜순으로 각각 100%, 100%, 75%, 0%였고 ResCP는 5%, 100%, 5%, 0%였습니다. 한 시점에서의 포함률은 네 가지 입력 길이로 산출한 구간 중 관측값을 포함한 비율이며, ResCP는 다섯 번의 실행 결과를 평균했습니다.

> 추가로 평가한 네 밤에도 상대습도가 낮게 유지되는 동안 세 기법 모두 실제 관측값을 놓쳤습니다. 다만 네 밤 모두 자정이 되어서야 상대습도가 다시 상승했으므로, 밤 11시대에 반등한 이후의 기법별 성능 순위까지 확인할 수는 없었습니다.

### 분석 범위와 한계

이번 분석에서는 한 실내농장에서 측정한 상대습도를 사용했습니다. 밤 11시대는 평가 결과에서 큰 오차가 집중된 시간대를 확인한 뒤 선정했습니다. 조명이나 제어 장치의 작동이 상대습도 하락에 미친 영향은 확인하지 못했습니다.

하락과 반등 시점은 실제 측정값을 확인한 뒤 정했습니다. 따라서 반등 후 구간의 중심이나 폭을 변경해 얻은 결과는 기존 예측구간이 관측값을 놓친 이유를 살펴보는 데 사용했습니다. 실제 예측 시점에 반등을 미리 판단해 같은 수준으로 포함률을 높일 수 있는지는 이번 실험에서 검증하지 않았습니다.

[재현 방법](#재현-방법)에서 분석 순서를 확인할 수 있습니다. [결과 폴더](results/diagnostics)에는 [시간대별 결과](results/diagnostics/by_hour.csv), [입력 길이와 예측 시간의 조합](results/diagnostics/matched.csv), [주기별 변경 실험](results/diagnostics/component_trial.csv), [주기별 가중치](results/diagnostics/weights_trial.csv), [초기값별 가중치](results/diagnostics/weights_seed.csv)도 있습니다.

## 선행연구와의 비교

같은 시설에서 네 재배 주기의 습도 예측을 비교하고, 그중 한 주기의 다른 기간에도 같은 현상이 나타나는지 확인했습니다. 아래에서는 그 결과를 기존 연구와 비교합니다.

### 전체 포함률과 시간대별 포함률의 차이

[온실 미기후의 확률 예측 연구](https://doi.org/10.3390/agriculture15232461)는 온도, 상대습도, 이산화탄소 농도를 예측하고 90% 예측구간의 포함률을 평가했습니다. [Bhatnagar 등의 ICML 연구](https://proceedings.mlr.press/v202/bhatnagar23a.html)는 전체 기간과 짧은 구간에서 예측 성능이 달라질 수 있다는 문제를 다뤘습니다.

그림 11에서는 세 방법 모두 습도가 30분 사이에 5%p 이상 떨어진 시점에서 포함률이 10%에도 못 미쳤습니다. 여기서 하락 시점은 **실제 습도를 확인한 뒤** 골랐습니다. 미리 정한 시간 구간의 성능을 평가하거나 전체 포함률을 검증하는 것과는 평가 대상이 다릅니다.

> 실내농장에서 습도가 크게 변할 때 구간을 얼마나 믿을 수 있는지 알려면 하루 평균과 함께 그 순간에 얼마나 자주, 얼마나 크게 벗어났는지도 봐야 합니다.

### 시간대와 오차 흐름의 유사도에 따른 과거 기록 선택

[Neglia 등의 ResCP](https://arxiv.org/abs/2510.05060v3)는 과거 오차의 흐름을 나타내는 상태가 현재와 비슷할수록 그 기록에 더 큰 가중치를 줍니다. [Nardone의 주기적 시계열 연구](https://arxiv.org/abs/2612.38862)는 같은 예측 오차를 시간대별로 묶을 때와 학습한 상태별로 묶을 때를 비교했습니다. 하루 중 오차가 커지는 시간이 일정했던 일부 자료에서는 시간대로 묶었을 때 Winkler 점수가 더 낮았습니다.

이번 실험에서 ResCP가 전날 같은 시각 전후 30분에 준 비중은 평균 2.73%였습니다. 그 기록을 뺐을 때 밤 11시대 포함률은 Rolling CP와 ResCP에서 낮아졌고 Split CP에서는 같았습니다. 전날 기록을 빼 본 실험만으로 그 기록에 더 큰 가중치를 주면 성능이 좋아질지는 알 수 없습니다.

### 오차 확인 시점과 예측구간 조정 시점

[Wang과 Hyndman의 다단계 예측 연구](https://arxiv.org/abs/2410.13115)는 예측한 시간이 지나야 오차를 알 수 있다는 점과 여러 시점의 오차가 서로 연관된다는 점을 함께 다룹니다. 그림 13에서 ResCP는 하락을 확인한 뒤 새로 내놓는 구간을 빠르게 넓혔습니다. 이미 두 시간 전에 내놓은 구간은 그대로였습니다.

> 오차를 확인한 뒤 얼마나 빨리 구간을 넓혔는지와 하락이 일어난 순간을 미리 포함했는지는 서로 다른 질문입니다.

### 예측구간의 폭과 위치에 따른 이탈 방향

[Cuonzo와 Deliu의 연구](https://arxiv.org/abs/2606.18199)는 하한 아래와 상한 위로 벗어날 확률을 따로 조정합니다. [Jin 등의 연구](https://arxiv.org/abs/2608.10553)는 유사한 과거 오차를 골라 비대칭 구간을 만든 뒤 남은 오차를 보정합니다. 과거 기록의 선택과 구간을 정하는 방식을 따로 살펴볼 근거가 됩니다.

그림 14에서 반등 후 하한 이탈률은 세 방법 모두 8.70%였지만 상한 이탈률은 35.87%에서 84.13%까지 달랐습니다. 그림 15에서 ResCP의 폭을 유지하고 중심만 옮겨도 포함률이 20.44%p 올랐습니다. 이 결과는 해당 시점의 구간 위치가 영향을 줬다는 뜻입니다. 위 논문들의 방법을 이 데이터에 적용해 검증한 결과는 아닙니다.

위 비교는 온실 습도 예측과 시계열 등각예측을 다룬 논문을 중심으로 정리했습니다. arXiv 링크는 공개 원고를 기준으로 했습니다. 검토한 논문에서 이번 실내농장과 같은 조건으로 세 방법의 하락과 반등을 비교한 결과까지 확인하지는 못했습니다.

## 연구 결과와 한계

**전체 포함률이 목표인 90%에 가장 가까웠던 Rolling CP도 밤 11시대에 습도가 반등하기 전 25개 시점을 모두 놓쳤습니다.** Split CP와 ResCP도 마찬가지였습니다. 세 방법이 모두 놓쳤다고 해서 실제 습도와 하한 사이의 거리까지 같았던 것은 아닙니다.

**Table 20. 세 기법의 전체 성능과 반등 전후 구간 이탈** &nbsp; <a href="tables/table20_summary.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 20 PDF"></a> <a href="tables/table20_summary.csv"><img align="middle" src="assets/csv.svg" alt="Table 20 CSV"></a>

![세 기법의 전체 성능과 반등 전후 구간 이탈](tables/table20_summary.svg)

위 두 행은 [전체 192개 조건](results/interval_summary.csv)의 결과입니다. 아래 두 행은 [밤 11시대의 2시간 뒤 예측](results/diagnostics/phase.csv)만 비교했습니다. 반등 전에는 25개 시점 모두 하한 아래로 벗어나서 평균 이탈 거리도 표에 함께 적었습니다. 이 거리는 CSV의 평균 이탈 벌점인 `penalty`를 20으로 나눈 값입니다. 반등 후에는 23개 시점을 평가했습니다.

### 보정 기법별 주요 결과

- **Split CP**는 처음 정한 폭을 유지했습니다. 반등 전에는 세 방법 중 폭이 가장 넓어 하한을 벗어난 거리가 가장 짧았습니다. 반면 T4에서는 보정 기간보다 평가 기간에 큰 오차가 늘면서 전체 포함률이 84.26%에 그쳤습니다.
- **Rolling CP**는 최근 오차를 반영하면서 T4의 포함률을 88.00%로 높였습니다. T1에서는 폭이 줄고 포함률이 91.30%에서 88.47%로 떨어졌습니다. 반등 후 평균 포함률은 가장 높았지만 T2에서는 Split CP가 앞섰고 T3에서는 두 방법이 같았습니다.
- **ResCP**는 전체 평균 폭이 가장 좁았고 하락을 확인한 뒤 새로 내는 구간도 빠르게 넓혔습니다. 반등 후에는 예측값 위로 평균 1.25%p만 남겼습니다. 폭을 유지하고 중심만 SVR 예측값으로 옮겨도 포함률이 7.17%에서 27.61%로 올랐습니다.

> 이 시설에서 습도 하락에 얼마나 대비할 수 있었는지 보려면 실제값이 하한보다 얼마나 더 낮았는지도 살펴봐야 합니다. 세 방법의 포함률이 모두 0%였던 구간에서도 평균 이탈 거리는 최대 2.56%p 차이가 났습니다.

### 추가 평가 결과와 한계

같은 시설의 T3에서 추가로 확인한 네 밤에도 밤 11시대 24개 시점 모두 실제 습도가 세 방법의 하한보다 낮았습니다. 다만 네 밤 모두 자정에 처음 반등했습니다. **반등 전의 공통 실패는 다시 관찰했지만, 밤 11시대 반등 후의 성능 순위는 추가 자료로 확인하지 못했습니다.**

이번 결과는 한 시설의 네 재배 주기와 같은 SVR 예측값을 사용한 비교입니다. 연속된 10분 측정값에는 같은 하락이 여러 번 포함될 수 있습니다. 25개 시점이 서로 다른 25번의 하락을 뜻하지 않습니다. 실제 습도를 보고 나눈 구간의 포함률만으로 다른 시설이나 다른 예측 모델에서의 성능을 판단하기는 어렵습니다.

## 후속 연구 질문

> **2시간 뒤 습도를 예측할 때, 평소의 구간 폭을 유지하면서 드물게 반복되는 급격한 하락에서 실제 습도가 하한을 벗어나는 거리를 줄일 수 있을까요?**

두 기본 방법에서는 비슷한 크기의 과거 오차가 있어도 폭을 바꿀 만큼 자주 나타나지 않았습니다. ResCP에서도 전날 같은 시각의 기록이 차지한 비중은 평균 0.41%였습니다. 이 기록을 예측 당시에 어떻게 활용할 수 있는지가 후속 연구의 출발점입니다.

후속 연구에서는 예측할 때 이미 확인한 정보만 사용하고, 하락 때 하한을 벗어난 거리와 빈도를 함께 비교합니다. 구간을 계속 넓히거나 아래로 옮겨서 생긴 효과인지 확인하려면 평소의 평균 폭과 반등 후 상한 이탈률도 함께 봐야 합니다. 새 기법 설계와 다른 시설에서의 검증은 후속 연구에서 다룹니다.

## 재현 방법

**Python 3.12** 환경에서 저장소의 최상위 폴더를 열고 아래 명령을 실행해 주세요.

```sh
python -m pip install pandas==3.1.2
python inspect_data.py
python make_windows.py
```

원본 데이터를 자동으로 내려받고 `data/windows/`에 학습, 보정, 평가용 CSV 파일 12개를 만듭니다.

모델 선정 과정을 확인하고 64개 조건의 예측값과 오차를 생성하려면 아래 명령을 이어서 실행해 주세요.

```sh
python -m pip install scikit-learn==1.10.0 lightgbm==4.7.0
python validate_models.py
python predict_svr.py
```

예측구간을 계산하고 결과를 검증하려면 다음 명령을 실행해 주세요. 전체 실험 기록은 로컬에 약 1.3GB가 필요합니다.

```sh
python run_intervals.py
python check_intervals.py
```

검증 코드는 미래의 실제값을 바꿔도 이전 예측구간이 달라지지 않는지 확인합니다. 저장된 가중치와 오차를 사용해 구간을 다시 계산하고, 각 방법의 성능 지표도 대조합니다.

기존 예측 기록을 이용해 세 방법의 차이를 분석하고, 추가 기간의 예측과 그림 15개, 표 23개를 다시 만들 수 있습니다.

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

`figures/`에는 그림이, `tables/`에는 표가 저장됩니다. 세부 수치는 `results/`의 CSV 파일에서 확인할 수 있습니다. 표의 한글 SVG를 다시 만들려면 맑은 고딕이나 Noto Sans KR 같은 한글 글꼴이 필요합니다. 그림 아래와 표 위의 PDF 아이콘을 누르면 번호와 영문 제목이 포함된 파일을 열 수 있습니다. 그림 2의 원본 시계열은 전처리 후 `data/` 폴더의 주기별 10분 평균 파일에서 확인할 수 있습니다.

<details>
<summary>결과 파일 안내</summary>

**Table 21. 실험 결과 파일과 주요 내용** &nbsp; <a href="tables/table21_files.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 21 PDF"></a>

![실험 결과 파일과 주요 내용](tables/table21_files.svg)

<details>
<summary>CSV 파일 바로가기</summary>

[interval_summary.csv](results/interval_summary.csv) | [interval_conditions.csv](results/interval_conditions.csv) | [interval_runs.csv](results/interval_runs.csv) | [interval_horizons.csv](results/interval_horizons.csv) | [interval_grid.csv](results/interval_grid.csv) | [interval_trials.csv](results/interval_trials.csv) | [rescp_seeds.csv](results/rescp_seeds.csv) | [rescp_pairs.csv](results/rescp_pairs.csv) | [interval_night_trials.csv](results/interval_night_trials.csv) | [interval_by_time.csv](results/interval_by_time.csv) | [model_selection.csv](results/model_selection.csv) | [svr_metrics.csv](results/svr_metrics.csv) | [input_horizon.csv](results/input_horizon.csv) | [error_direction.csv](results/error_direction.csv) | [error_quantiles.csv](results/error_quantiles.csv) | [acf_by_condition.csv](results/acf_by_condition.csv) | [hourly_errors.csv](results/hourly_errors.csv) | [acf_mean.csv](results/acf_mean.csv) | [acf_grid.csv](results/acf_grid.csv)

</details>

시간대별 파일의 `all`은 각 예측 시간에 사용 가능한 모든 측정 시점, `shared`는 네 가지 예측 시간에 공통인 측정 시점만 사용합니다. `below_pct`는 실제값이 하한보다 낮았던 비율이고 `above_pct`는 상한보다 높았던 비율입니다. 두 기본 방법의 시드는 `-1`로 표시했습니다.

ResCP 상세 파일의 `states`는 예측을 내놓을 당시의 상태입니다. `past`는 과거 기록의 행 번호이고 `draws`는 그 안에서 뽑힌 위치입니다. `origin`과 `target_time`으로 과거 기록의 시각을 확인할 수 있습니다.

CSV에서 `lookback`과 `horizon`의 단위는 10분입니다. `horizon_minutes`와 `lag_minutes`의 단위는 분입니다.

상세 파일에서 `origin`은 예측한 시각이고 `target_time`은 실제값을 확인한 시각입니다. `residual`은 실제값에서 예측값을 뺀 값입니다. 양수이면 실제 습도가 예측보다 높았습니다.

</details>

## 라이선스

**Table 22. 연구 자료와 코드의 라이선스** &nbsp; <a href="tables/table22_licenses.pdf"><img align="middle" src="assets/pdf.svg" alt="Table 22 PDF"></a> &nbsp; [MIT](LICENSE-MIT) | [CC BY 4.0](LICENSE-CC-BY-4.0)

![연구 자료와 코드의 라이선스](tables/table22_licenses.svg)

연구 자료를 재사용할 때는 [SeungMin Lee의 이 저장소](https://github.com/lsngmin/indoor-climate-cp)와 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)을 출처로 표시하고, 수정했다면 변경 사항을 밝혀 주세요.

원본 데이터는 Jean Pompeo가 2023년에 [Mendeley Data에 공개한 자료](https://doi.org/10.17632/rmvgvkg8vn.1)입니다. 원저자의 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이 적용됩니다. 이 연구에서는 상대습도 측정값을 10분 단위로 평균 낸 뒤 재배 주기별로 구간을 골라 분석했습니다.

ResCP 구현에 참고한 [Roberto Neglia의 공식 코드](https://github.com/RobertoNeglia/reservoir-conformal-prediction/tree/1d8e560b77890ee1fc7acad591d33b7b3e4b694f)는 MIT로 공개돼 있습니다. [원 저작권 고지와 라이선스](third-party/ResCP-LICENSE.txt)를 함께 제공합니다.
