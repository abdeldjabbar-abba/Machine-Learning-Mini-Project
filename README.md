<h1 align="center">Precision Agriculture Monitoring</h1>

<p align="center">
  <img src="https://commons.wikimedia.org/wiki/Special:FilePath/Young_green_wheat_in_Eden_Township.jpg?width=380" width="160" height="120" alt="Optimal">
  <img src="https://commons.wikimedia.org/wiki/Special:FilePath/Drought_or_dried_out.jpg?width=380" width="160" height="120" alt="Dry Stress">
  <img src="https://commons.wikimedia.org/wiki/Special:FilePath/Heat_affected_crop_during_a_green_drought_01.jpg?width=380" width="160" height="120" alt="Heat Stress">
  <img src="https://commons.wikimedia.org/wiki/Special:FilePath/A_foggy_winter_morning.jpg?width=380" width="160" height="120" alt="High Humidity">
  <img src="https://commons.wikimedia.org/wiki/Special:FilePath/Corn-_and_weatherfront.JPG?width=380" width="160" height="120" alt="Adverse">
</p>

<p align="center"><b>Optimal</b> &nbsp;&nbsp;|&nbsp;&nbsp; <b>Dry Stress</b> &nbsp;&nbsp;|&nbsp;&nbsp; <b>Heat Stress</b> &nbsp;&nbsp;|&nbsp;&nbsp; <b>High Humidity</b> &nbsp;&nbsp;|&nbsp;&nbsp; <b>Adverse</b></p>

<p align="center">Predicting the condition of a field from its sensors, with Naive Bayes and XGBoost.</p>

---

## About

Farmers cannot watch every corner of a field all day.

``Sensors`` can measure the soil and the air for them.

This ``machine learning`` project uses those measurements to predict the condition of the field.

The data has **15,000** records from **30** ``sensors``, collected from January to November **2024**.

Each record belongs to one of five conditions.

The project has two main goals.

The first goal is to optimise ``Naive Bayes`` and understand what limits it.

The second goal is to test how robust ``XGBoost`` is when it gets less training data.

Along the way we also check for ``data leakage``, study the time axis and test the models in several ways.

---

## The Five Conditions

``Optimal`` means the field is doing well and needs no special action.

``Dry Stress`` means the soil does not hold enough water for the plants.

``Heat Stress`` means the air is too hot for comfortable growth.

``High Humidity`` means the air is very wet.

``Adverse`` covers other unfavorable conditions.

<p align="center">
  <img src="results/figures/01_eda_01.png" width="100%" alt="Class balance">
</p>

The classes are not balanced.

``Optimal`` is the most common one and ``Heat Stress`` is the rarest one.

A model could look accurate just by ignoring the rare classes.

For this reason the main score is ``Macro-F1``, which gives every class the same weight.

---

## Dataset

The file is `data/raw/precision_agriculture_dataset.csv`.

It has **15,000** rows and **32** columns.

The columns describe the air, the soil, the nutrients, the light, the wind, the rain and the state of each sensor.

There are no missing values and no duplicated rows.

We use **23** features to predict `environmental_condition`.

Three irrigation columns were removed because they give the answer away.

When irrigation is on, the field is always in ``Dry Stress``.

The sensor name, the zone and the coordinates are kept only for checking, not for prediction.

<p align="center">
  <img src="results/figures/01_eda_04.png" width="100%" alt="Classes per sensor">
</p>

The class mix is similar from one sensor to another.

The ``sensors`` also appear in several zones, so a sensor is not a fixed place in the field.

---

## Exploring the Data

The ``histograms`` show how the values of each measurement are spread.

<p align="center">
  <img src="results/figures/01_eda_05_0.png" width="100%" alt="Histograms of location and air">
</p>

<p align="center">
  <img src="results/figures/01_eda_05_4.png" width="100%" alt="Histograms of soil">
</p>

Most soil values follow a smooth bell shape.

Rainfall and wind speed are very skewed, with many small values and a few large ones.

These large values are physically possible, so no rows were removed.

The ``box plots`` compare the classes side by side.

<p align="center">
  <img src="results/figures/01_eda_06_0.png" width="100%" alt="Box plots">
</p>

``Dry Stress`` stands out with low soil moisture.

``High Humidity`` stands out with very high air humidity.

``Heat Stress`` stands out with high temperature.

The ``heatmap`` shows which measurements move together.

<p align="center">
  <img src="results/figures/01_eda_07.png" width="100%" alt="Correlation heatmap">
</p>

Temperature, light, solar radiation and evapotranspiration are strongly linked.

This matters for ``Naive Bayes``, which assumes that features are independent.

<p align="center">
  <img src="results/figures/01_eda_12.png" width="100%" alt="PCA">
</p>

``PCA`` squeezes all the measurements onto a flat map.

The classes overlap a lot on this map.

A simple straight border cannot separate them.

---

## Time and Sensors

Taken together, the ``sensors`` give one record every **30** minutes.

Each single sensor reports much less often and not at regular times.

<p align="center">
  <img src="results/figures/04_acf.png" width="100%" alt="Autocorrelation">
</p>

Air temperature and humidity repeat every day.

Soil moisture has no clear memory.

<p align="center">
  <img src="results/figures/04_lead_lag.png" width="100%" alt="Lead-lag analysis">
</p>

The ``lead-lag`` plot checks whether one measurement moves before another.

It is only descriptive, because the series mixes different ``sensors``.

---

## Method

The data is sorted by time.

The first **11,952** records are used for development.

The last **3,000** records are kept for the final test.

A gap of **48** records separates the two parts.

Models are compared with **10** folds repeated **3** times.

They are also checked with ``temporal validation``, where the model learns from the past and predicts the future.

``Spatial validation`` hides a whole sensor or zone label during training.

The ``random seed`` is **42**.

All ``preprocessing`` is learned from the training folds only, inside a ``pipeline``.

The ``test set`` is never used to choose a setting.

---

## Naive Bayes

``Naive Bayes`` is a simple and fast model based on probabilities.

It assumes that every feature brings separate information.

Two versions are tested: Gaussian and Bernoulli.

``Gaussian Naive Bayes`` starts with a ``cross-validation`` ``Macro-F1`` of **0.45**.

Tuning the ``smoothing`` value helps a little.

The big step comes from ``feature selection``.

<p align="center">
  <img src="results/figures/03_nb_02.png" width="100%" alt="Best number of features">
</p>

Keeping only the best **3** features raises the score to **0.78**.

The extra features were confusing the model.

<p align="center">
  <img src="results/figures/03_nb_04.png" width="100%" alt="Naive Bayes comparison">
</p>

``Bernoulli Naive Bayes`` turns every number into a simple yes or no.

It loses too much detail this way and stays far behind.

<p align="center">
  <img src="results/figures/03_nb_05.png" width="100%" alt="Training size">
</p>

``Gaussian Naive Bayes`` is already stable with **10%** of the data.

``Bernoulli Naive Bayes`` needs more data, partly because its ``smoothing`` value is very large.

<p align="center">
  <img src="results/figures/03_nb_importance.png" width="100%" alt="Feature importance">
</p>

Soil moisture is the most useful measurement.

Air temperature and humidity come next.

<p align="center">
  <img src="results/figures/03_nb_preprocessing.png" width="100%" alt="Preprocessing experiments">
</p>

We changed one ``preprocessing`` step at a time.

Without scaling the score falls sharply.

Clipping and the new time features did not help.

---

## XGBoost Robustness

``XGBoost`` builds many small decision trees, one after another.

Its settings stay fixed, so only the amount of training data changes.

<p align="center">
  <img src="results/figures/04_xgb_01.png" width="100%" alt="Learning curve">
</p>

With only **10%** of the training data the score is already near **0.99**.

Adding more data changes very little.

<p align="center">
  <img src="results/figures/04_xgb_strategies.png" width="100%" alt="Validation strategies">
</p>

Stratified, temporal and ``spatial validation`` give almost the same score.

<p align="center">
  <img src="results/figures/04_xgb_04.png" width="100%" alt="Permutation importance">
</p>

Three measurements carry most of the predictions: soil moisture, air temperature and humidity.

When one of them is shuffled, the score drops a lot.

---

## Results

These are the ``Macro-F1`` scores on the **3,000** test records.

The ``Dummy Classifier`` always answers with the most common class and reaches **0.117**.

``Bernoulli Naive Bayes`` reaches **0.333**.

``Gaussian Naive Bayes`` reaches **0.778**.

``XGBoost`` reaches **0.992**.

<p align="center">
  <img src="results/figures/05_test_03.png" width="100%" alt="Test results">
</p>

The ``confusion matrices`` show where each model makes mistakes.

<p align="center">
  <img src="results/figures/05_test_04.png" width="100%" alt="Confusion matrices">
</p>

``Gaussian Naive Bayes`` mostly struggles with the ``Adverse`` class.

``XGBoost`` makes very few errors.

<p align="center">
  <img src="results/figures/05_test_statistics.png" width="100%" alt="Scores over the 30 folds">
</p>

The scores stay close together across the **30** folds.

The differences between the models remain significant after the ``Holm correction``.

Fold scores are not fully independent, so these ``p-values`` should be read with care.

---

## Conclusion

<p align="center">
  <i>From sensor readings to smarter agricultural decisions.</i>
</p>

<table>
  <tr>
    <td width="42%" valign="middle">
      <a href="https://commons.wikimedia.org/wiki/File:Seidenstricker_Farms-Reservoir-Irrigation-Precision_Land_leveled_fields_(20190625-NRCS-LSC-0041).jpg">
        <img src="https://commons.wikimedia.org/wiki/Special:FilePath/Seidenstricker_Farms-Reservoir-Irrigation-Precision_Land_leveled_fields_(20190625-NRCS-LSC-0041).jpg?width=1000" width="100%" alt="Precision agriculture field">
      </a>
    </td>
    <td width="58%" valign="middle">
      <h3>01  Understanding the Field</h3>
      Every agricultural field has a story hidden in its environmental conditions.
      <br><br>
      Using 15,000 sensor observations, we explored five agricultural conditions and investigated how environmental measurements relate to field health.
    </td>
  </tr>
</table>

<br>

<table>
  <tr>
    <td width="58%" valign="middle">
      <h3>02  Turning Data into Intelligence</h3>
      We transformed raw sensor readings into meaningful predictions through data preparation, feature selection, model optimisation, and robust validation.
      <br><br>
      By comparing Naive Bayes and XGBoost, we explored different approaches to understanding and predicting environmental conditions.
    </td>
    <td width="42%" valign="middle">
      <a href="https://commons.wikimedia.org/wiki/File:Precision_Farming_in_Minnesota_-_Natural_Colour.jpg">
        <img src="https://commons.wikimedia.org/wiki/Special:FilePath/Precision_Farming_in_Minnesota_-_Natural_Colour.jpg?width=1000" width="100%" alt="Aerial view of precision farming">
      </a>
    </td>
  </tr>
</table>

<br>

<table>
  <tr>
    <td width="42%" valign="middle">
      <a href="https://commons.wikimedia.org/wiki/File:USDA_Irrigation_2011.jpg">
        <img src="https://commons.wikimedia.org/wiki/Special:FilePath/USDA_Irrigation_2011.jpg?width=1000" width="100%" alt="Agricultural irrigation">
      </a>
    </td>
    <td width="58%" valign="middle">
      <h3>03  Beyond the Numbers</h3>
      <h2>99.2% Macro-F1</h2>
      XGBoost achieved the strongest overall performance on the final test set.
      <br><br>
      More importantly, this project taught us to question assumptions, investigate data relationships, and evaluate models beyond their scores.
      <br><br>
      <b>Better data understanding leads to better predictions.</b>
    </td>
  </tr>
</table>


---
## Folder Structure

```
├── README.md                               # Project overview and findings
├── Documentation/                          # Project instructions and documentation
├── data/
│   ├── raw/                                # Original dataset
│   ├── processed/                          # Cleaned and prepared data
│   └── splits/                             # Development, test and CV split files
├── notebooks/
│   ├── 01_Data_Inspection_EDA.ipynb        # Data exploration and analysis
│   ├── 02_Data_Preparation.ipynb           # Cleaning and data preparation
│   ├── 03_Naive_Bayes_Optimisation.ipynb   # Naive Bayes experiments
│   ├── 04_XGBoost_Robustness.ipynb         # XGBoost robustness experiments
│   └── 05_final_test_evaluation.ipynb      # Final model evaluation and comparison
├── models/
│   ├── naive_bayes/                        # Optimised Naive Bayes models
│   └── xgboost/                            # Trained XGBoost model
└── results/
    ├── figures/                            # Generated visualisations
    ├── tables/                             # Experimental results and comparisons
    └── final_evaluation/                   # Final test metrics and predictions
```

---