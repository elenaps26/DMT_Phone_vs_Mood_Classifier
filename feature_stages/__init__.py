"""Stage-specific feature engineering helpers for the assignment pipeline."""

from .stage_01_post_pivot import add_post_pivot_features
from .stage_02_post_imputation import add_post_imputation_features
from .stage_03_task1c_temporal import (
    FINAL_CLASSIFIER_FEATURES,
    add_task1c_temporal_features,
    add_target_columns,
)
from .lstm_standardization import (
    DEFAULT_LSTM_FEATURES,
    LSTMScalerSpec,
    save_standardized_lstm_dataset,
    standardize_lstm_dataframe,
)
from .lstm_classifier_pipeline import (
    COMPACT_LSTM_FEATURES,
    LSTMClassifierData,
    MoodLSTMClassifier,
    build_lstm_dataloaders,
    evaluate_lstm_classifier,
    prepare_lstm_classifier_data,
    train_lstm_classifier,
)
from .lstm_regressor_pipeline import (
    LSTMRegressorData,
    MoodLSTMRegressor,
    build_lstm_regression_dataloaders,
    evaluate_lstm_regressor,
    prepare_lstm_regressor_data,
    train_lstm_regressor,
)
from .final2_feature_set import FINAL2_FEATURES, add_final2_candidate_features
from .feature_set_comparison import get_feature_set, prepare_feature_split, quick_rf_compare
