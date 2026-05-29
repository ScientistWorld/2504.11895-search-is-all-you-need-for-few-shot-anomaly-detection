# Experiment Overview

## mvtec_capsule_1shot

This experiment tests the central few-shot industrial inspection claim on one real MVTec-AD object category. A method receives a single normal capsule reference image and is evaluated on the full capsule test split for both image-level anomaly detection and pixel-level defect localization. The experiment also records the support budget and training-step count so that improvements cannot come from using more labeled data or adding a training phase.

## mvtec_bottle_1shot

This experiment repeats the same one-shot evaluation on the bottle category. It broadens the benchmark beyond the initial capsule target and checks whether a method remains effective on another MVTec-AD object with different defect appearance and class balance. The same benefit and constraint metrics are used.
