# Reliability-Aware Multi-Signal Deepfake Verification — Experimental Results

## 1. Multi-Signal Fusion vs. Unimodal & Naive Baselines

| dataset     |   naive_avg_auc |   reliability_fusion_auc |   reliability_fusion_f1 |   mean_w_vis |   mean_w_aud |   mean_w_emo |
|:------------|----------------:|-------------------------:|------------------------:|-------------:|-------------:|-------------:|
| all         |          0.8909 |                   0.9314 |                  0.7086 |       0.3138 |       0.064  |       0.6222 |
| FakeAVCeleb |          0.96   |                   0.9558 |                  0.737  |       0.3162 |       0.0789 |       0.6049 |
| FF++_c23    |          0.7715 |                   0.756  |                  0.6658 |       0.3035 |       0      |       0.6965 |


## 2. Degradation & Corruption Stress-Test (Test Split)

| degradation    |   vis_auc |   emo_auc |   naive_auc |   reliability_fusion_auc |   reliability_fusion_f1 |   mean_w_vis |   mean_w_aud |   mean_w_emo |
|:---------------|----------:|----------:|------------:|-------------------------:|------------------------:|-------------:|-------------:|-------------:|
| none           |    0.8895 |    0.9124 |      0.8897 |                   0.9313 |                  0.7068 |       0.3138 |       0.064  |       0.6222 |
| jpeg_low       |    0.8138 |    0.8417 |      0.8479 |                   0.875  |                  0.6625 |       0.3862 |       0.0754 |       0.5384 |
| gaussian_noise |    0.7665 |    0.86   |      0.7558 |                   0.815  |                  0.5448 |       0.3787 |       0.0601 |       0.5612 |
| blur_resize    |    0.7277 |    0.883  |      0.7515 |                   0.8609 |                  0.601  |       0.2162 |       0.0673 |       0.7165 |
| audio_noise    |    0.8904 |    0.9001 |      0.8873 |                   0.9218 |                  0.6972 |       0.3037 |       0.0421 |       0.6542 |
| audio_drop     |    0.8906 |    0.7449 |      0.875  |                   0.8733 |                  0.6717 |       0.4278 |       0      |       0.5722 |


## 3. Cross-Dataset Generalization

| train_dataset   | test_dataset   |   visual_auc |   emotion_auc |   combined_auc |
|:----------------|:---------------|-------------:|--------------:|---------------:|
| FakeAVCeleb     | FF++_c23       |       0.6131 |        0.6057 |         0.6261 |
| FF++_c23        | FakeAVCeleb    |       0.7653 |        0.6578 |         0.7407 |


## 4. Representative Clip Explainability Case Studies

| category            | clip_id                                                   |   y_true |   fusion_prob |   vis_prob |   aud_prob |   emo_prob |   w_vis |   w_aud |   w_emo |   peak_anomaly_frame |   mean_av_emotion_sim |
|:--------------------|:----------------------------------------------------------|---------:|--------------:|-----------:|-----------:|-----------:|--------:|--------:|--------:|---------------------:|----------------------:|
| FakeVideo-FakeAudio | 02315_00243_id00179_Ux9OYyipQi8_faceswap_id00945_wavtolip |        1 |        1      |     1      |     1      |     0.9999 |  0.1176 |  0.1151 |  0.7672 |                    4 |               -0.0315 |
| FakeVideo-RealAudio | 14072_00183_id06594_wavtolip                              |        1 |        1      |     1      |     0      |     0.603  |  0.9174 |  0.0146 |  0.068  |                   13 |                0.0472 |
| RealVideo-FakeAudio | 00803_00015_fake                                          |        1 |        1      |     0.5843 |     1      |     0.9998 |  0.0279 |  0.1789 |  0.7932 |                    1 |               -0.0105 |
| RealVideo-RealAudio | 00436_00141                                               |        0 |        0.0001 |     0.0012 |     0.0001 |     0.0024 |  0.3893 |  0.1927 |  0.4181 |                    9 |               -0.2651 |

