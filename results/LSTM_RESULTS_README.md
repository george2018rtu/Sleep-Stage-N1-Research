# Completed matched LSTM benchmark

Source: researcher's Colab execution of `notebooks/08_participant_grouped_lstm.ipynb` on the 50-participant Sleep-EDF feature archive. `n1_lstm_grouped_results.zip` is preserved byte-for-byte.

- 51 recordings from 50 participants, 110,859 epochs; five GroupKFold outer folds.
- Two LSTM variants: single current time step and previous two verified 30-second time steps plus current.
- 22 EEG/EOG features per epoch, plus per-step context-presence flag. No EMG and no raw PSG waveforms used.
- Two 128-unit recurrent layers, inner participant-disjoint training-epoch selection, outer training-group refit. The archived `configuration.json` captures the environment.
- Main overall comparison: temporal RF 0.859867 accuracy / 0.726393 macro-F1 / 0.394349 N1 F1; temporal LSTM 0.844072 / 0.718605 / 0.400000.
- LSTM gained N1 recall (0.4660 vs 0.3719 RF) but lost precision (0.3504 vs 0.4197 RF). Participant-mean N1 F1 difference CI includes zero.
- The same 50 participants were previously used for other exploratory decisions. The results are not independent confirmation and do not establish the new LSTM as a best-performing architecture.

See the ZIP for original per-fold metrics, complete held-out predictions, per-participant metrics and paired bootstrap intervals.
