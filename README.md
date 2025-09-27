
# Anomalous Sound Detection in python

Objective: Detect faulty machines in a fleet

Machine learning problem: Anomaly detection

Data: Sounds emitted by machines

From the Kaggle dataset: www.kaggle.com/daisukelab/dc2020task2



## Data
There is approximately 10.12 GB of data in 31,000 .wav sound files.
The files are categorized by machine. 

There are 6 machines:
● Valve: 1.22 GB for 3,771 files
● Slider: 1.2 GB for 3,695 files
● Pump: 1.23 GB for 3,806 files
● ToyCar: 1.78 GB for 5,060 files
● Fan: 1.67 GB for 5,151 files
● ToyConveyor: 1.33 GB for 4,111 files

## CNN approach 

Each sound file (.wav) is converted into a spectrogram (.png image file). 

Spectrograms are color or black and white images that allow you to visualize each sound in the form of a graph with the time (in seconds) on the abscissa, the frequencies (in Hz) on the ordinate, and each point is colored according to its power (in dB).

Example of a spectrogram:

![Logo](./assets/spectrogram.png)

The data must be structured locally with the following folder tree: each folder on each machine contains the 2 subfolders “test” and “train”.


Then, using a script, we stored these spectrograms in different folders organized to be read by the models.
```
data_png/
-- fan/
    -- png_test (contains some spectra of abnormal and normal sounds)
    -- png_train/
        -- anomaly (contains the spectra of abnormal sounds)
        -- normal (contains the spectra of normal sounds)
-- pump/
...
```
## Scripts
1. Generate the fixed dataset so convert the wav files to Mel Spectrograms using the librosa library:
1_convert_to_spectrograms.py
2. Train a CNN on the spectrogram images
2_fit_cnn3.py
3. Validate the CNN on the validation set
3_use_cnn3.py


Results:
```
The CNN model succes to find the correct predictions for each machine: (except one: ToyConveyor)
****** valve: accuracy: 0.92 (177 files)
****** slider: accuracy: 0.96 (180 files)
****** pump: accuracy: 0.83 (184 files)
****** ToyCar: accuracy: 0.90 (195 files)
****** fan: accuracy: 0.93 (183 files)
****** ToyConveyor: accuracy: 0.50 (197 files)
```


