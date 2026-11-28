# ExPass

A face recognition application that trains on captured face photos and uses a live camera to recognise people.

Built with Python and OpenCV: Haar cascade face detection plus an LBPH face recogniser.

## Run

```bash
pip install -r requirements.txt
python facedetection.py
```

Choose **1** to capture photos (press `c` to save a face, `Esc` to stop), or **2** to train and run the recogniser on the live camera (`Esc` to stop).

Photos are saved in `facedB/` as `<label>_<name>_<n>.jpg`, and names are kept in `namesdB.txt`.

## Tests

```bash
pytest
```
