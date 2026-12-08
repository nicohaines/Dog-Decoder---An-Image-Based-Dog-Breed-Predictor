# Application Build/Setup Instructions

For testing the web app, open a new terminal in the project root directory and activate a Python environment. The dependencies needed are `cv2`, `numpy`, `joblib`, `sklearn`, and `tensorflow`.

For convenience, you can run this command in your existing environment:

```bash
python -m pip check && python -c "import cv2, numpy, joblib, sklearn, tensorflow; print('Dependencies OK')"
```

Otherwise, you can create a new environment using these commands:

```bash
conda create -n dog-decoder python=3.12 -y
conda activate dog-decoder
python -m pip install numpy opencv-python-headless joblib scikit-learn tensorflow
```

Once your environment is set up, start the server and open **[http://127.0.0.1:8000/app/](http://127.0.0.1:8000/app/)** in your browser. Otherwise the post request wont work.

```
http://127.0.0.1:8000/app/
```
```bash
python app/server.py
```